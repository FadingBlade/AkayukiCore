#!/usr/bin/env python3
"""
AKAYUKI Coach - one program: overlay + a deep-learning coach that learns from YOUR play.
No online AI, no API key. Everything runs on your PC with PyTorch.

While you play it records tiny screenshots and which keys you hold (read-only: it never
sends input or touches the game). It labels moments AUTOMATICALLY:
    * screen flashes white for about a second (impact frame)  -> GOOD
    * the grey "KILLED BY ..." death screen                    -> BAD
(F8 / F9 still work as optional manual GOOD / BAD marks.)
Each label covers the 3 seconds before the event. One small neural network learns:
    1. mechanics - what the screen does after each input
    2. your habits - what you press in each situation
    3. outcomes - which moves tend to lead to impacts vs deaths
and then shows the best move and how to improve, in an overlay on your game.

Overlays only show over Roblox in WINDOWED or BORDERLESS mode (F11 toggles it).
On Windows the overlay is a game-style HUD (transparent, click-through, over the whole
monitor): F10 stops and writes the report, F6 shows / hides the debug view (what the sword,
vision and pose models see, drawn over the game: tools/akayuki_debugview.py; with --overlay,
HUD v2), F7 cycles full HUD -> focus (best move,
swords, hits only) -> hidden.

    python tools/akayuki_coach.py                      play with the HUD on
    python tools/akayuki_coach.py --demo               see the HUD with fake data for 20 s
    python tools/akayuki_coach.py --preview shot.png   draw the HUD over a screenshot (no game needed)
    add --debug-view to --overlay, --demo or --preview to start with the debug view (F6) on
    add --hud v1 to any of these for the previous HUD (v2, tools/akayuki_overlay.py, is the default)
    python tools/akayuki_coach.py --check-capture      check the HUD isn't recorded by the coach
    python tools/akayuki_coach.py --test-image death.png   check what the detector thinks of a screenshot
    python tools/akayuki_coach.py --train-only         retrain on saved sessions
    python tools/akayuki_coach.py --check-mouse        check the cursor dot is being found and tracked

Each session also saves the in-game cursor (the cyan dot with the red outline that your
sword follows): where it is, how far it moved and how fast, 30 times a second.

With akayuki_vision.py and akayuki_duel.py next to this file it also reads the fight
(~20x a second, on the GPU): your blade's tip/angle/swing speed, the enemy blade, the red
threat arrows (enemies locked on from behind; redder = closer), hits you take (red edge
glow) and parries. After each session it trains a sword model (duel.pt) that learns the
enemies' swing patterns and which sword moves lead to impacts, parries or getting hit. The
HUD then shows a THREATS radar, the best sword move, and a "PARRY HERE" ring.
    python tools/akayuki_vision.py --video clip.mp4 --sheet   check the vision on a recording
"""
import argparse
import bisect
import datetime
import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback

# must be set before PyTorch loads: idle CPU threads sleep instead of spinning, so the cores
# stay free for Roblox (on the desktop a live session had ~12 threads each burning 1/5 of a core)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

try:
    import numpy as np
    import mss
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pynput  # noqa: F401  (key/mouse reading; checked here so the error is friendly)
except ImportError as e:
    print(f"Missing package ({e}). Run: pip install -r setup/requirements.txt")
    sys.exit(1)

try:
    import tkinter as tk
except ImportError:  # e.g. Linux without python3-tk
    tk = None

import akayuki_paths as P   # noqa: E402  (every file location; see akayuki_paths.py)

HERE = P.ROOT
DATA_DIR = P.SESSIONS        # one .npz per session
MODEL_PATH = P.COACH_NET
GATE_TOL = 0.01              # retrain(gate=True): the new model's held-out loss may be this share worse
OUT_DIR = P.REPORTS


def _backup_model(path):
    """copy the model about to be replaced to backups/models/ (night school's rotation: newest 5 kept)"""
    try:
        import akayuki_night as NIGHT
        return NIGHT._backup(path)
    except Exception as e:  # noqa: BLE001  (a failed backup is reported, the save goes on as before)
        print(f"[backup of {os.path.basename(str(path))} failed: {e}]")
        return None


def _atomic_save(obj, path):
    """torch.save to a temporary file, then rename over `path`: a crash or reboot mid-save leaves the
    old file, never half a new one"""
    tmp = f"{path}.saving"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())          # on disk before the rename: a hard reboot right after can't leave an empty file
    os.replace(tmp, path)
OUTBOX = P.OUTBOX            # laptop mode: sessions waiting to go back to the desktop
LAPTOP_VISION_HZ = 12        # laptop mode: readings per second (CPU + iGPU budget)

KEYS = ["w", "a", "s", "d", "space", "shift", "e", "q", "r", "f",
        "mouse_left", "mouse_right"]
MOVES = ["w", "a", "s", "d"]
K = len(KEYS)
FW, FH = 112, 64          # frame size the network sees
TICK = 0.25               # one sample every 0.25 s (4 per second)
HORIZON = 3.0             # a mark labels the 3 seconds before the event
HTICKS = int(HORIZON / TICK)
# Sword hint when an enemy faces you with no sword seen (maybe sheathed: an iai draw-cut can come).
# From docs/game_notes.md "Combat" (11 Dec 2026): in one clip a still guard across the cut's path stopped
# it with no damage, though the guard was staggered about 0.45 s. One example, so it's worded as a try.
STILL_GUARD_TIP = ("enemy in front with no sword out (maybe sheathed, ready to draw-cut): try holding your "
                   "blade still across the path the cut will take, instead of swinging into it")
MIN_LABELS = 150          # below this, advice is flagged as rough
NEXT_DIM = 16 * 28


def fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


LABELS = {}  # key name -> game action it is bound to, filled from game_knowledge.json


def pretty(k):
    base = {"space": "Space", "shift": "Shift", "mouse_left": "Left click",
            "mouse_right": "Right click"}.get(k, k.upper())
    return f"{base} ({LABELS[k]})" if k in LABELS else base


def vec_name(v):
    on = [pretty(KEYS[i]) for i in range(K) if v[i] > 0.5]
    return " + ".join(on) if on else "no input"


# ==== KNOWLEDGE START ======================================================
# Basic rules of AKAYUKI: Steel Blossoms Red that the coach starts with.
# A neural network can't read rules, so they live in a rules layer next to it:
# they label your keys, are shown in the overlay/report, and drive the RULE checks
# below. Edit assets/game_knowledge.json (created on first run) to fix any of it.
KNOWLEDGE_FILE = P.KNOWLEDGE
DEFAULT_KNOWLEDGE = {
    "controls": {
        # values must be one of: w a s d space shift e q r f mouse_left mouse_right
        # All of these come from the game's own M menu.
        "attack": "mouse_left",      # hold + swipe to draw; blade out = thrust
        "kick": "f",                 # knock back
        "dash": "shift",
        "jump": "space",
        "lock_on": "q",
        "cycle_lock": "mouse_right",
        "sheathe": "e",              # take hold of the sword, or sheathe it
        "wipe_blood": "r",
    },
    "basics": [
        "[official] Skill-based katana fighting in a snowy valley of Japan. You level up "
        "by defeating players or enemies.",
        "[official] A new blade upgrade unlocks every 5 levels (max at level 50): check "
        "the forge at each milestone. Rarer family names give stronger stat boosts.",
        "[fan guides, unverified] Strikes are physics-based: positioning, angle and reach "
        "matter more than level, and one well-aimed strike can end a duel.",
        "[fan guides, unverified] A missed swing leaves you open.",
        "[fan guides, unverified] Don't approach head-on in the main arena: vary your "
        "dash direction.",
        "[seen in game] Left click: hold and swipe to draw; with the blade out it thrusts. "
        "X draws with no poise cost. E draws or sheathes, Z unequips.",
        "[seen in game] Shift = dash, F = kick (knock back), Space = jump, Q = lock on, "
        "right click = cycle target. Spawn/forge areas are safe zones: no combat.",
    ],
}


def load_knowledge():
    k = {"controls": dict(DEFAULT_KNOWLEDGE["controls"]),
         "basics": list(DEFAULT_KNOWLEDGE["basics"])}
    try:
        if KNOWLEDGE_FILE.exists():
            import json
            d = json.loads(KNOWLEDGE_FILE.read_text(encoding="utf-8"))
            for role, val in d.get("controls", {}).items():
                if val:  # a blank never erases a known default or adds an unknown role
                    k["controls"][role] = val
            k["basics"] += [str(b) for b in d.get("extra_basics", [])]
        else:
            import json
            KNOWLEDGE_FILE.write_text(
                json.dumps({"controls": DEFAULT_KNOWLEDGE["controls"], "extra_basics": []},
                           indent=2), encoding="utf-8")
    except Exception:
        pass
    return k


KNOWLEDGE = load_knowledge()
for _role, _key in KNOWLEDGE["controls"].items():
    if _key in KEYS:
        LABELS[_key] = _role.replace("_", " ")
KNOWLEDGE["basics"] += [
    "[seen in game] The sword points at the cursor dot: moving the mouse IS swinging. Fast, "
    "committed mouse moves are strong swings; blades are physical, so steel meeting steel "
    "is a parry.",
    "[seen in game] Red arrows around the middle of the screen = enemies locked onto you "
    "from off-screen; the redder the arrow, the closer they are. A red edge glow = you got hit.",
]
# ==== KNOWLEDGE END ========================================================

# sword / enemy / threat vision and the sword-fighting model (separate files next to this one, in tools/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import akayuki_vision as VIS
    import akayuki_duel as DUEL
except Exception as _e:   # the coach still works without them
    VIS = DUEL = None
    print(f"(vision off: {_e})")


# ==== DETECTION START ======================================================
# Automatic GOOD / BAD labels from what is on screen. The rules (impact frame / death screen
# statistics, the cursor-dot finder) live in akayuki_watch.py: the watcher processes import
# that small file instead of this one (which loads PyTorch).
from akayuki_watch import (WHITE_PIXEL, WHITE_FRAC, GREY_DIFF, GREY_FRAC, TWO_TONE,  # noqa: E402,F401
                           FLASH_MAX, stats_from_rgb, impact_like, death_like, flash_sample,
                           FlashEdge, DOT_FILL_TOL, DOT_RING_TOL, DOT_MIN_PIX, DOT_MIN_RING,
                           _dot_masks, DotFinder)
import akayuki_watch as WATCH  # noqa: E402
DEATH_TICKS = 4          # death screen must last this many ticks (1 s)
FLASH_HZ = 40            # how many times a second the fast watcher looks for impact frames
# The flash and cursor watchers run in their own processes (no competing with the vision for
# Python's lock); False = the old threads inside this process.
WATCH_PROCESSES = True


def tick_of(clock, t):
    """Tick index whose grab time (perf_counter, `clock`, ascending) is nearest to time t.
    (ev_t - start) / TICK is only right while no tick ran late: the loop restarts its schedule
    after a slow tick (advice, a model load), and from then on every event would land on a later
    tick than the one it happened in."""
    if not clock:
        return 0
    i = bisect.bisect_left(clock, t)
    if i >= len(clock):
        return len(clock) - 1
    if i > 0 and t - clock[i - 1] <= clock[i] - t:
        return i - 1
    return i


class EventDetector:
    """Slow (4 per second) detector: death screens, plus impact frames when the fast
    watcher isn't running. update(stats) returns (tick_index, mark, reason) events:
    +1 for an impact flash, -1 for the start of a death screen."""

    def __init__(self, impacts=True, deaths=True):
        self.i = -1
        self.impacts = impacts
        self.deaths = deaths    # off when the vision's death-button detector is running
        self.grey_run = 0
        self.grey_start = 0
        self.calm = 0
        self.death_active = False
        self.edge = FlashEdge()

    def update(self, s):
        self.i += 1
        out = []
        if death_like(s):
            if self.grey_run == 0:
                self.grey_start = self.i
            self.grey_run += 1
            self.calm = 0
            if not self.death_active and self.grey_run >= DEATH_TICKS:
                self.death_active = True
                if self.deaths:
                    out.append((self.grey_start, -1, "death screen"))
        else:
            self.grey_run = 0
            self.calm += 1
            if self.calm >= 8:          # 2 s of normal picture: ready for the next death
                self.death_active = False
        if self.impacts:
            start = self.edge.update(impact_like(s) and not self.death_active, self.i * TICK)
            if start is not None:
                out.append((int(round(start / TICK)), 1, "impact flash"))
        return out


class FlashWatcher(threading.Thread):
    """Looks at the middle of the screen ~40 times a second, so a 0.1 s impact frame can't
    slip between the 4-per-second learning ticks. Read-only: it only takes screenshots."""

    def __init__(self, monitor=1, hz=FLASH_HZ, source=None):
        super().__init__(daemon=True)
        self.monitor, self.hz = monitor, hz
        self.source = source   # a shared akayuki_vision.ScreenSource (no grabbing of our own)
        self.halt = threading.Event()
        self.lock = threading.Lock()
        self.pending = []      # (perf_counter time the flash started, reason)
        self.error = None
        self.samples = 0

    def run(self):
        try:
            if self.source is not None:
                edge, seq = FlashEdge(), 0
                while not self.halt.is_set():
                    seq, t, arr, _ = self.source.wait_new(seq)
                    if arr is None:
                        continue
                    start = edge.update(impact_like(stats_from_rgb(flash_sample(arr))), t)
                    self.samples += 1
                    if start is not None:
                        with self.lock:
                            self.pending.append((start, "impact flash"))
                return
            with mss.MSS() as sct:
                mons = sct.monitors
                m = mons[self.monitor] if 0 < self.monitor < len(mons) else mons[1]
                w, h = m["width"] // 3, m["height"] // 3
                region = {"left": m["left"] + w, "top": m["top"] + h, "width": w, "height": h}
                edge, period = FlashEdge(), 1.0 / self.hz
                nxt = time.perf_counter()
                while not self.halt.is_set():
                    shot = sct.grab(region)
                    arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                    t = time.perf_counter()
                    start = edge.update(impact_like(stats_from_rgb(arr[::4, ::4, :3])), t)
                    self.samples += 1
                    if start is not None:
                        with self.lock:
                            self.pending.append((start, "impact flash"))
                    nxt += period
                    d = nxt - time.perf_counter()
                    if d > 0:
                        self.halt.wait(d)
                    else:
                        nxt = time.perf_counter()
        except Exception as e:
            self.error = e

    def take(self):
        with self.lock:
            ev, self.pending = self.pending, []
        return ev

    def stop(self):
        self.halt.set()
# ==== DETECTION END ========================================================


# ==== CURSOR DOT START =====================================================
# Akayuki draws its own cursor (cyan dot, red ring): found ON SCREEN by akayuki_watch.DotFinder.
DOT_HZ = 30              # how many times a second the tracker looks for the dot
DOT_COLS = 8             # saved per tick: x, y, dx, dy, path, seen, peak_speed, mean_speed
# speed is in screen-widths per second (1.0 = crossing the whole screen in one second)


class DotTrack(threading.Thread):
    """Watches the cursor dot ~30 times a second (read-only: it only takes screenshots) and
    keeps, for each 0.25 s coach tick: where the dot is, how far it moved, and how FAST it
    moved. Sampling faster than the tick matters: a sword swing can start and finish inside
    one tick, so a start-to-end distance would miss it.

    snapshot() -> [x, y, dx, dy, path, seen, peak_speed, mean_speed]
        x, y        dot position, 0..1 across the monitor (last place it was seen)
        dx, dy      net movement since the last snapshot, as a fraction of width / height
        path        total distance travelled, in screen widths (large even if it ends up
                    back where it started, e.g. a quick slash and return)
        seen        share of looks in which the dot was visible (0..1)
        peak/mean   speed in screen-widths per second while it was moving
    """

    def __init__(self, monitor=1, hz=DOT_HZ, source=None):
        super().__init__(daemon=True)
        self.monitor, self.hz = monitor, hz
        self.source = source        # shared akayuki_vision.ScreenSource, or None to grab ourselves
        self.halt = threading.Event()
        self.lock = threading.Lock()
        self.finder = DotFinder()
        self.error = None
        self.size = (1, 1)
        self.pos = None             # last seen (x, y) as fractions
        self.last_seen_t = -1e9
        self.speed_ema = 0.0
        self._prev = None           # (t, x_px, y_px) of the previous sample that saw the dot
        self._anchor = None         # position at the start of this tick
        self._reset_tick()

    def _reset_tick(self):
        self.n = self.n_seen = self.n_spd = 0
        self.path = self.peak = self.spd_sum = 0.0

    def ingest(self, t, hit, w, h):
        """Add one look (hit = (x_px, y_px) or None). Split out so it can be tested."""
        with self.lock:
            self.size = (w, h)
            self.n += 1
            if hit is None:
                self._prev = None
                return
            self.n_seen += 1
            self.pos = (hit[0] / w, hit[1] / h)
            self.last_seen_t = t
            if self._anchor is None:
                self._anchor = self.pos
            if self._prev is not None:
                dt = t - self._prev[0]
                if 0 < dt < 0.25:
                    d = float(np.hypot(hit[0] - self._prev[1], hit[1] - self._prev[2])) / w
                    v = d / dt
                    self.path += d
                    self.peak = max(self.peak, v)
                    self.spd_sum += v
                    self.n_spd += 1
                    self.speed_ema = 0.6 * self.speed_ema + 0.4 * v
            self._prev = (t, hit[0], hit[1])

    def run(self):
        try:
            if self.source is not None:
                seq, period = 0, 1.0 / self.hz
                while not self.halt.is_set():
                    t0 = time.perf_counter()
                    seq, t, arr, _ = self.source.wait_new(seq)
                    if arr is None:
                        continue
                    self.ingest(t, self.finder.find(arr), arr.shape[1], arr.shape[0])
                    d = period - (time.perf_counter() - t0)
                    if d > 0:
                        self.halt.wait(d)
                return
            with mss.MSS() as sct:
                mons = sct.monitors
                m = mons[self.monitor] if 0 < self.monitor < len(mons) else mons[1]
                period = 1.0 / self.hz
                nxt = time.perf_counter()
                while not self.halt.is_set():
                    shot = sct.grab(m)
                    arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                    t = time.perf_counter()
                    self.ingest(t, self.finder.find(arr), shot.width, shot.height)
                    nxt += period
                    d = nxt - time.perf_counter()
                    if d > 0:
                        self.halt.wait(d)
                    else:
                        nxt = time.perf_counter()
        except Exception as e:
            self.error = e

    def snapshot(self, mon=None):
        """The numbers for the tick that just ended; starts a new tick. (mon is ignored: it
        is only there so this can stand in for the old MouseTrack.snapshot.)"""
        with self.lock:
            w, h = self.size
            pos, anchor = self.pos, self._anchor
            seen = self.n_seen / self.n if self.n else 0.0
            x, y = pos if pos else (0.5, 0.5)
            dx = (pos[0] - anchor[0]) if (pos and anchor) else 0.0
            dy = (pos[1] - anchor[1]) if (pos and anchor) else 0.0
            mean = self.spd_sum / self.n_spd if self.n_spd else 0.0
            out = np.array([x, y, dx, dy, self.path, seen, self.peak, mean], np.float32)
            self._anchor = pos if self.n_seen else None
            if not self.n_seen:
                self.speed_ema = 0.0
            self._reset_tick()
        return out

    def current(self, max_age=0.4):
        """(x, y, visible, speed_now): the freshest look, for a program that steers by it."""
        with self.lock:
            ok = self.pos is not None and (time.perf_counter() - self.last_seen_t) < max_age
            x, y = self.pos if self.pos else (0.5, 0.5)
            return x, y, ok, self.speed_ema

    def stop(self):
        self.halt.set()


def start_dot_watcher(monitor, hz, source, post=None):
    """The cursor tracker, in its own process when it shares a ScreenSource (WATCH_PROCESSES),
    else (or if that fails) as a thread here. Started; same methods either way."""
    if WATCH_PROCESSES and source is not None:
        try:
            w = WATCH.DotTrackProc(source, hz, DotTrack(monitor, hz))
            w.start()
            return w
        except Exception as e:
            if post:
                post(f"[cursor watcher process unavailable ({e}); running it as a thread]")
    w = DotTrack(monitor, hz=hz, source=source)
    w.start()
    return w


def start_flash_watcher(monitor, hz, source, post=None):
    """The fast impact-flash watcher, in its own process when possible (see start_dot_watcher)."""
    if WATCH_PROCESSES and source is not None:
        try:
            w = WATCH.FlashWatcherProc(source, hz)
            w.start()
            return w
        except Exception as e:
            if post:
                post(f"[flash watcher process unavailable ({e}); running it as a thread]")
    w = FlashWatcher(monitor, hz=hz, source=source)
    w.start()
    return w
# ==== CURSOR DOT END =======================================================


def _edges(col):
    """tick indices where a key goes from released to pressed"""
    return [i for i in range(len(col)) if col[i] > 0.5 and (i == 0 or col[i - 1] < 0.5)]


def play_stats(acts, events, controls=None, vision=None):
    """(swings, swings that produced an impact / landed hit within 1.5 s)"""
    if len(acts) < 2:
        return 0, 0
    swings = swing_list(acts, vision, controls)
    impacts = [e[0] for e in events if e[1] > 0 and e[2] != "parry"]
    return len(swings), sum(1 for s in swings if any(s <= t <= s + 6 for t in impacts))


def swing_list(acts, vision=None, controls=None):
    """Tick indices where a swing starts. In this game you swing by MOVING THE MOUSE (the
    blade follows the cursor), so swings come from the blade's turn speed when the vision
    saw it; only without vision data does it fall back to left-click presses."""
    if VIS is not None and vision is not None and len(vision) >= 2:
        v = np.asarray(vision)
        if v.ndim == 2 and v.shape[1] == VIS.VIS_DIM and (v[:, VIS.VI["own_seen"]] > 0.2).mean() > 0.1:
            return VIS.swing_ticks(v)
    controls = controls or KNOWLEDGE["controls"]
    k = controls.get("attack", "")
    if k not in KEYS or len(acts) < 2:
        return []
    return _edges(np.asarray(acts)[:, KEYS.index(k)])


def rule_findings(acts, events, controls=None, vision=None):
    """Checks your play against the basic rules above. acts: [n, K]; events: list of
    (tick, mark, reason), mark +1 = impact, -1 = death. Returns plain-text findings."""
    controls = controls or KNOWLEDGE["controls"]
    n = len(acts)
    out = []
    if n < 20:
        return out
    acts = np.asarray(acts)

    def col(role):
        k = controls.get(role, "")
        return acts[:, KEYS.index(k)] if k in KEYS else None

    impacts = [e[0] for e in events if e[1] > 0 and e[2] != "parry"]
    # deaths: the death screen; sessions without one (no vision, old recordings) use your F9 BAD marks.
    # Hits taken are not deaths (audit 11 Dec, C3: "3 of 3 deaths" in a session with no death)
    deaths = [e[0] for e in events if e[1] < 0 and e[2] == "death screen"] or \
        [e[0] for e in events if e[1] < 0 and e[2] == "manual"]
    swings = swing_list(acts, vision, controls)
    how = "sword swings (fast blade turns)" if (vision is not None and VIS is not None) else "swings"
    if len(swings) >= 5:
        whiffs = sum(1 for s in swings if not any(s <= t <= s + 6 for t in impacts))
        pct = 100 * whiffs / len(swings)
        if pct >= 60:
            out.append(f"RULE: {whiffs} of {len(swings)} {how} landed nothing within 1.5 s. "
                       "A missed swing leaves you open, so swing when you're in range "
                       "and the opponent is committed.")
        else:
            out.append(f"RULE: {len(swings) - whiffs} of {len(swings)} {how} landed a hit "
                       f"({100 - pct:.0f}%).")
    if deaths:
        w = acts[:, KEYS.index("w")]
        dash = [c for c in (col("dash"), col("side_dash")) if c is not None]
        head_on = 0
        for d in deaths:
            lo = max(0, d - HTICKS)
            walked = w[lo:d + 1].mean() >= 0.7
            dashed = any(c[lo:d + 1].max() > 0.5 for c in dash)
            head_on += bool(walked and not dashed)
        if head_on:
            out.append(f"RULE: before {head_on} of {len(deaths)} deaths you were holding "
                       "forward the whole time with no dash. Guides say not to approach "
                       "head-on: vary your dash direction.")
    kick = col("kick")
    if kick is not None and n * TICK >= 60 and not _edges(kick):
        out.append("RULE: you haven't used Kick yet. It breaks guards, so try it when "
                   "the opponent blocks.")
    if impacts or deaths:
        out.append(f"RULE: {len(impacts)} impact(s) vs {len(deaths)} death(s) so far. "
                   "One clean hit can end a duel, so protect yourself before attacking.")
    return out


def mouse_summary(mouse):
    if not mouse:
        return ""
    mv = np.stack(mouse)
    if mv.shape[1] < DOT_COLS:        # recorded with the old OS-mouse method
        return "(recorded with the old mouse method, no cursor-dot data)"
    seen = mv[:, 5] > 0.5
    note = f"the cursor dot was found in {seen.mean() * 100:.0f}% of moments"
    if seen.mean() < 0.2:
        note += (". That's low: the dot is hidden on the death/impact screens, but if it is "
                 "low everywhere run --check-mouse while fighting")
    else:
        note += (f"; it moved at {mv[seen, 7].mean():.2f} screen-widths/s on average "
                 f"(peak {mv[seen, 6].max():.2f})")
    return note + "."


def no_control(vis):
    """bool per tick: staggered (sword doesn't follow the mouse), weakened (follows slowly)
    or in a safe zone (no fighting): moments your inputs couldn't decide. All False without
    the state columns (older sessions); empty without vision."""
    if vis is None or VIS is None or "staggered" not in VIS.VI or vis.ndim != 2 or vis.shape[1] != VIS.VIS_DIM:
        return np.zeros(0 if vis is None else len(vis), bool)
    return (vis[:, VIS.VI["staggered"]] + vis[:, VIS.VI["weakened"]] + vis[:, VIS.VI["safe_zone"]]) > 0.3


def dot_insights(mv, events, vis=None):
    """Coaching lines from the cursor-dot data: mv = [n, 8] array of one session, events =
    [(tick, +1/-1, why)]. Compares how fast you move the cursor before impacts and deaths.
    Ticks where you were staggered / weakened / in a safe zone are left out: the sword didn't
    (fully) follow the cursor then."""
    if mv is None or mv.ndim != 2 or mv.shape[1] < DOT_COLS:
        return []
    seen = mv[:, 5] > 0.5
    if vis is not None and len(vis) == len(mv):
        seen &= ~no_control(vis)
    if seen.mean() < 0.2:
        return ["The cursor dot was found in under 20% of moments, so there is nothing to say "
                "about your aim yet. Run --check-mouse while fighting."]
    spd = mv[:, 7]
    out = [f"Cursor speed: {spd[seen].mean():.2f} screen-widths/s on average, peak "
           f"{mv[seen, 6].max():.2f}. It sat nearly still (under 0.05/s) in "
           f"{(spd[seen] < 0.05).mean() * 100:.0f}% of moments."]

    def window(sign):
        idx = set()
        for i, m, _ in events:
            if (m > 0) == (sign > 0):
                idx.update(range(max(0, i - HTICKS), min(i + 1, len(mv))))
        return [j for j in sorted(idx) if seen[j]]

    g, b = window(1), window(-1)
    if len(g) >= 8:
        out.append(f"In the 3 s before your impacts the cursor averaged {spd[g].mean():.2f}/s.")
    if len(b) >= 8:
        out.append(f"In the 3 s before your deaths it averaged {spd[b].mean():.2f}/s.")
    if len(g) >= 8 and len(b) >= 8:
        gm, bm = float(spd[g].mean()), float(spd[b].mean())
        if bm > 1.25 * gm:
            out.append("You swing the cursor faster before dying than before landing hits: "
                       "fast, wild sword movement may be leaving you open. Treat this as a "
                       "hint, not a rule, until there are more impacts and deaths.")
        elif gm > 1.25 * bm:
            out.append("You move the cursor faster before landing hits than before dying: "
                       "committing to your swings seems to work. Treat this as a hint, not a "
                       "rule, until there are more impacts and deaths.")
    return out


def check_mouse(monitor):
    """Shows what the cursor-dot tracker sees for 10 s, so you can tell if it works."""
    dot = DotTrack(monitor)
    dot.start()
    print("Switch to Roblox and move your sword around for 10 seconds...")
    seen_n = moved = 0
    for _ in range(20):
        time.sleep(0.5)
        if dot.error:
            print(f"Screen capture failed: {dot.error}")
            break
        x, y, dx, dy, pa, seen, pk, mean = dot.snapshot()
        seen_n += seen > 0.5
        moved += pa > 0.01
        print(f"  dot {'at (%.2f, %.2f)' % (x, y) if seen > 0.5 else 'NOT FOUND       '}   "
              f"moved ({dx:+.3f}, {dy:+.3f})   speed {mean:.2f} (peak {pk:.2f}) widths/s",
              flush=True)
    dot.stop()
    if seen_n < 4:
        print("\nVERDICT: the dot was found in fewer than 4 of 20 looks. Check you are on "
              "the right --monitor, that Roblox is not minimised, and that the dot is the "
              "cyan one with the red outline. Run --test-image with a screenshot to check.")
    elif moved < 3:
        print("\nVERDICT: the dot is found but it barely moved. Did you move the mouse?")
    else:
        print("\nVERDICT: working. Position and speed are being recorded.")


def test_image(path):
    s = stats_from_rgb(np.asarray(Image.open(path).convert("RGB"))[::8, ::8])
    print(f"colourless {s['grey']:.2f}  two-tone {s['top2']:.2f}  white {s['white']:.2f}  "
          f"dark {s['dark']:.2f}  brightness {s['bright']:.2f}")
    print(f"(an impact frame is ~1.00 colourless and ~0.9+ two-tone; a death screen is ~1.00 "
          f"colourless but ~0.3 two-tone; normal play has under {GREY_FRAC:.2f} colourless)")
    hit = DotFinder().find(np.asarray(Image.open(path).convert("RGB"))[..., ::-1])
    print(f"cursor dot: " + (f"found at pixel ({hit[0]:.0f}, {hit[1]:.0f})" if hit else
                             "not found (only visible in normal play)"))
    if impact_like(s):
        print(f"-> looks like an IMPACT FLASH (labelled GOOD if it lasts under {FLASH_MAX}s)")
    elif death_like(s):
        print("-> looks like the DEATH screen (labelled BAD after "
              f"{DEATH_TICKS / 4:.0f}s of this)")
    else:
        print("-> looks like normal gameplay (no label)")


# ------------------------------------------------------------ input tracking
def _button_reader():
    """Windows: a function that says whether the left / right mouse button is held right now
    (GetAsyncKeyState), so no global mouse hook is needed. None elsewhere."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        u = ctypes.windll.user32
        gks = u.GetAsyncKeyState
        # GetAsyncKeyState reads the PHYSICAL buttons; with "switch primary and secondary
        # buttons" on, the logical left click is the physical right one (SM_SWAPBUTTON = 23)
        swap = bool(u.GetSystemMetrics(23))
        return lambda vk: bool(gks({1: 2, 2: 1}.get(vk, vk) if swap else vk) & 0x8000)
    except Exception:
        return None


class InputTracker:
    """Passively notes which keys/buttons are held and optional F8/F9 marks. Sends nothing.

    Mouse buttons on Windows are read with GetAsyncKeyState at each tick (the held state at
    that moment, same as before). Until 1 Dec a pynput mouse listener also logged every mouse
    MOVE through a global low-level hook into Python, and nothing ever read those numbers (the
    cursor data comes from the on-screen dot): a Python callback on every mouse event, for nothing."""

    def __init__(self):
        from pynput import keyboard, mouse
        self._kbmod = keyboard
        self.held = set()
        self.marks = []
        self.flags = {"stop": False, "toggle": 0, "debug": 0}   # F10 = stop & report, F7 = show/hide HUD, F6 = debug view
        self.lock = threading.Lock()
        self.kb = keyboard.Listener(on_press=self._press, on_release=self._release)
        self._btn = _button_reader()
        self.ms = None if self._btn else mouse.Listener(on_click=self._click)

    def _name(self, key):
        if isinstance(key, self._kbmod.Key):
            n = key.name
            return "shift" if n.startswith("shift") else n
        ch = getattr(key, "char", None)
        return ch.lower() if ch else None

    def _press(self, key):
        n = self._name(key)
        with self.lock:
            if n == "f8":
                self.marks.append(1)
            elif n == "f9":
                self.marks.append(-1)
            elif n == "f10":
                self.flags["stop"] = True
            elif n == "f7":
                self.flags["toggle"] += 1
            elif n == "f6":
                self.flags["debug"] += 1
            elif n in KEYS:
                self.held.add(n)

    def _release(self, key):
        n = self._name(key)
        with self.lock:
            self.held.discard(n)

    def _click(self, x, y, button, pressed):
        n = "mouse_" + button.name
        with self.lock:
            if n in KEYS:
                (self.held.add if pressed else self.held.discard)(n)

    def start(self):
        self.kb.start()
        if self.ms is not None:
            self.ms.start()

    def stop(self):
        self.kb.stop()
        if self.ms is not None:
            self.ms.stop()

    def take_toggle(self):
        with self.lock:
            n, self.flags["toggle"] = self.flags["toggle"], 0
        return n

    def take_debug(self):
        with self.lock:
            n, self.flags["debug"] = self.flags["debug"], 0
        return n

    def snapshot(self):
        if self._btn is not None:                     # VK_LBUTTON 0x01, VK_RBUTTON 0x02
            down = {"mouse_left": self._btn(0x01), "mouse_right": self._btn(0x02)}
            with self.lock:
                for k, v in down.items():
                    (self.held.add if v else self.held.discard)(k)
        with self.lock:
            a = np.array([1.0 if k in self.held else 0.0 for k in KEYS], np.float32)
            m = 0
            if self.marks:
                s = sum(self.marks)
                m = 1 if s > 0 else (-1 if s < 0 else 0)
            self.marks = []
        return a, m


# ------------------------------------------------------------------- network
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

        self.enc = nn.Sequential(blk(6, 32), blk(32, 64), blk(64, 96), blk(96, 128),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.policy = nn.Linear(128, K)                                        # habits
        self.q = nn.Sequential(nn.Linear(128 + K, 96), nn.ReLU(),
                               nn.Dropout(0.2), nn.Linear(96, 1), nn.Tanh())   # outcome
        self.fwd = nn.Sequential(nn.Linear(128 + K, 256), nn.ReLU(),
                                 nn.Linear(256, NEXT_DIM))                     # mechanics

    def embed(self, x):
        return self.enc(x)

    def forward(self, x, a):
        e = self.embed(x)
        ea = torch.cat([e, a], 1)
        return self.policy(e), self.q(ea).squeeze(1), self.fwd(ea)


def make_input(prev, cur):
    """uint8 [B,H,W,3] x2 -> float [B,6,H,W]"""
    return torch.cat([prev, cur], dim=-1).permute(0, 3, 1, 2).float() / 255.0


def next_target(nxt):
    g = nxt.permute(0, 3, 1, 2).float().mean(1, keepdim=True) / 255.0
    return F.adaptive_avg_pool2d(g, (16, 28)).flatten(1)


def build_candidates():
    names, vecs = ["do nothing"], [np.zeros(K, np.float32)]
    for i, k in enumerate(KEYS):
        v = np.zeros(K, np.float32)
        v[i] = 1
        names.append(pretty(k))
        vecs.append(v)
    for m in MOVES:
        for k in KEYS:
            if k in MOVES:
                continue
            v = np.zeros(K, np.float32)
            v[KEYS.index(m)] = 1
            v[KEYS.index(k)] = 1
            names.append(f"{pretty(m)} + {pretty(k)}")
            vecs.append(v)
    return names, torch.tensor(np.stack(vecs))


CAND_NAMES, CAND_MAT = build_candidates()


MIN_KEY_USES = 20        # a key must have been pressed this often before it is ever advised
MIN_GAIN = 0.10          # suggest a different move only if it predicts at least this much better
ALLOWED = None           # bool tensor over CAND_NAMES, set by allowed_candidates()
# Cosmetic keys are never advised: R (wipe blood) is pressed right AFTER kills, so the outcome
# model sees it next to rewards and rates it highly (correlation, not cause).
NEVER_ADVISE = {"r"}


def key_usage():
    """How many times each key was pressed (released -> held) across all saved sessions.
    Reads only the small 'actions' arrays, not the frames."""
    counts = np.zeros(K)
    for p in sorted(DATA_DIR.glob("session_*.npz")) if DATA_DIR.exists() else []:
        try:
            a = np.load(p)["actions"]
        except Exception:
            continue
        if a.ndim == 2 and a.shape[1] == K and len(a) > 1:
            on = a > 0.5
            counts += (on[1:] & ~on[:-1]).sum(0) + on[0]
    return counts


def allowed_candidates(counts=None):
    """Only advise key combinations you have actually used: the outcome model knows almost
    nothing about keys you rarely press and tends to rate them wrongly (it kept suggesting
    'W + R (wipe blood)')."""
    global ALLOWED
    counts = key_usage() if counts is None else counts
    never = [KEYS.index(k) for k in NEVER_ADVISE if k in KEYS]
    ok = [bool(all(counts[i] >= MIN_KEY_USES and i not in never for i in np.nonzero(v.numpy() > 0.5)[0]))
          for v in CAND_MAT]
    ok[0] = True                                         # "do nothing" is always allowed
    ALLOWED = torch.tensor(ok)
    return ALLOWED


@torch.no_grad()
def analyse(net, prev, cur, act, device, chunk=128):
    """Predicted outcome (-1 bad .. +1 good) of every candidate move at every tick,
    and of the move actually made. Moves with keys you never use score -2 (never advised)."""
    net.eval()
    if isinstance(net, nn.Module):         # wherever the model actually is (live CPU / training GPU)
        device = next(net.parameters()).device
    C = CAND_MAT.to(device)
    M = C.shape[0]
    qa, qc = [], []
    fp16 = str(device).startswith("cuda")          # FP16 on the GPU (FP32 on a CPU, where FP16 is slower)
    for s in range(0, len(cur), chunk):
        x = make_input(prev[s:s + chunk], cur[s:s + chunk]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            e = net.embed(x)
            T = e.shape[0]
            ea = torch.cat([e.repeat_interleave(M, 0), C.repeat(T, 1).to(e.dtype)], 1)
            qa.append(net.q(ea).view(T, M).float().cpu())
            qc.append(net.q(torch.cat([e, act[s:s + chunk].to(device).to(e.dtype)], 1)).squeeze(1).float().cpu())
    q_all = torch.cat(qa)
    if ALLOWED is not None and len(ALLOWED) == M:
        q_all[:, ~ALLOWED] = -2.0
    return q_all, torch.cat(qc)


# ------------------------------------------------------------------- rewards
# What each event is worth. The kill feed tells exactly what a hit did (+8 XP wound,
# +25 sever, +100 kill), so the outcome model learns from real results instead of only
# "something good / bad happened within 3 s".
REWARD = {"landed: kill": 1.0, "landed: sever": 0.3, "landed: wound": 0.1,
          "impact flash": 0.08, "parry": 0.15, "death screen": -1.0, "took a hit": -0.3}
GAMMA = 0.85              # per tick (0.25 s): a reward 3 s away counts ~15%
RET_TICKS = 16            # look 4 s ahead
EVENT_KINDS = ["impact flash", "parry", "took a hit", "death screen", "landed: wound",
               "landed: sever", "landed: kill", "manual good", "manual bad"]


def _kind(why, mark):
    return (("manual good" if mark > 0 else "manual bad") if why == "manual" else why)


def event_rewards(n, events):
    """[(tick, mark, why)] -> reward per tick [n]. An impact flash right next to a kill-feed
    line is the same hit, so it isn't counted twice."""
    r = np.zeros(n, np.float32)
    landed = [i for i, _, w in events if w.startswith("landed")]
    for i, mk, why in events:
        if not 0 <= i < n:
            continue
        if why == "impact flash" and any(abs(i - j) <= 4 for j in landed):
            continue
        r[i] += REWARD.get(why, 0.5 * mk)          # manual F8 / F9 marks: +-0.5
    return r


def event_list(events):
    """[(tick, mark, why)] -> int array [m, 2] of (tick, EVENT_KINDS index) for saving"""
    rows = [(i, EVENT_KINDS.index(_kind(w, mk))) for i, mk, w in events if _kind(w, mk) in EVENT_KINDS]
    return np.asarray(rows, np.int32).reshape(-1, 2)


def session_events(d):
    """A saved session -> [(tick, kind)] using the best record it has: the saved event list
    (new sessions), else the per-tick event flags + the vision's kill-feed / death columns,
    else just the good / bad marks."""
    n = len(d["actions"])
    if "ev_list" in d.files:
        return [(int(i), EVENT_KINDS[int(k)]) for i, k in d["ev_list"]]
    out = []
    vis = VIS.upgrade_rows(d["vision"]) if (VIS and "vision" in d.files) else None
    if vis is not None and len(vis) != n:
        vis = None
    if "events" in d.files and len(d["events"]) == n:
        ev = d["events"]
        for i in np.nonzero(ev[:, 1] > 0)[0]:
            out.append((int(i), "parry"))
        for i in np.nonzero(ev[:, 0] > 0)[0]:
            out.append((int(i), "impact flash"))
        for i in np.nonzero(ev[:, 2] > 0)[0]:
            dead = vis is not None and vis[max(0, i - 2):i + 14, VIS.VI["death"]].max() > 0.5
            out.append((int(i), "death screen" if dead else "took a hit"))
        if vis is not None:
            for i in np.nonzero(vis[:, VIS.VI["landed"]] > 0.2)[0]:
                v = vis[i, VIS.VI["landed"]]
                out.append((int(i), "landed: kill" if v > 0.85 else "landed: sever" if v > 0.55 else "landed: wound"))
        return sorted(out)
    y = d["y"]                                   # oldest sessions: marks cover 3 s before each event
    for i in range(n):
        if y[i] != 0 and (i + 1 == n or y[i + 1] != y[i]):
            out.append((i, "manual good" if y[i] > 0 else "manual bad"))
    return out


def all_session_events():
    """[(actions, vision rows or None, [(tick, kind)])] for every saved session (no frames)"""
    out = []
    for p in sorted(DATA_DIR.glob("session_*.npz")) if DATA_DIR.exists() else []:
        try:
            d = np.load(p)
            vis = d["vision"] if "vision" in d.files else None
            out.append((d["actions"], vis, session_events(d)))
        except Exception:
            continue
    return out


def marked_events(events):
    """[(tick, kind)] (EVENT_KINDS names) -> [(tick, mark, why)] as event_rewards wants them: manual F8 / F9
    marks become why "manual" with mark +1 / -1 (+-0.5 reward), the rest keep their kind and sign"""
    ev = [(i, (1 if REWARD.get(k, 0.5 if k == "manual good" else -0.5) > 0 else -1), k) for i, k in events]
    return [(i, mk, k if k in REWARD else "manual") for i, mk, k in ev]


def session_rewards(d):
    """reward per tick for a saved session (new ones store it; old ones are rebuilt)"""
    if "reward" in d.files and len(d["reward"]) == len(d["actions"]):
        return d["reward"].astype(np.float32)
    return event_rewards(len(d["actions"]), marked_events(session_events(d)))


def holdout_masks(bounds, frac=0.9):
    """(train mask, held-out mask) over sessions of these lengths (ticks): the last 10% of every session of
    120+ ticks is held out to pick the epoch / gate. The gap before it covers everything a training row
    reaches forward: the outcome target sums RET_TICKS rewards ahead, the labels cover HTICKS ticks, and the
    next frame is an input (audit 11 Dec, C4: the old 12-tick gap let 3 rows per session see held-out rewards)."""
    gap = max(HTICKS, RET_TICKS, 1)
    tr = np.ones(sum(bounds), bool)
    va = np.zeros(sum(bounds), bool)
    o = 0
    for L in bounds:
        cut = int(L * frac)
        if L >= 120:
            tr[o + cut - gap:o + L] = False
            va[o + cut:o + L] = True
        o += L
    return tr, va


def q_weight(target):
    """moments leading up to something (|target| > 0.05) count 4x a quiet moment"""
    return 0.25 + (target.abs() > 0.05).float()


def returns(r, gamma=GAMMA, ticks=RET_TICKS):
    """discounted reward over the next `ticks` ticks, squashed to -1..1 (the outcome target)"""
    g = np.zeros_like(r)
    acc = np.zeros_like(r)
    for k in range(ticks):
        acc[:len(r) - k] += (gamma ** k) * r[k:]
    g[:] = np.tanh(acc)
    return g


# ------------------------------------------------------------- reading accuracy
def event_check(events, vis=None, tol=4):
    """How far the session's automatic events can be trusted, using the readings that are
    near-perfect (kill feed, death screen) as the truth. events: [(tick, kind)].
    -> (lines, numbers)"""
    def ticks(*kinds):
        return [i for i, k in events if k in kinds]
    flashes = ticks("impact flash")
    feed = ticks("landed: wound", "landed: sever", "landed: kill")
    deaths = ticks("death screen")
    hits = ticks("took a hit")
    parries = ticks("parry")
    num, lines = {}, []
    if flashes and feed:
        conf = sum(1 for i in flashes if any(abs(i - j) <= tol for j in feed))
        seen = sum(1 for j in feed if any(abs(i - j) <= tol for i in flashes))
        num["flash_precision"], num["flash_recall"] = conf / len(flashes), seen / len(feed)
        lines.append(f"Impact flashes backed by a kill-feed line within 1 s: {conf}/{len(flashes)} "
                     f"({num['flash_precision'] * 100:.0f}%); kill-feed hits that had a flash: "
                     f"{seen}/{len(feed)} ({num['flash_recall'] * 100:.0f}%).")
    elif feed:
        lines.append(f"{len(feed)} kill-feed hits, no impact flashes detected alongside them.")
    if vis is not None and deaths:
        v = np.asarray(vis)
        pre = sum(1 for d in deaths if v[max(0, d - 12):d + 1, VIS.VI["hit"]].max() > 0.25)
        num["death_flash"] = pre / len(deaths)
        lines.append(f"Deaths with the red flash just before them: {pre}/{len(deaths)}. Death screens "
                     "themselves are read reliably, so a low share means the red-flash reader misses "
                     "flashes: 'took a hit' is undercounted.")
    if parries:
        bad = sum(1 for p in parries if any(0 <= h - p <= 3 for h in hits + deaths))
        num["parry_contradicted"] = bad / len(parries)
        lines.append(f"Parries followed by you getting hit within 0.75 s: {bad}/{len(parries)} "
                     "(those weren't real parries)." if bad else
                     f"All {len(parries)} parries held up (no hit taken right after).")
    return lines, num


# --------------------------------------------------------------- advice tracking
ADVICE_LOG = P.ADVICE_LOG


def _load_advice():
    """The tip history. A file that can't be read is moved aside (advice_log.bad_<time>.json) and said so,
    instead of being silently replaced by an empty log at the next report (audit 11 Dec, C8)."""
    if not ADVICE_LOG.exists():
        return {"sessions": [], "tips": {}}
    try:
        return json.loads(ADVICE_LOG.read_text(encoding="utf-8"))
    except Exception as e:
        bad = ADVICE_LOG.with_name(f"{ADVICE_LOG.stem}.bad_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        try:
            os.replace(ADVICE_LOG, bad)
            print(f"[advice log unreadable ({e}): moved to {bad.name}, starting a new one]")
        except OSError:
            print(f"[advice log unreadable ({e}); starting a new one]")
        return {"sessions": [], "tips": {}}


def _save_advice(log):
    """write the tip history through a temporary file and a rename (a crash never leaves half a file)"""
    tmp = ADVICE_LOG.with_name(ADVICE_LOG.name + ".tmp")
    # default=float: numpy numbers (session length etc.) would otherwise stop the save
    tmp.write_text(json.dumps(log, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, ADVICE_LOG)


def session_stats(acts, events, minutes, opening_share=None):
    """per-minute numbers the advice is judged by"""
    acts = np.asarray(acts)
    on = acts > 0.5
    presses = (on[1:] & ~on[:-1]).sum(0) + on[0] if len(on) else np.zeros(K)
    minutes = float(minutes)
    m = max(minutes, 1e-6)
    rew = float(event_rewards(len(acts), marked_events(events)).sum())   # F8 GOOD = +0.5 (was -0.5, audit C2)
    return {"minutes": minutes, "reward_per_min": rew / m,
            "deaths_per_min": sum(1 for _, k in events if k == "death screen") / m,
            "landed_per_min": sum(1 for _, k in events if k.startswith("landed")) / m,
            "key_rate": {KEYS[i]: float(presses[i]) / m for i in range(K)},
            "openings": opening_share or {}}


def tip_followed(tip, prev, now):
    """did you do what the tip said, compared with the session it was given in?"""
    kind, what = tip.split(":", 1)
    if kind in ("more", "less"):
        a, b = prev["key_rate"].get(what, 0.0), now["key_rate"].get(what, 0.0)
        return b > a * 1.1 + 0.2 if kind == "more" else b < a * 0.9 - 0.2
    if kind == "open":
        return now["openings"].get(what, 0.0) > prev["openings"].get(what, 0.0) + 0.05
    return False


def judge_advice(log, now):
    """Score the tips given last session against this one: followed? did your results
    (reward per minute: kill feed, parries, minus hits and deaths) go up?
    -> (report lines, set of tip ids that didn't help and shouldn't be repeated)"""
    lines, bad = [], set()
    if log["sessions"]:
        prev = log["sessions"][-1]
        delta = now["reward_per_min"] - prev["stats"]["reward_per_min"]
        for tip in prev.get("tips", []):
            f = tip_followed(tip["id"], prev["stats"], now)
            log["tips"].setdefault(tip["id"], {"text": tip["text"], "history": []})["history"].append(
                {"followed": bool(f), "delta": delta})
            lines.append(f"- \"{tip['text']}\": {'you did it' if f else 'not followed'}; results per "
                         f"minute {'+' if delta >= 0 else ''}{delta:.2f} vs last session.")
    for tid, t in log["tips"].items():
        fol = [h["delta"] for h in t["history"] if h["followed"]]
        nof = [h["delta"] for h in t["history"] if not h["followed"]]
        if len(fol) >= 2 and np.mean(fol) < 0 and (not nof or np.mean(fol) < np.mean(nof)):
            bad.add(tid)
            lines.append(f"- Dropping \"{t['text']}\": in {len(fol)} sessions where you followed it "
                         f"your results went down ({np.mean(fol):+.2f}/min on average).")
    return lines, bad


# ------------------------------------------------------------------- session
class Session:
    def __init__(self, monitor=1, epochs=8, advice_every=10.0, auto_marks=True, laptop=False):
        self.monitor, self.epochs, self.advice_every = monitor, epochs, advice_every
        # laptop mode: frozen ONNX models on DirectML, lighter reading, no training; sessions
        # go to outbox/ to be sent back and trained on the desktop
        self.laptop = laptop
        self.laptop_meta = None
        self.vision_hz, self.dot_hz, self.flash_hz = 30, DOT_HZ, FLASH_HZ
        self.data_dir, self.video_dir, self.frames_dir = DATA_DIR, P.VIDEO, P.FRAMES
        if laptop:
            self._setup_laptop()
        self.auto_marks = auto_marks
        self.device = "cpu" if laptop else P.torch_device()
        self.net = None
        self.last_best = None
        self.last_train = ""
        self.cur = None  # arrays of the session just recorded
        self.events = []  # (tick, mark, reason) for impacts and deaths this session
        self.on_state = None   # HUD callbacks, set by main()
        self.on_toggle = None
        self.on_debug = None    # HUD v2's toggle_debug (F6), set by main(); None = no HUD to draw on
        self.debug_on = False   # the debug view (F6 / --debug-view)
        self.debug_start = False
        self.debug_pose_model = None   # --debug-pose-model: another pose engine than the newest fighter one
        self.pose_watch = None  # akayuki_debugview.PoseWatch, made the first time the view is shown
        self.ema = None        # smoothed predicted outcome of every candidate move
        self.q_act_ema = None
        self._slow = {}
        self.counts = {"good": 0, "bad": 0}
        self.mouse_note = ""
        self.mouse_arr = None   # [n, 8] cursor-dot data of the session just recorded
        self.vision_arr = None  # [n, VIS_DIM] what the vision saw each tick
        self.vision = None      # live VisionTrack while recording
        self.source = None      # shared screen grabber while recording
        self._vis_list = []
        self.collect = True     # save a frame with enemies every 4 s for the blade labeller
        self.record_video = True  # save the session's footage (data/video/) for re-reading
        self.stamp = None       # session name stamp, shared by the .npz and its video
        self.video_note = ""
        # recorder v2 (--rec-v2, akayuki_recorder.py): per-reading states.npz, attack clips, hard
        # frames, meta.json in data/sessions/<date>_<n>/, NEXT TO the .npz + video above
        self.rec_v2 = False
        self.rec_meta = {}        # control_mode / game_version from the command line
        # live help (best-move advice, rule tips, threat radar / sword line) is practice-only (CLAUDE.md): off
        # unless the practice switch (--overlay) turns it on. The report after the session is always written.
        self.live_help = False
        self.rec = None
        self.rec_note = ""
        self.gpu_note = ""      # --gpu light / full (apply_gpu_mode), shown in the feed and report
        self.duel = DUEL.load() if (DUEL and not laptop) else None
        self.duel_ok, self.duel_note = False, ""
        self.duel_hist = []     # recent duel-model input rows
        self.duel_adv = None
        self.load_model()

    def live(self):
        """Freshest vision reading (for the HUD's fast drawing loop). Positions are fractions
        of the game area; 'rect' says where that area is on the HUD's monitor."""
        if self.vision is None:
            return {}
        c = self.vision.current()
        if c.get("enemy"):
            # the sword model's learned guess of the enemy tip next tick (it knows how this
            # opponent pool swings), blended with the tracker's straight-line guess
            learned = None
            nx = (self.duel_adv or {}).get("enemy_next") if self.duel_ok else None
            if nx and nx.get("en_tip_x", 0) > 0:
                learned = (nx["en_tip_x"], nx["en_tip_y"])
            c["enemy_pred"] = self.vision.track.enemy_prediction(learned=learned)
            c["parry_at"] = VIS.parry_point(c, c["enemy_pred"])
        c["duel"] = self.duel_adv if (self.duel_ok and not c.get("dead")) else None
        c["duel_note"] = self.duel_note
        c["fps"] = self.vision.fps
        if self.debug_on and self.pose_watch is not None:
            c["pose"] = self.pose_watch.latest()
        src = self.source
        if src is not None:
            c["capture"] = src.backend
        if src is not None and src.rect and src.mon:
            c["rect"] = (src.rect["left"] - src.mon["left"], src.rect["top"] - src.mon["top"],
                         src.rect["width"], src.rect["height"])
        return c

    def toggle_debug(self, post=print):
        """F6: show / hide the debug view. The pose model runs only while it is shown."""
        if self.on_debug is None:
            post("[F6 debug view: needs the HUD (--overlay, HUD v2)]")
            return
        self.debug_on = not self.debug_on
        self.on_debug(self.debug_on)
        if self.debug_on and self.pose_watch is None and self.source is not None:
            import akayuki_debugview as DV
            self.pose_watch = DV.PoseWatch(self.source, self.debug_pose_model)
            self.pose_watch.start()
        if self.pose_watch is not None:
            self.pose_watch.set_enabled(self.debug_on)
        post(f"[debug view {'on' if self.debug_on else 'off'} (F6)]")

    def _setup_laptop(self):
        """Laptop mode (no NVIDIA GPU, 6 cores, 8 GB): the networks run as FP16 ONNX on the
        Radeon iGPU through DirectML (CPU fallback), the vision reads 12 times a second with no
        close-ups, the cursor / flash watchers run slower, and PyTorch keeps 2 cores free for
        Roblox. Everything recorded goes to outbox/ (data, video, frames for labelling)."""
        global DATA_DIR
        import akayuki_onnx as ONNX
        self.laptop_meta = ONNX.load_meta()
        self.vision_hz, self.dot_hz, self.flash_hz = LAPTOP_VISION_HZ, 20, 20
        DATA_DIR = P.OUTBOX_SESSIONS        # what this session saves, and what reports read
        self.data_dir, self.video_dir, self.frames_dir = DATA_DIR, P.OUTBOX_VIDEO, P.OUTBOX_FRAMES
        self.device = "cpu"
        torch.set_num_threads(ONNX.laptop_threads())     # max 4, always 2 CPUs left for Roblox
        torch.set_num_interop_threads(1) if torch.get_num_interop_threads() > 1 else None
        if VIS:
            VIS.DEV = "cpu"                     # image maths on the CPU; networks on DirectML
            VIS.DETECTOR_FACTORY = lambda: ONNX.OnnxBladeDetector(self.laptop_meta)

    def load_model(self):
        if self.laptop:
            # frozen models from the desktop's last training (models/laptop/), never retrained here
            import akayuki_onnx as ONNX
            m = self.laptop_meta
            try:
                self.net = ONNX.OnnxCoachNet()
            except Exception as e:
                self.net = None
                print(f"[laptop] coach model unavailable: {e}")
            allowed_candidates(np.asarray(m["coach"]["key_usage"]))   # same keys as the desktop advises
            self.duel, self.duel_ok, self.duel_note = None, False, "not in the laptop bundle"
            if m.get("duel"):
                try:
                    self.duel = ONNX.OnnxDuelNet()
                    self.duel_ok, self.duel_note = m["duel"]["ready"], m["duel"]["note"]
                    if DUEL:
                        DUEL.TIP_LEARNED = m["duel"].get("tip_learned", False)
                        DUEL.PARRY_LEARNED = m["duel"].get("parry_learned", True)   # old bundles: v1
                except Exception as e:
                    self.duel_note = f"unavailable ({e})"
            return
        self.model_unreadable = None
        if MODEL_PATH.exists():
            try:
                net = Net()
                net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
                self.net = net.to(self.device).eval()
            except Exception as e:
                # say so, and never train over it (audit 11 Dec, C5): a Git LFS stub or a model from another
                # version would otherwise be replaced by one trained from scratch without a word
                self.net = None
                why = "a Git LFS pointer, not the model (git lfs pull)" if P.is_lfs_pointer(MODEL_PATH) else str(e)
                self.model_unreadable = f"{MODEL_PATH.name} could not be loaded: {why}"
                print(f"[coach model: {self.model_unreadable}. Advice is off and training won't overwrite it.]")
        try:
            allowed_candidates()
        except Exception:
            pass
        self.duel_ok, self.duel_note = DUEL.ready() if DUEL else (False, "")

    def live_models_to_cpu(self):
        """Light GPU mode: the coach network (advice every 10 s) and the sword model (one GRU step
        per 0.25 s tick) run on the CPU while you play, so only the vision thread uses CUDA.
        Both are tiny (0.35 M / 0.13 M weights). Training after the session moves them back."""
        for name in ("net", "duel"):
            m = getattr(self, name, None)
            if isinstance(m, nn.Module):
                setattr(self, name, m.float().to("cpu").eval())

    # ---- data
    def save_session(self, frames, acts, marks, mouse=None, vision=None, tick_pc=None):
        y = np.zeros(len(frames), np.float32)
        for i, m in enumerate(marks):
            if m != 0:
                for j in range(max(0, i - HTICKS), i + 1):
                    if y[j] == 0:
                        y[j] = m
        DATA_DIR.mkdir(parents=True, exist_ok=True)      # outbox/sessions on a fresh laptop
        stamp = self.stamp or f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
        path = DATA_DIR / f"session_{stamp}.npz"
        extra = {"mouse": np.stack(mouse)} if mouse else {}   # [n, 8]: x, y, dx, dy, path, seen, peak speed, mean speed
        extra["reward"] = event_rewards(len(frames), self.events)   # what each tick earned (kill feed etc.)
        extra["ev_list"] = event_list(self.events)                  # (tick, kind) of every event
        if tick_pc is not None:
            extra["tick_pc"] = np.asarray(tick_pc, np.float64)     # clock of each tick (for re-reading video)
        if vision and len(vision) == len(frames):
            extra["vision"] = np.stack(vision)                # [n, VIS_DIM] see akayuki_vision.VIS_COLS
            ev = np.zeros((len(frames), 3), np.float32)       # impact, parry, hit/death at that tick
            for i, mk, why in self.events:
                if 0 <= i < len(frames):
                    col = 1 if why == "parry" else (0 if mk > 0 else 2)
                    ev[i, col] = 1
            extra["events"] = ev
        np.savez_compressed(path, frames=np.stack(frames), actions=np.stack(acts), y=y, **extra)

    def load_frames(self):
        """All saved sessions, frames stored ONCE: (frames uint8 [N,H,W,3], cur index
        [M] (prev = cur-1, next = cur+1, never across sessions), actions [M,K], y [M]).
        The old version kept three shifted copies of every frame (prev, cur, next)."""
        fr, idx, acts, ys, off = [], [], [], [], 0
        self._n_events = 0
        for p in sorted(DATA_DIR.glob("session_*.npz")) if DATA_DIR.exists() else []:
            try:
                d = np.load(p)
                f, a = d["frames"], d["actions"]
                # outcome target: the discounted kill-feed / death reward of the next 4 s
                r = session_rewards(d)
                y = returns(r)
                self._n_events += int((r != 0).sum())
            except Exception:
                continue
            if len(f) < 10 or a.shape[1] != K:
                continue
            fr.append(f)
            idx.append(np.arange(1, len(f) - 1) + off)
            self._sess_bounds = getattr(self, "_sess_bounds", [])
            self._sess_bounds.append(len(f) - 2)
            acts.append(a[1:-1])
            ys.append(y[1:-1])
            off += len(f)
        if not fr:
            return None
        return (torch.from_numpy(np.concatenate(fr)), torch.from_numpy(np.concatenate(idx)),
                torch.from_numpy(np.concatenate(acts)), torch.from_numpy(np.concatenate(ys)))

    # ---- training
    def retrain(self, post, gate=False):
        """gate=True (night school): keep the old coach / sword model unless the new one's held-out loss
        (the end of every session, which no model ever trains on) is at most GATE_TOL worse.
        Off by default: after a session the coach retrains exactly as before. self.gate_notes says
        what the gate decided."""
        self.gate_notes = []
        self._sess_bounds = []
        if getattr(self, "model_unreadable", None):
            post(f"[training] Did not retrain: {self.model_unreadable}. Fix or move that file first; "
                 "it is left as it is.")
            return
        data = self.load_frames()
        if data is None or len(data[1]) < 200:
            have = 0 if data is None else len(data[1])
            post(f"Not enough data to train yet ({have} moments; need 200+, about a "
                 f"minute of play). Keep playing.")
            return
        frames, cur_i, act, y = data
        labels = self._n_events           # rewarded events (kill feed, parries, hits, deaths)
        # hold back the last 10% of every session (after a gap, so no label or outcome target leaks
        # across) to pick the epoch that predicts best on unseen play
        tr_mask, va_mask = holdout_masks(self._sess_bounds)
        va_i = torch.from_numpy(np.nonzero(va_mask)[0])
        tr_sel = torch.from_numpy(np.nonzero(tr_mask)[0])
        cur_i, act_all, y_all = cur_i, act, y
        act, y, cur_tr = act_all[tr_sel], y_all[tr_sel], cur_i[tr_sel]
        n = len(cur_tr)
        dev = self.device
        cuda = dev == "cuda"
        # everything goes onto the GPU once (uint8 frames: ~0.5 GB per 25k moments), so a
        # batch is just an index lookup instead of a CPU gather + copy every step
        # Only when they fit with room to train (6 and 8 GB cards fill up otherwise): else they stay
        # on the CPU and each batch is copied over (slower, same result)
        frames_d = frames
        if cuda and frames.numel() + (1.5 * 2 ** 30) < torch.cuda.mem_get_info()[0]:
            try:
                frames_d = frames.to(dev)
            except RuntimeError:             # out of GPU memory after all
                torch.cuda.empty_cache()
        cur_d, act_d, y_d = cur_tr.to(dev), act.to(dev), y.to(dev)
        va_cur, va_act, va_y = cur_i[va_i].to(dev), act_all[va_i].to(dev), y_all[va_i].to(dev)

        @torch.no_grad()
        def val_loss():
            """held-out loss, same weights as training -> (total, habits, mechanics, outcome)"""
            if len(va_cur) < 50:
                return None
            net.eval()
            s = torch.zeros(3, device=dev)
            nq = 0
            for b in range(0, len(va_cur), 512):
                ci = va_cur[b:b + 512]
                fi = ci if frames_d.device == ci.device else ci.cpu()
                x = make_input(frames_d[fi - 1], frames_d[fi]).to(dev)
                t = next_target(frames_d[fi + 1]).to(dev)
                a, yy = va_act[b:b + 512], va_y[b:b + 512]
                with amp:
                    pol, q, fw = net(x.contiguous(memory_format=torch.channels_last), a)
                pol, q, fw = pol.float(), q.float(), fw.float()
                m = q_weight(yy)
                s += torch.stack([F.binary_cross_entropy_with_logits(pol, a, reduction="sum") / K,
                                  F.mse_loss(fw, t, reduction="sum") / t.shape[1],
                                  ((q - yy) ** 2 * m).sum()])
                nq += float(m.sum())
            h, mech, out = (s[0] / len(va_cur)).item(), (s[1] / len(va_cur)).item(), (s[2] / max(nq, 1)).item()
            return h + 5 * mech + 2 * out, h, mech, out
        bs = getattr(self, "batch", None) or (256 if cuda else 64)
        post(f"Training on {n} moments ({labels} rewarded events: kill feed, parries, hits, "
             f"deaths) on {dev}, batch {bs}"
             + (", mixed precision" if cuda else "") + "...")
        net = (self.net or Net()).to(dev).to(memory_format=torch.channels_last)
        lr =getattr(self, "lr", None) or (2e-3 if cuda else 1e-3)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        steps = self.epochs * ((n + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]["lr"], total_steps=steps,
                                                    pct_start=0.15)
        # FP16 maths with FP32 master weights; the scaler keeps small gradients from underflowing
        amp = torch.autocast("cuda", dtype=torch.float16) if cuda else torch.autocast("cpu", enabled=False)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        if cuda:
            torch.backends.cudnn.benchmark = True
        old_v = old_state = None
        if gate and self.net is not None:          # the model in use, scored before any training (needs amp)
            old_v = val_loss()
            old_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        last = (0.0, 0.0, 0.0)
        best = None
        self.epoch_log = []                   # per epoch: seconds, losses (tools/akayuki_epochs.py)
        for ep in range(self.epochs):
            t_ep = time.perf_counter()
            net.train()
            perm = torch.randperm(n, device=dev)
            sums = torch.zeros(3, device=dev)
            cnt = 0
            for b in range(0, n, bs):
                bi = perm[b:b + bs]
                if len(bi) < 2:
                    continue
                ci = cur_d[bi]
                fi = ci if frames_d.device == ci.device else ci.cpu()
                x = make_input(frames_d[fi - 1], frames_d[fi]).to(dev, non_blocking=True)
                x = x.contiguous(memory_format=torch.channels_last)
                tgt = next_target(frames_d[fi + 1]).to(dev, non_blocking=True)
                a, yy = act_d[bi], y_d[bi]
                with amp:
                    pol, q, fw = net(x, a)
                pol, q, fw = pol.float(), q.float(), fw.float()
                l_pol = F.binary_cross_entropy_with_logits(pol, a)
                l_fwd = F.mse_loss(fw, tgt)
                m = q_weight(yy)
                l_q = ((q - yy) ** 2 * m).sum() / m.sum().clamp(min=1)   # no GPU->CPU sync
                loss = l_pol + 5 * l_fwd + 2 * l_q
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                sums += torch.stack([l_pol.detach(), l_fwd.detach(), l_q.detach()])
                cnt += 1
            last = tuple((sums / max(cnt, 1)).tolist())
            v = val_loss()
            self.epoch_log.append({"epoch": ep + 1, "seconds": time.perf_counter() - t_ep,
                                   "train": last[0] + 5 * last[1] + 2 * last[2],
                                   "val": None if v is None else v[0],
                                   "val_parts": None if v is None else v[1:]})
            if v is not None and (best is None or v[0] < best[0]):
                best = (v[0], ep, {k: t.detach().clone() for k, t in net.state_dict().items()}, v)
            if (ep + 1) % 3 == 0 or ep == self.epochs - 1:
                post(f"[training] epoch {ep + 1}/{self.epochs}  habits {last[0]:.3f}  "
                     f"mechanics {last[1]:.4f}  outcome {last[2]:.3f}")
        if best is not None:
            net.load_state_dict(best[2])
            post(f"[training] kept epoch {best[1] + 1} (best on held-out play: habits "
                 f"{best[3][1]:.3f}, mechanics {best[3][2]:.4f}, outcome {best[3][3]:.3f})")
        del frames_d
        if cuda:
            torch.cuda.empty_cache()
        keep_old = False
        if old_v is not None and best is not None:
            new_l, old_l = best[3][0], old_v[0]
            keep_old = new_l > old_l + GATE_TOL * abs(old_l)
            self.gate_notes.append(f"coach: {'kept the old model' if keep_old else 'installed'} (held-out loss "
                                   f"new {new_l:.4f} vs old {old_l:.4f}, {len(va_cur)} moments)")
            if keep_old:
                net.load_state_dict(old_state)
                post(f"[training] {self.gate_notes[-1]}")
        net = net.to(memory_format=torch.contiguous_format)   # live advice uses normal layout
        self.net = net.eval()
        global MODEL_PATH
        MODEL_PATH = P.save_path(MODEL_PATH)        # a shipped model pack stays as shipped
        if not keep_old:
            if not gate:
                _backup_model(MODEL_PATH)       # night school (gate=True) backs up itself
            _atomic_save(self.net.state_dict(), MODEL_PATH)
        self.last_train = (f"{n} moments, {labels} rewarded events, {self.epochs} epochs; final loss "
                           f"habits {last[0]:.3f}, mechanics {last[1]:.4f}, outcome {last[2]:.3f}")
        post("Old model kept (the new one did worse on held-out play)." if keep_old
             else "Model updated and saved. It will be used next session.")
        if DUEL:
            try:
                net = DUEL.train(epochs=max(10, self.epochs), post=post, gate=gate)
                if gate and getattr(DUEL, "LAST_GATE", None):
                    self.gate_notes.append(DUEL.LAST_GATE)
                if net is not None:
                    self.duel = net
                self.duel_ok, self.duel_note = DUEL.ready()
                post(f"[sword model: {self.duel_note}]")
            except Exception as e:
                post(f"[duel training failed: {e}]")
                import akayuki_night as NIGHT
                if NIGHT.is_gpu_error(e):
                    raise     # a broken GPU context: night school must stop, not export with it (audit T-M5)
        try:
            allowed_candidates()
        except Exception:
            pass

    # ---- advice text
    def _labels_total(self):
        """Labelled moments in all sessions. Reads only the small 'y' arrays (the old
        version decompressed every saved frame just to count them)."""
        total = 0
        for p in sorted(DATA_DIR.glob("session_*.npz")) if DATA_DIR.exists() else []:
            try:
                y = np.load(p)["y"]
            except Exception:
                continue
            if len(y) >= 10:
                total += int((y[1:-1] != 0).sum())
        return total

    @staticmethod
    def _effects(q_all):
        """average change in predicted outcome from pressing each key, over keys the model
        may advise. Keys you rarely use are scored -2 in q_all (never advised); they get 0
        here instead of a fake -2.9 that made them look like the worst keys."""
        base = q_all[:, 0].mean()
        eff = (q_all[:, 1:1 + K].mean(0) - base).tolist()
        allowed = ALLOWED[1:1 + K].tolist() if ALLOWED is not None and len(ALLOWED) == len(CAND_NAMES) \
            else [True] * K
        eff = [e if ok else 0.0 for e, ok in zip(eff, allowed)]
        order = sorted((i for i in range(K) if allowed[i]), key=lambda i: eff[i])
        return eff, order

    def _live_text(self, q_all, q_act, act, times, labels):
        regret = (q_all.max(1).values - q_act).clamp(min=0)
        recent = q_all[-4:].mean(0)
        bi = int(recent.argmax())
        lines = []
        if labels < MIN_LABELS:
            lines.append(f"(rough: only {labels} labelled moments so far, it improves as you play)")
        now_q = float(q_act[-4:].mean())
        if float(recent[bi]) - now_q < MIN_GAIN:
            lines.append(f"NEXT: keep doing what you're doing (nothing predicts clearly better; "
                         f"{now_q:+.2f})")
        else:
            lines.append(f"NEXT: {CAND_NAMES[bi]} (predicted outcome {recent[bi]:+.2f}, "
                         f"vs {now_q:+.2f} for what you're doing)")
        self.last_best = lines[-1]
        w = int(regret.argmax())
        if regret[w] > 0.25:
            wb = int(q_all[w].argmax())
            lines.append(f"WRONG: at {fmt(times[w])} you did {vec_name(act[w])} "
                         f"({q_act[w]:+.2f}); {CAND_NAMES[wb]} looked better ({q_all[w, wb]:+.2f})")
        else:
            lines.append("WRONG: nothing stands out in the last few seconds")
        match = float((regret < 0.1).float().mean()) * 100
        if match >= 60:
            lines.append(f"RIGHT: {match:.0f}% of your recent inputs matched the model's best choice")
        eff, order = self._effects(q_all)
        lines.append(f"GAME INFO: right now {pretty(KEYS[order[-1]])} looks most helpful "
                     f"({eff[order[-1]]:+.2f}), {pretty(KEYS[order[0]])} least ({eff[order[0]]:+.2f})")
        return "\n".join(lines)

    def best_now(self):
        return self.last_best or ("No advice yet. The model needs data first: play a session "
                                  "and it trains when you stop.")

    # ---- recording
    def run(self, stop, post, minutes=0):
        tracker = InputTracker()
        tracker.start()
        # so  python tools/akayuki_check.py --profile  can find this session (Python 3.15 profiler: the
        # session itself must run on 3.15 for that; normal live use is 3.13 in .venv-live)
        try:
            import atexit
            pid_file = P.debug_file("coach.pid")
            pid_file.write_text(str(os.getpid()))
            atexit.register(lambda: pid_file.unlink(missing_ok=True))
        except Exception:
            pass
        dot_warned = False
        vis_warned = False
        self.stamp = f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
        if VIS:
            # ONE grabber for everything (just the Roblox game area), shared by all readers
            self.source = VIS.ScreenSource(self.monitor)
            self.source.start()
            vid = self.video_dir / f"session_{self.stamp}.mp4" if self.record_video else None
            if self.rec_v2:
                try:
                    import akayuki_recorder as REC
                    meta = REC.session_meta(control_mode=self.rec_meta.get("control_mode"),
                                            game_version=self.rec_meta.get("game_version"),
                                            own_blade=self.rec_meta.get("own_blade"),
                                            vision_hz=self.vision_hz)
                    meta["legacy"] = {"npz": f"session_{self.stamp}.npz",
                                      "video": vid.name if vid else None, "laptop": self.laptop}
                    self.rec = REC.Recorder(REC.new_folder(DATA_DIR), meta, vis_hz=self.vision_hz,
                                            clip_crop=self.rec_meta.get("clip_crop", "main"),
                                            clip_rate=self.rec_meta.get("clip_rate", "reading"),
                                            clip_pack=self.rec_meta.get("clip_pack", "zip"))
                    self.rec.attach_source(self.source)        # only does something with --clip-rate capture
                    post(f"[recorder v2: {self.rec.dir.relative_to(HERE)}"
                         + (f"; raw mouse off ({self.rec.mouse_error})" if self.rec.mouse_error else "") + "]")
                except Exception as e:
                    self.rec = None
                    post(f"[recorder v2 not started ({e})]")
            self.vision = VIS.VisionTrack(self.monitor, hz=self.vision_hz, source=self.source,
                                          collect_dir=self.frames_dir if self.collect else None,
                                          video_path=vid, recorder=self.rec)
            self.vision.start()
        if self.debug_start:
            self.toggle_debug(post)
        # cursor tracker and (impact frames last only ~0.1 s) a fast flash watcher ~40x/s, each
        # in its own process so they don't hold up the vision
        dot = start_dot_watcher(self.monitor, self.dot_hz, self.source, post)
        labels = self._labels_total()
        watch = start_flash_watcher(self.monitor, self.flash_hz, self.source, post) if self.auto_marks else None
        det = EventDetector(impacts=watch is None) if self.auto_marks else None
        if det and self.vision is not None:
            det.deaths = False        # the vision's death-button detector replaces the grey test
        post("LEARN MODE: watching your play and learning the game.\n"
             "Auto-labels: impact flash, kill-feed +XP (wounded / severed / killed) and parries "
             "= GOOD; deaths and hits taken = BAD (F8 / F9 = optional manual good / bad)."
             + ("" if self.net else "\nNo trained model yet: the first sessions only collect "
                "data. Advice starts after you stop and it trains."))
        post("GAME BASICS I START WITH:\n" + "\n".join(KNOWLEDGE["basics"]))
        unset = [r.replace("_", " ") for r, k in KNOWLEDGE["controls"].items() if k not in KEYS]
        if unset:
            post("(Controls not set yet: " + ", ".join(unset) + ". Fill them in "
                 "assets/game_knowledge.json so the rule checks and advice can name them.)")
        frames, acts, marks, times, mouse, vision = [], [], [], [], [], []
        tick_pc = []            # exact clock of each tick: lets akayuki_reread.py line video up
        tick_clock = []         # perf_counter of every tick's grab (vision or not): events -> ticks
        self._vis_list = vision
        start = time.time()
        end = start + minutes * 60 if minutes else float("inf")
        last_adv = start
        nxt = start
        tick_n = 0
        try:
            with mss.MSS() as sct:
                idx = self.monitor if self.monitor < len(sct.monitors) else 1
                mon = sct.monitors[idx]
                while not stop.is_set() and time.time() < end:
                    arr = None
                    if self.source is not None:
                        _, _, arr, _ = self.source.latest()
                    if arr is None:
                        shot = sct.grab(mon)
                        arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                    stats = stats_from_rgb(arr[::8, ::8, :3]) if det else None
                    img = Image.fromarray(np.ascontiguousarray(arr[..., 2::-1]))
                    img = img.resize((FW, FH), Image.BILINEAR)
                    a, m = tracker.snapshot()
                    t = time.time() - start
                    frames.append(np.asarray(img, dtype=np.uint8))
                    tick_clock.append(time.perf_counter())
                    acts.append(a)
                    mouse.append(dot.snapshot())
                    if dot.error and not dot_warned:
                        dot_warned = True
                        post(f"[cursor tracking stopped ({dot.error}); the rest of this "
                             "session has no cursor data]")
                    marks.append(m)
                    times.append(t)
                    if len(frames) == 8 and self.source is not None:
                        post(f"[screen capture: {self.source.backend}, {self.source.fps:.0f} grabs/s"
                             + (f"; {self.source.note}" if self.source.note else "") + "]")
                        if self.gpu_note:
                            post(f"[GPU mode: {self.gpu_note}]")
                        if self.vision is not None:
                            post(f"[enemy blades: {self.vision.reader.steel_mode}"
                                 + ("" if self.vision.reader.blade_det else
                                    "; label frames with akayuki_label.py to train BladeNet")
                                 + f" | your blade: {self.vision.reader.own_mode}]")
                    if self.vision is not None:
                        vrow = self.vision.snapshot()
                        tick_pc.append(time.perf_counter())
                        vision.append(vrow)
                        if self.vision.error and not vis_warned:
                            vis_warned = True
                            post(f"[vision stopped ({self.vision.error})]")
                        for ev_t, kind in self.vision.take_events():
                            if self.rec is not None:
                                self.rec.event(ev_t, kind)
                            i_ev = tick_of(tick_clock, ev_t)
                            if kind == "death":
                                # the death's own flash is not a hit you landed
                                self._drop_impacts(i_ev - 12, i_ev + 4, marks)
                                self._add_event(i_ev, -1, "death screen", marks, times, post)
                            elif kind == "hit":
                                self._add_event(i_ev, -1, "took a hit", marks, times, post)
                            elif kind == "parry":
                                self._add_event(i_ev, 1, "parry", marks, times, post)
                            elif kind in ("wound", "sever", "kill"):
                                self._add_event(i_ev, 1, f"landed: {kind}", marks, times, post)
                        self._duel_step(vrow, a, mouse[-1])
                    if m:
                        if self.rec is not None:
                            self.rec.event(time.perf_counter(), "mark_good" if m > 0 else "mark_bad")
                        self._count(m)
                        self.events.append((len(frames) - 1, m, "manual"))
                        post(f"[{fmt(t)}] marked {'GOOD' if m > 0 else 'BAD'} (manual)")
                    if watch:
                        if watch.error and det and not det.impacts:
                            det.impacts = True   # fast watcher died: fall back to 4 checks/s
                            post(f"[fast flash watcher stopped ({watch.error}); "
                                 "checking for impacts 4x a second instead]")
                        for ev_t, why in watch.take():
                            i_ev = tick_of(tick_clock, ev_t)
                            if any(w == "death screen" and -4 <= i_ev - j <= 12
                                   for j, _, w in self.events):
                                continue          # the flash that starts a death screen
                            self._add_event(i_ev, 1, why, marks, times, post)
                    if det:
                        for i, mk, why in det.update(stats):
                            self._add_event(i, mk, why, marks, times, post)
                    if tracker.flags["stop"] and not stop.is_set():
                        post("F10 pressed: stopping and analysing your session...")
                        stop.set()
                    for _ in range(tracker.take_toggle()):
                        if self.on_toggle:
                            self.on_toggle()
                    for _ in range(tracker.take_debug()):
                        self.toggle_debug(post)
                    if self.on_state:
                        tick_n += 1
                        if tick_n % 4 == 1:  # heavier numbers about once a second
                            try:
                                self._slow = self._slow_state(frames, acts)
                            except Exception:
                                pass
                        self.on_state({
                            "t": t,
                            "held": [KEYS[i] for i in range(K) if a[i] > 0.5],
                            "impacts": self.counts["good"], "deaths": self.counts["bad"],
                            "trained": self.net is not None,
                            "labels": labels + HTICKS * (self.counts["good"] + self.counts["bad"]),
                            **self._slow})
                    if time.time() - last_adv >= self.advice_every and len(frames) > 44:
                        last_adv = time.time()
                        self.live_advice(frames, acts, times, post, labels, vision)
                    nxt += TICK
                    delay = nxt - time.time()
                    if delay > 0:
                        stop.wait(delay)
                    else:
                        nxt = time.time()
        finally:
            tracker.stop()
            dot.stop()
            if self.pose_watch is not None:
                self.pose_watch.stop()
            if watch:
                watch.stop()
            if self.vision is not None:
                self.vision.stop()
                try:
                    v = self.vision.close_video()
                    rec = self.vision.video
                    if v:
                        mb = v[0].stat().st_size / 1e6 if v[0].exists() else 0
                        self.video_note = (f"saved {rec.frames} frames to {v[0].relative_to(HERE)} "
                                           f"({mb:.0f} MB, {getattr(rec, 'codec', 'mp4v')}"
                                           + (f", {rec.dropped} dropped" if rec.dropped else "") + ")")
                    elif rec is not None and rec.error:
                        self.video_note = f"not saved ({rec.error})"
                except Exception as e:
                    self.video_note = f"not saved ({e})"
            if self.rec is not None:
                try:
                    self.vision.join(timeout=2)       # no reading may arrive while it closes
                    src = self.source
                    s = self.rec.close({"capture": dict(self.rec.meta.get("capture", {}),
                                        backend=getattr(src, "backend", None),
                                        grab_fps=round(float(getattr(src, "fps", 0) or 0), 1))})
                    self.rec_note = (f"{s['readings']} readings in {self.rec.dir.relative_to(HERE)}: "
                                     f"states {s['states_bytes'] / 1e6:.1f} MB, {s['clips']} attack clips "
                                     f"{s['clips_bytes'] / 1e6:.0f} MB, {s['hard_frames']} hard frames "
                                     f"{s['hard_bytes'] / 1e6:.0f} MB" + (f"; error: {s['error']}" if s['error'] else ""))
                except Exception as e:
                    self.rec_note = f"not saved ({e})"
            if self.source is not None:
                self.source.stop()
        if len(frames) >= 10:
            self.save_session(frames, acts, marks, mouse, vision,
                              tick_pc=tick_pc if len(tick_pc) == len(frames) else None)
            self.mouse_note = mouse_summary(mouse)
            self.mouse_arr = np.stack(mouse)
            self.vision_arr = np.stack(vision) if len(vision) == len(frames) else None
            self.cur = (np.stack(frames), np.stack(acts), np.array(times, np.float32))

    def _slow_state(self, frames, acts):
        """Numbers for the HUD: swing accuracy, and (once trained) the live best move."""
        out = {}
        out["swings"], out["landed"] = play_stats(acts, self.events, vision=self._vis_list or None)
        if self.net is not None and len(frames) >= 3:
            f = torch.from_numpy(np.stack(frames[-3:]))
            a = torch.from_numpy(np.stack(acts[-3:]))
            q_all, q_act = analyse(self.net, f[:1], f[1:2], a[1:2], self.device)
            v = q_all[0]
            self.ema = v if self.ema is None else 0.6 * self.ema + 0.4 * v
            qa = float(q_act[0])
            self.q_act_ema = qa if self.q_act_ema is None else 0.6 * self.q_act_ema + 0.4 * qa
            bi = int(self.ema.argmax())
            if float(self.ema[bi]) - self.q_act_ema < MIN_GAIN:
                out.update(best="KEEP IT UP", best_q=float(self.ema[bi]), q_act=self.q_act_ema)
                self.last_best = "NEXT: keep doing what you're doing"
            else:
                out.update(best=CAND_NAMES[bi], best_q=float(self.ema[bi]), q_act=self.q_act_ema)
                self.last_best = f"NEXT: {CAND_NAMES[bi]} (predicted outcome {float(self.ema[bi]):+.2f})"
        return out

    def _add_event(self, i, mk, why, marks, times, post):
        """Record an automatic label at tick i (or the nearest free tick beside it)."""
        i = max(0, min(i, len(marks) - 1))
        for j in (i, i - 1, i + 1, i - 2, i + 2):
            if 0 <= j < len(marks) and marks[j] == 0:
                marks[j] = mk
                self._count(mk)
                self.events.append((j, mk, why))
                post(f"[{fmt(times[j])}] auto-marked {'GOOD' if mk > 0 else 'BAD'} ({why})")
                return

    def _count(self, m):
        self.counts["good" if m > 0 else "bad"] += 1

    def _drop_impacts(self, lo, hi, marks):
        """Remove 'impact flash' labels in ticks lo..hi: the black-and-white flash at the
        start of a death screen looks like an impact frame but isn't a hit you landed."""
        keep = []
        for ev in self.events:
            i, mk, why = ev
            if why == "impact flash" and lo <= i <= hi:
                if 0 <= i < len(marks) and marks[i] == mk:
                    marks[i] = 0
                self.counts["good"] -= 1
                continue
            keep.append(ev)
        self.events = keep

    def _duel_step(self, vrow, keys, mrow):
        """Feed one tick to the sword model and refresh its advice (cheap: one GRU pass)."""
        if DUEL is None:
            return
        self.duel_hist = (self.duel_hist + [DUEL.build_x(vrow, keys, mrow)])[-DUEL.SEQ:]
        if self.duel is None or len(self.duel_hist) < DUEL.SEQ:
            self.duel_adv = None
            return
        try:
            self.duel_adv = DUEL.advise(self.duel, np.stack(self.duel_hist), keys)
        except Exception:
            self.duel_adv = None

    def sword_line(self, vrow):
        """One line of sword coaching for the feed, from the vision + sword model."""
        parts = []
        thr = VIS.threat_text(vrow) if VIS else ""
        if thr:
            parts.append(thr)
        d = self.duel_adv if self.duel_ok else None
        if d:
            pp = f"{d['p_parry'] * 100:.0f}%" if d.get("parry_learned", True) else "n/a"
            parts.append(f"best sword move: {d['best']} (impact {d['p_impact'] * 100:.0f}%, "
                         f"parry {pp}, get hit {d['p_hit'] * 100:.0f}%)")
        elif VIS and vrow[VIS.VI["en_seen"]] > 0.3 and vrow[VIS.VI["en_turn_peak"]] > 6:
            parts.append("enemy is swinging fast: meet their blade with yours to parry")
        elif VIS and vrow[VIS.VI["tags_known"]] > 0.5 and vrow[VIS.VI["tag_bare"]] > 0.5:
            # enemy in front with no sword seen: maybe sheathed, so an iai draw-cut can come.
            # docs/game_notes.md "Combat" (11 Dec): a still guard across the cut stopped it (one clip)
            parts.append(STILL_GUARD_TIP)
        return ("SWORD: " + "; ".join(parts)) if parts else ""

    def live_advice(self, frames, acts, times, post, labels, vision):
        """Every advice_every seconds while you play. Best move, rule tips and the sword line (threat radar)
        are live help: only with the practice switch on (self.live_help). The status line is not advice."""
        if self.net is None:
            post(f"[collecting data: {len(frames)} moments, "
                 f"{self.counts['good']} good / {self.counts['bad']} bad so far]")
        if not self.live_help:
            return
        if self.net is not None:
            try:
                self._advise(frames, acts, times, post, labels)
            except Exception as e:
                post(f"[advice failed: {e}]")
        rules = rule_findings(acts, self.events, vision=vision or None)
        if rules:
            post(rules[0])
        if vision:
            sl = self.sword_line(vision[-1])
            if sl:
                post(sl)

    def _advise(self, frames, acts, times, post, labels):
        n = 44
        f = torch.from_numpy(np.stack(frames[-n:]))
        a = torch.from_numpy(np.stack(acts[-n:]))
        q_all, q_act = analyse(self.net, f[:-2], f[1:-1], a[1:-1], self.device)
        post(self._live_text(q_all, q_act, a[1:-1].numpy(), times[-n:][1:-1], labels))

    # ---- report
    def _how_you_die_lines(self, recent=10):
        """'How you die' + counter direction (tools/akayuki_deaths.py) over the newest labelled recorder-v2
        sessions (swings.json), and the coach export next to the report. A session recorded just now is
        not labelled yet (HUD reader + labeller run afterwards), so it joins from its next report on."""
        try:
            import akayuki_deaths as DEATHS
            folders = DEATHS.labelled_sessions()[-recent:]
            L = DEATHS.report_lines(folders)
            if not folders and VIS is not None and self.vision_arr is not None and len(self.vision_arr):
                fight = float((self.vision_arr[:, VIS.VI["en_seen"]] > 0.3).sum()) * TICK
                L += [f"- {x}" for x in DEATHS.recording_guide(fight)]
            if folders:
                md, _ = DEATHS.export_for_coach(folders, OUT_DIR, stamp=f"{datetime.datetime.now():%Y%m%d_%H%M%S}")
                L.append(f"- For a human coach: {md.name} (+ .csv with every death) in {OUT_DIR.name}/.")
            return L
        except Exception as e:  # noqa: BLE001  (the rest of the report must still be written)
            return ["", "## How you die", f"- (not available: {e})"]

    def write_report(self):
        OUT_DIR.mkdir(exist_ok=True)
        path = OUT_DIR / f"report_{datetime.datetime.now():%Y%m%d_%H%M%S}.md"
        L = ["# AKAYUKI coach report", ""]
        if self.cur is None:
            L.append("Not enough gameplay was recorded this session.")
        else:
            frames, acts, times = self.cur
            L.append(f"Recorded {len(frames)} moments ({fmt(times[-1])} of play): "
                     f"{self.counts['good']} impact flashes / good marks, "
                     f"{self.counts['bad']} deaths / bad marks.")
            if self.laptop:
                L.append(f"Model: LAPTOP MODE, frozen FP16 ONNX models exported "
                         f"{self.laptop_meta['exported']} from the desktop (no training here). This "
                         f"session is saved in outbox/: to train on it, copy it to a PC with an NVIDIA "
                         f"GPU (python tools/akayuki_laptop.py pack, then import there)")
            else:
                L.append(f"Model: {self.last_train or 'not retrained this session'}")
            if self.mouse_note:
                L.append(f"Mouse: {self.mouse_note}")
            L += ["", "## Rules check (game basics)"]
            found = rule_findings(acts, self.events, vision=self.vision_arr)
            kinds = {}
            for _, _, why in self.events:
                kinds[why] = kinds.get(why, 0) + 1
            L.append("Labels this session: " + (", ".join(f"{v} x {k}" for k, v in
                                                          sorted(kinds.items())) or "none"))
            L += [f"- {r[6:]}" for r in found] or ["- Not enough play yet to check the basics."]
            L += ["", "## Cursor (sword) movement"]
            L += [f"- {t}" for t in dot_insights(self.mouse_arr, self.events, self.vision_arr)] or \
                ["- No cursor data recorded this session."]
            L += ["", "## Sword fighting (your blade, enemy blades, threats)"]
            sw = DUEL.sword_insights(self.vision_arr, self.events) if DUEL else []
            L += [f"- {t}" for t in sw] or ["- No vision data recorded this session."]
            if self.vision is not None:
                rd = self.vision.reader
                L.append(f"- Enemy blades were read with: {rd.steel_mode}."
                         + ("" if rd.net_enemy else " Until BladeNet passes on enemy blades, "
                            "enemy-blade readings and parry counts are rough (label more with "
                            "akayuki_label.py)."))
                L.append(f"- Your blade was read with: {rd.own_mode}.")
                h = getattr(self.vision, "helper", None)
                if h is not None:
                    why = ", ".join(f"{k} {v}" for k, v in sorted(h.reasons.items(), key=lambda kv: -kv[1]))
                    L.append(f"- Enemy distance: RangeNet every frame; the depth model was asked {h.asked} times "
                             f"when unsure ({why or 'never needed'}), {h.answered} answers"
                             + (f"; helper stopped: {h.error}" if h.error else "")
                             + " (saved as RangeNet training data).")
                elif getattr(self.vision.reader, "range", None) is not None:
                    L.append("- Enemy distance: RangeNet every frame (no depth helper on this machine).")
                if self.vision.collected:
                    n_lab = len(list(self.frames_dir.glob("*.jpg")))
                    L.append(f"- Saved {self.vision.collected} new frames with enemies to "
                             f"{self.frames_dir.relative_to(HERE).as_posix()}/ for labelling "
                             f"({n_lab} there in total).")
            if self.duel is None and DUEL:
                L.append("- The sword model trains after sessions recorded with vision; its "
                         "live 'best sword move' advice starts after that.")
            ev_k = [(i, _kind(w, mk)) for i, mk, w in self.events]
            best_open, open_share = None, {}
            if DUEL:
                L += ["", "## Sword exchanges (all your sessions)"]
                try:
                    lines, best_open = DUEL.exchange_insights(all_session_events(), want_best=True)
                    L += [f"- {t}" for t in lines]
                    mine = DUEL.exchanges(acts, self.vision_arr, ev_k)
                    for ex in mine:
                        open_share[ex["opening"]] = open_share.get(ex["opening"], 0) + 1 / len(mine)
                except Exception as e:
                    L.append(f"- (exchange analysis failed: {e})")
            L += self._how_you_die_lines()
            L += ["", "## How reliable this session's readings were"]
            chk, _ = event_check(ev_k, self.vision_arr)
            L += [f"- {t}" for t in chk] or ["- Not enough events to cross-check."]
            if self.rec_note:
                L.append(f"- Recorder v2: {self.rec_note}.")
            if self.video_note:
                L.append(f"- Session video: {self.video_note}. Re-read it after a better BladeNet "
                         "with  python tools/akayuki_reread.py")
            if self.gpu_note:
                L.append(f"- GPU mode: {self.gpu_note}.")
            now_stats = session_stats(acts, ev_k, float(times[-1]) / 60.0, open_share)
            advice_log = _load_advice()
            judged, bad_tips = judge_advice(advice_log, now_stats)
            L += ["", "## Did the last advice help?"]
            L += judged or ["- No earlier advice to judge yet (it's checked from the next session on)."]
            tips_given = []
            L += ["", "## Game basics the coach starts with"]
            L += [f"- {b}" for b in KNOWLEDGE["basics"]]
            labels = self._labels_total()
            if labels < MIN_LABELS:
                L += ["", f"> Only {labels} labelled moments in total. The best-move advice is "
                      "rough until you have played several sessions with more impacts and deaths."]
            if self.net is None or len(frames) < 10:
                L += ["", "No trained model yet, so no advice. This session's data is saved; "
                      "play more and it will start coaching you."]
            else:
                f = torch.from_numpy(frames)
                a = torch.from_numpy(acts[1:-1])
                tm = times[1:-1]
                q_all, q_act = analyse(self.net, f[:-2], f[1:-1], a, self.device)
                regret = (q_all.max(1).values - q_act).clamp(min=0)
                match = float((regret < 0.1).float().mean()) * 100
                L += ["", "## Overall",
                      f"- Your inputs matched the model's best choice {match:.0f}% of the time.",
                      f"- Average predicted outcome of what you did: {q_act.mean():+.2f} "
                      f"(best available on average: {q_all.max(1).values.mean():+.2f})."]
                L += ["", "## What you did wrong (biggest missed opportunities)"]
                # staggered / weakened / safe zone (and the second after): your inputs couldn't decide it
                nc = no_control(self.vision_arr)
                if len(nc) == len(frames):
                    nc = np.convolve(nc.astype(float), np.ones(5), "full")[:len(nc)] > 0
                    nc = nc[1:-1]
                else:
                    nc = np.zeros(len(tm), bool)
                n_skip = 0
                shown, last_t = 0, -99
                for i in regret.argsort(descending=True).tolist():
                    if regret[i] < 0.2 or shown >= 6:
                        break
                    if nc[i]:
                        n_skip += 1
                        continue
                    if shown and abs(tm[i] - last_t) < 4:
                        continue
                    b = int(q_all[i].argmax())
                    L.append(f"- **{fmt(tm[i])}**: you did *{vec_name(a[i])}* "
                             f"(predicted {q_act[i]:+.2f}). Better: *{CAND_NAMES[b]}* "
                             f"({q_all[i, b]:+.2f}).")
                    shown += 1
                    last_t = tm[i]
                if not shown:
                    L.append("- No clear big mistakes found.")
                if n_skip:
                    L.append(f"- ({n_skip} moment(s) left out: you were staggered, weakened or in a safe zone.)")
                if nc.any():
                    st = self.vision_arr
                    L.append(f"- You were staggered {(st[:, VIS.VI['staggered']] > 0.3).sum() * TICK:.0f} s and "
                             f"weakened {(st[:, VIS.VI['weakened']] > 0.3).sum() * TICK:.0f} s this session.")
                L += ["", "## What you did right"]
                good = ((regret < 0.05) & (q_act > 0.3)) & torch.from_numpy(~nc)
                gi = [i for i in range(len(tm)) if good[i]]
                if gi:
                    for i in gi[::max(1, len(gi) // 5)][:5]:
                        L.append(f"- **{fmt(tm[i])}**: *{vec_name(a[i])}* was the right call "
                                 f"(predicted {q_act[i]:+.2f}).")
                else:
                    L.append("- Nothing the model is confident was good yet.")
                eff, order_k = self._effects(q_all)
                L += ["", "## What the model learned about the game",
                      "Average change in predicted outcome when adding each input:", ""]
                for i in reversed(order_k):
                    L.append(f"- {pretty(KEYS[i])}: {eff[i]:+.2f}")
                # tips are tracked: ones that made your results worse when you followed them
                # (2+ sessions) are not given again
                more = [KEYS[i] for i in reversed(order_k) if eff[i] > 0 and f"more:{KEYS[i]}" not in bad_tips][:3]
                # the exchange tip ("open with dash") is backed by won / lost exchanges, so it
                # beats a general "rely less on Shift" for the same key
                open_key = {"dash": "shift", "attack": "mouse_left", "kick": "f", "jump": "space",
                            "back off": "s"}.get(best_open)
                less = [KEYS[i] for i in order_k if eff[i] < 0 and f"less:{KEYS[i]}" not in bad_tips
                        and KEYS[i] != open_key][:2]
                tips_given = [{"id": f"more:{k}", "text": f"use more {pretty(k)}"} for k in more] + \
                             [{"id": f"less:{k}", "text": f"rely less on {pretty(k)}"} for k in less]
                if best_open and f"open:{best_open}" not in bad_tips:
                    tips_given.append({"id": f"open:{best_open}", "text": f"open exchanges with {best_open}"})
                L += ["", "## How to improve"]
                n_tip = 1
                if more:
                    L.append(f"{n_tip}. Use more of: {', '.join(pretty(k) for k in more)}.")
                    n_tip += 1
                if less:
                    L.append(f"{n_tip}. Rely less on: {', '.join(pretty(k) for k in less)}.")
                    n_tip += 1
                if best_open and f"open:{best_open}" not in bad_tips:
                    L.append(f"{n_tip}. Open sword exchanges with **{best_open}** (it wins more of "
                             "your exchanges, see above).")
                    n_tip += 1
                L += [f"{n_tip}. Review the timestamps above in your own footage and practise the "
                      "better move in the same situation.",
                      f"{n_tip + 1}. Play more sessions: every kill-feed line and death teaches it more.",
                      "", "_Next session's report checks whether you followed these and whether "
                      "your results improved; tips that don't help get dropped._"]
            advice_log["sessions"] = (advice_log["sessions"] + [{"stamp": self.stamp, "stats": now_stats,
                                                                 "tips": tips_given}])[-50:]
            try:
                _save_advice(advice_log)
            except Exception as e:
                L.append(f"\n_(could not save the advice log: {e})_")
        path.write_text("\n".join(L), encoding="utf-8")
        print("\n" + "\n".join(L) + f"\n\nSaved to {path}")
        return path


# ---------------------------------------------------------------- overlay
BG, FG, DIM = "#0d0b0e", "#f3ede2", "#a09688"
TAG_COLORS = {"NEXT": "#d8b66a", "RIGHT": "#8fd9ae", "WRONG": "#ff5a63",
              "SHOULD HAVE": "#f0a85a", "GAME INFO": "#9cc3e6"}


def _hwnd(root):
    import ctypes
    root.update_idletasks()
    return ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()


class Overlay:
    """Small always-on-top window shown over your game. Public methods are thread-safe;
    the Tk loop runs on the main thread."""

    def __init__(self, opacity, corner, click_through, on_stop, on_ask):
        self.on_stop, self.on_ask = on_stop, on_ask
        self.q = queue.Queue()
        self.hidden = False
        r = self.root = tk.Tk()
        r.title("AKAYUKI Coach")
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        try:
            r.attributes("-alpha", opacity)
        except tk.TclError:
            pass
        r.configure(bg=BG)
        r.report_callback_exception = self._cb_exc

        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        x = sw - 480 if "right" in corner else 20
        y = 60 if "top" in corner else max(sh - 460, 20)
        r.geometry(f"+{x}+{y}")

        head = tk.Frame(r, bg="#1a1619")
        head.pack(fill="x")
        title = tk.Label(head, text="  AKAYUKI Coach  (drag to move)", bg="#1a1619",
                         fg=DIM, font=("Segoe UI", 9))
        title.pack(side="left", pady=3)
        self.stop_btn = tk.Button(head, text="Stop & report", command=self._stop,
                                  bg="#7a1f27", fg="white", relief="flat",
                                  font=("Segoe UI", 8), padx=6)
        self.stop_btn.pack(side="right", padx=4, pady=2)
        tk.Button(head, text="Hide", command=self._toggle, bg="#2a2327", fg="white",
                  relief="flat", font=("Segoe UI", 8), padx=6).pack(side="right", pady=2)
        for w in (head, title):
            w.bind("<Button-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)

        self.body = tk.Frame(r, bg=BG)
        self.body.pack(fill="both", expand=True)
        self.text = tk.Text(self.body, width=54, height=16, wrap="word", bg=BG, fg=FG,
                            font=("Segoe UI", 10), relief="flat", padx=8, pady=6,
                            state="disabled", highlightthickness=0, cursor="arrow")
        self.text.pack(fill="both", expand=True)
        for name, color in TAG_COLORS.items():
            self.text.tag_configure(name, foreground=color, font=("Segoe UI", 10, "bold"))
        self.text.tag_configure("dim", foreground=DIM, font=("Segoe UI", 8))
        self.text.tag_configure("you", foreground="#d8b66a", font=("Segoe UI", 10, "bold"))
        self.text.tag_configure("coach", foreground="#8fd9ae", font=("Segoe UI", 10, "bold"))

        row = tk.Frame(self.body, bg=BG)
        row.pack(fill="x", padx=6, pady=(0, 6))
        self.entry = tk.Entry(row, bg="#1a1619", fg=FG, insertbackground=FG,
                              relief="flat", font=("Segoe UI", 10))
        self.entry.pack(side="left", fill="x", expand=True, ipady=3)
        self.entry.bind("<Return>", lambda e: self._submit())
        self.entry.bind("<Button-1>", lambda e: self.entry.focus_force())
        tk.Button(row, text="Best move", command=self._submit, bg="#2a2327", fg="white",
                  relief="flat", font=("Segoe UI", 9), padx=8).pack(side="right", padx=(4, 0))

        self._append("Starting up...")
        r.after(200, self._poll)

        if sys.platform == "win32":
            try:  # keep the overlay out of the frames the model learns from
                import ctypes
                ctypes.windll.user32.SetWindowDisplayAffinity(_hwnd(r), 0x11)
            except Exception:
                pass
            if click_through:
                try:
                    import ctypes
                    h = _hwnd(r)
                    style = ctypes.windll.user32.GetWindowLongW(h, -20)
                    ctypes.windll.user32.SetWindowLongW(h, -20, style | 0x80000 | 0x20)
                except Exception:
                    pass

    def post(self, text):
        self.q.put(("msg", text))

    def done(self, text):
        self.q.put(("done", text))

    def run(self):
        self.root.mainloop()

    def _cb_exc(self, exc, val, tb):
        if exc is KeyboardInterrupt:
            self._stop()
        else:
            traceback.print_exception(exc, val, tb)

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _toggle(self):
        if self.hidden:
            self.body.pack(fill="both", expand=True)
        else:
            self.body.pack_forget()
        self.hidden = not self.hidden

    def _stop(self):
        self.stop_btn.config(text="Working...", state="disabled")
        self.on_stop()

    def _submit(self):
        self.entry.delete(0, "end")
        self.on_ask()

    def _append(self, block):
        t = self.text
        t.config(state="normal")
        for raw in block.splitlines():
            line = raw.strip()
            if not line:
                continue
            up = line.upper()
            tag = next((k for k in TAG_COLORS if up.startswith(k + ":")), None)
            if tag:
                t.insert("end", line[:len(tag) + 1], tag)
                t.insert("end", line[len(tag) + 1:] + "\n")
            elif up.startswith("COACH:"):
                t.insert("end", line[:6], "coach")
                t.insert("end", line[6:] + "\n")
            elif line.startswith("[") or line.startswith("("):
                t.insert("end", line + "\n", "dim")
            else:
                t.insert("end", line + "\n")
        t.insert("end", "\n")
        lines = int(t.index("end-1c").split(".")[0])
        if lines > 400:
            t.delete("1.0", f"{lines - 400}.0")
        t.see("end")
        t.config(state="disabled")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                self._append(val)
                if kind == "done":
                    self.stop_btn.config(text="Close", state="normal", command=self.root.destroy)
                    self.root.after(30000, self.root.destroy)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        self.root.after(200, self._poll)


# --------------------------------------------------------------------- HUD
# A game-style heads-up display on a transparent, click-through, full-monitor window.
# The drawing code is backend-agnostic: TkDraw draws it live, PilDraw renders a PNG preview.
# Layout is built around the game's own HUD (lock-on prompt top centre, kill feed right,
# hotbar bottom centre, level/currency bottom right, chat bottom left) so it stays clear of it.
HUD_KEY = "#010203"            # colour Windows treats as see-through
# Palette taken from the game: sumi-ink panels, warm snow-paper text, aged-gold trim,
# vermilion for blood/danger (the "Red" in Steel Blossoms Red), pale jade for good.
H_GOLD, H_GOLD_D = "#d8b66a", "#6b5a3a"
H_RED = "#c8323c"
H_PANEL, H_PANEL2 = "#0d0b0e", "#1a1619"
H_TEXT, H_DIM = "#f3ede2", "#a09688"
H_GOOD, H_BAD, H_WARN, H_INFO = "#8fd9ae", "#ff5a63", "#f0a85a", "#9cc3e6"
HUD_MODES = ("full", "focus", "hidden")
HUD_SLOTS = [("WRONG", "WRONG", H_BAD, "nothing flagged yet"),
             ("RIGHT", "RIGHT", H_GOOD, "waiting for data"),
             ("RULE", "RULE CHECK", H_WARN, "checks your play against the game basics"),
             ("INFO", "GAME INFO", H_INFO, "what the model is learning about the game"),
             ("SWORD", "SWORD", H_GOLD, "blade, enemy steel and threats behind you")]
KEYCAPS = [["q", "w", "e", "r"], ["a", "s", "d", "f"], ["shift", "space"],
           ["mouse_left", "mouse_right"]]
KEYCAP_TEXT = {"shift": "SHIFT", "space": "SPACE", "mouse_left": "L-CLICK",
               "mouse_right": "R-CLICK"}
BASIC_TAGS = {"official": ("OFFICIAL", H_GOOD),
              "fan guides, unverified": ("FAN GUIDES (UNVERIFIED)", H_WARN),
              "seen in game": ("SEEN IN GAME", H_GOLD)}
EVENT_RE = re.compile(r"^\[(\d+:\d{2})\]\s+(?:auto-)?marked (GOOD|BAD)\s*\((.+?)\)")


def short(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


class TkDraw:
    """Draws the HUD on a Tk canvas."""

    def __init__(self, canvas):
        self.c = canvas
        self._fonts = {}

    @staticmethod
    def _font(size, bold=False, mono=False, serif=False):
        fam = "Consolas" if mono else ("Georgia" if serif else "Segoe UI")
        return (fam, -max(8, int(size)), "bold" if bold else "normal")

    def clear(self):
        self.c.delete("all")

    def poly(self, pts, fill="", outline="", width=1):
        self.c.create_polygon(pts, fill=fill, outline=outline, width=width)

    def line(self, pts, color, width=1):
        self.c.create_line(pts, fill=color, width=width, capstyle="round")

    def rect(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.c.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=width)

    def oval(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.c.create_oval(x1, y1, x2, y2, fill=fill, outline=outline, width=width)

    def arc(self, x1, y1, x2, y2, start, extent, color, width):
        self.c.create_arc(x1, y1, x2, y2, start=start, extent=extent, style="arc",
                          outline=color, width=width)

    def text(self, x, y, s, size, color, bold=False, mono=False, anchor="nw", serif=False):
        self.c.create_text(x, y, text=s, fill=color, font=self._font(size, bold, mono, serif),
                           anchor=anchor)

    def measure(self, s, size, bold=False, mono=False, serif=False):
        import tkinter.font as tkfont
        key = (int(size), bold, mono, serif)
        f = self._fonts.get(key)
        if f is None:
            fam, sz, wt = self._font(size, bold, mono, serif)
            f = self._fonts[key] = tkfont.Font(family=fam, size=sz, weight=wt)
        return f.measure(s)


class PilDraw:
    """Renders the same HUD into a PNG (used by --preview). Same alpha as the live window."""
    ANCHORS = {"nw": "la", "n": "ma", "ne": "ra", "w": "lm", "center": "mm", "e": "rm",
               "sw": "ld", "s": "md", "se": "rd"}

    def __init__(self, w, h, alpha=0.85):
        from PIL import ImageDraw
        self.img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.a = int(alpha * 255)
        self._fonts = {}

    def _col(self, c):
        return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16), self.a) if c else None

    def _font(self, size, bold, mono, serif=False):
        from PIL import ImageFont
        key = (int(size), bold, mono, serif)
        if key not in self._fonts:
            if serif and not mono:
                names = ["georgiab.ttf", "DejaVuSerif-Bold.ttf"] if bold else \
                        ["georgia.ttf", "DejaVuSerif.ttf"]
            elif mono:
                names = ["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold else \
                        ["consola.ttf", "DejaVuSansMono.ttf"]
            else:
                names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
                        ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
            font = None
            for n in names:
                try:
                    font = ImageFont.truetype(n, max(8, int(size)))
                    break
                except OSError:
                    continue
            self._fonts[key] = font or ImageFont.load_default()
        return self._fonts[key]

    def clear(self):
        self.d.rectangle([0, 0, self.img.width, self.img.height], fill=(0, 0, 0, 0))

    def poly(self, pts, fill="", outline="", width=1):
        xy = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
        if fill:
            self.d.polygon(xy, fill=self._col(fill))
        if outline:
            self.d.line(xy + [xy[0]], fill=self._col(outline), width=max(1, int(width)))

    def line(self, pts, color, width=1):
        xy = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
        self.d.line(xy, fill=self._col(color), width=max(1, int(width)))

    def rect(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.d.rectangle([x1, y1, x2, y2], fill=self._col(fill),
                         outline=self._col(outline), width=max(1, int(width)))

    def oval(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.d.ellipse([x1, y1, x2, y2], fill=self._col(fill), outline=self._col(outline),
                       width=max(1, int(width)))

    def arc(self, x1, y1, x2, y2, start, extent, color, width):
        a0 = (-start) % 360
        self.d.arc([x1, y1, x2, y2], a0, a0 - extent, fill=self._col(color),
                   width=max(1, int(width)))

    def text(self, x, y, s, size, color, bold=False, mono=False, anchor="nw", serif=False):
        f = self._font(size, bold, mono, serif)
        try:
            self.d.text((x, y), s, font=f, fill=self._col(color), anchor=self.ANCHORS[anchor])
        except ValueError:
            self.d.text((x, y), s, font=f, fill=self._col(color))

    def measure(self, s, size, bold=False, mono=False, serif=False):
        return self.d.textlength(s, font=self._font(size, bold, mono, serif))


class Hud:
    """All HUD data and the drawing code. post/update_state/finish/toggle are thread-safe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {}
        self.slots = {}       # WRONG/RIGHT/RULE/INFO -> (text, time received)
        self.events = []      # (clock text, label, colour)
        self.toast = None     # (title, sub, colour, expires)
        self.status = ("", 0.0)
        self.intro, self.intro_until = [], 0.0
        self.visible = True
        self.mode = 0         # F7 cycles: 0 full, 1 focus (move + swords only), 2 hidden
        self.done, self.done_at = None, 0.0
        self.stopping = False
        self.live = {}        # freshest vision reading (blade, enemy steel, threats, advice)

    # ---- feeding it
    def toggle(self):
        self.mode = (self.mode + 1) % len(HUD_MODES)
        self.visible = self.mode != 2

    def update_live(self, d):
        self.live = d or {}

    def update_state(self, d):
        self.state = d

    def finish(self, msg):
        with self.lock:
            self.done, self.done_at = str(msg), time.time()

    def post(self, text):
        now = time.time()
        lines = [x.strip() for x in str(text).splitlines() if x.strip()]
        if not lines:
            return
        with self.lock:
            if lines[0].upper().startswith("GAME BASICS"):
                self.intro, self.intro_until = lines[1:], now + 18
                return
            for ln in lines:
                up = ln.upper()
                m = EVENT_RE.match(ln)
                if m:
                    ts, kind, why = m.groups()
                    good = kind == "GOOD"
                    if why == "manual":
                        label, sub = ("GOOD (manual)" if good else "BAD (manual)"), "marked by you"
                    elif why == "parry":
                        label, sub = "PARRY", "blades met and you stayed safe"
                    elif why == "took a hit":
                        label, sub = "HIT TAKEN", "red flash, but you survived"
                    elif why.startswith("landed"):
                        kind = why.split(":")[-1].strip()
                        label, sub = {"kill": ("KILL", "+100 XP"), "sever": ("SEVERED", "+25 XP"),
                                      "wound": ("WOUNDED", "+8 XP")}.get(kind, ("HIT", "landed"))
                    elif good:
                        label, sub = "IMPACT", "good moment logged"
                    else:
                        label, sub = "DEATH", "bad moment logged"
                    col = H_GOOD if good else H_BAD
                    self.events = (self.events + [(ts, label, col)])[-6:]
                    self.toast = (label, sub, col, now + 3.5)
                    continue
                for tag, key in (("WRONG:", "WRONG"), ("RIGHT:", "RIGHT"),
                                 ("RULE:", "RULE"), ("GAME INFO:", "INFO"),
                                 ("SWORD:", "SWORD")):
                    if up.startswith(tag):
                        self.slots[key] = (ln[len(tag):].strip(), now)
                        break
                else:
                    if not up.startswith(("NEXT:", "COACH:")):
                        self.status = (ln, now + 8)

    # ---- drawing helpers
    def _fit(self, s, size, maxw, bold=False, serif=False):
        while size > 14 and self.dr.measure(s, size, bold, False, serif) > maxw:
            size -= 2
        return size

    def _wrap(self, s, size, maxw, max_lines=2, bold=False):
        dr, lines, cur = self.dr, [], ""
        for w in s.split():
            t = (cur + " " + w).strip()
            if cur and dr.measure(t, size, bold) > maxw:
                lines.append(cur)
                cur = w
            else:
                cur = t
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last = lines[-1]
            while last and dr.measure(last + "…", size, bold) > maxw:
                last = last[:-1]
            lines[-1] = last.rstrip() + "…"
        return lines

    def _seal(self, x, y, size):
        """A small vermilion hanko-style seal (square with an inner notch)."""
        dr, p = self.dr, self.p
        dr.rect(x, y, x + size, y + size, H_RED, "", 1)
        m = max(2, size // 4)
        dr.rect(x + m, y + m, x + size - m, y + size - m, "", H_TEXT, max(1, p(1)))

    def _panel(self, x1, y1, x2, y2, title=None, chip=None, accent=H_GOLD):
        dr, p = self.dr, self.p
        ln, lw = p(30), max(2, p(3))
        dr.rect(x1, y1, x2, y2, H_PANEL, H_GOLD_D, max(1, p(1)))
        dr.rect(x1 + p(5), y1 + p(5), x2 - p(5), y2 - p(5), "", H_PANEL2, max(1, p(1)))
        # gold corner brackets (top-left, bottom-right) and a red banner strip on the left
        dr.line([x1, y1 + ln, x1, y1, x1 + ln, y1], accent, lw)
        dr.line([x2 - ln, y2, x2, y2, x2, y2 - ln], accent, lw)
        dr.rect(x1, y1 + p(44), x1 + max(3, p(4)), y2 - p(44), H_RED, "", 1)
        if title:
            self._seal(x1 + p(20), y1 + p(15), p(14))
            dr.text(x1 + p(42), y1 + p(11), title, p(16), accent, bold=True, serif=True)
            dr.line([x1 + p(20), y1 + p(40), x2 - p(20), y1 + p(40)], H_GOLD_D, max(1, p(1)))
        if chip:
            dr.text(x2 - p(22), y1 + p(14), chip[0], p(14), chip[1], bold=True, anchor="ne")

    def _chip(self, W, now, text, status=None):
        dr, p = self.dr, self.p
        tw = dr.measure(text, p(15))
        x2 = W - p(24)
        x1 = x2 - tw - p(50)
        y1, y2 = p(34), p(66)
        dr.rect(x1, y1, x2, y2, H_PANEL, H_GOLD_D, max(1, p(1)))
        r, cx, cy = p(6), x1 + p(18), (y1 + y2) // 2
        dr.oval(cx - r, cy - r, cx + r, cy + r, H_RED if int(now * 1.6) % 2 == 0 else H_GOLD_D)
        dr.text(x1 + p(34), y1 + p(7), text, p(15), H_TEXT)
        if status:
            dr.text(x2, y2 + p(8), short(status, 90), p(14), H_DIM, anchor="ne")

    def _banner(self, W, st, now, done, stopping, status_text):
        dr, p = self.dr, self.p
        if done:
            label, main, sub, col = "SESSION COMPLETE", "REPORT SAVED", short(done, 70), H_GOOD
        elif stopping:
            label, main, col = "FINISHING", "ANALYSING YOUR SESSION", H_WARN
            sub = status_text or "training the model and writing your report..."
        elif st.get("best"):
            label, main, col = "BEST MOVE NOW", st["best"], H_GOLD
            qa = st.get("q_act")
            sub = f"predicted {st.get('best_q', 0):+.2f}" + \
                  (f"   ·   what you're doing {qa:+.2f}" if qa is not None else "")
        elif st.get("trained"):
            label, main, sub, col = "BEST MOVE NOW", "READING THE FIGHT", "one moment...", H_GOLD
        else:
            label, main, col = "COACH STATUS", "LEARNING YOUR PLAY", H_WARN
            sub = "impacts and deaths label themselves · it trains when you stop"
        bw, bh = p(660), p(94)
        x1 = (W - bw) // 2
        y1, x2, y2 = p(18), x1 + bw, p(18) + bh     # top edge: keeps the middle of the fight clear
        cut = p(6)
        dr.poly([x1 + cut, y1, x2 - cut, y1, x2, y1 + cut, x2, y2 - cut, x2 - cut, y2,
                 x1 + cut, y2, x1, y2 - cut, x1, y1 + cut], H_PANEL, col, max(2, p(3)))
        ym, d = (y1 + y2) // 2, p(7)
        for dx in (x1 + p(20), x2 - p(20)):
            dr.poly([dx, ym - d, dx + d, ym, dx, ym + d, dx - d, ym], H_RED)
        dr.line([x1 + p(40), y2 - p(7), x2 - p(40), y2 - p(7)], H_GOLD_D, max(1, p(1)))
        cx = (x1 + x2) // 2
        dr.text(cx, y1 + p(9), label, p(13), col, bold=True, anchor="n")
        size = self._fit(main, p(34), bw - p(110), True, True)
        dr.text(cx, y1 + p(26), main, size, H_TEXT, bold=True, anchor="n", serif=True)
        dr.text(cx, y1 + p(68), short(sub, 80), p(15), H_DIM, anchor="n")
        return y2

    def _toast(self, W, y, toast, now):
        dr, p = self.dr, self.p
        title, sub, col, until = toast
        tw, th = p(440), p(68)
        x1 = (W - tw) // 2
        y1, x2, y2 = y + p(14), x1 + tw, y + p(14) + th
        cut = p(5)
        dr.poly([x1 + cut, y1, x2 - cut, y1, x2, y1 + cut, x2, y2 - cut, x2 - cut, y2,
                 x1 + cut, y2, x1, y2 - cut, x1, y1 + cut], H_PANEL, col, max(2, p(3)))
        cx = (x1 + x2) // 2
        dr.text(cx, y1 + p(7), title, p(28), col, bold=True, anchor="n", serif=True)
        dr.text(cx, y1 + p(44), sub, p(14), H_DIM, anchor="n")

    def _status_panel(self, st):
        dr, p = self.dr, self.p
        x1, y1, x2, y2 = p(24), p(640), p(364), p(1080)
        trained = st.get("trained")
        self._panel(x1, y1, x2, y2, "STATUS",
                    ("COACHING", H_GOLD) if trained else ("LEARNING", H_WARN))
        # outcome ring
        cx, cy, r, rw = x1 + p(84), y1 + p(120), p(50), p(9)
        dr.oval(cx - r, cy - r, cx + r, cy + r, "", H_PANEL2, rw)
        qa = st.get("q_act")
        if qa is not None:
            frac = max(0.02, min(1.0, (qa + 1) / 2))
            col = H_GOOD if qa > 0.25 else (H_BAD if qa < -0.25 else H_WARN)
            dr.arc(cx - r, cy - r, cx + r, cy + r, 90, -359.0 * frac, col, rw)
            dr.text(cx, cy - p(8), f"{qa:+.2f}", p(22), H_TEXT, bold=True, mono=True, anchor="center")
        else:
            dr.text(cx, cy - p(8), "--", p(22), H_DIM, bold=True, mono=True, anchor="center")
        dr.text(cx, cy + p(16), "YOUR ODDS", p(10), H_DIM, anchor="center")
        # numbers
        sw, ld = st.get("swings", 0), st.get("landed", 0)
        rows = [("TIME", fmt(st.get("t", 0)), H_TEXT),
                ("IMPACTS", str(st.get("impacts", 0)), H_GOOD),
                ("DEATHS", str(st.get("deaths", 0)), H_BAD),
                ("SWINGS HIT", f"{ld}/{sw}" if sw else "-", H_TEXT)]
        for i, (lab, val, col) in enumerate(rows):
            y = y1 + p(76) + i * p(27)
            dr.text(x1 + p(160), y + p(3), lab, p(13), H_DIM)
            dr.text(x2 - p(22), y, val, p(17), col, bold=True, mono=True, anchor="ne")
        # confidence bar
        conf = max(0.0, min(1.0, st.get("labels", 0) / MIN_LABELS))
        by = y1 + p(196)
        dr.text(x1 + p(22), by, "COACH CONFIDENCE", p(12), H_DIM)
        dr.text(x2 - p(22), by, f"{conf * 100:.0f}%", p(12), H_TEXT, bold=True, mono=True, anchor="ne")
        bx1, bx2 = x1 + p(22), x2 - p(22)
        dr.rect(bx1, by + p(20), bx2, by + p(28), H_PANEL2, H_GOLD_D, 1)
        if conf > 0:
            dr.rect(bx1, by + p(20), bx1 + int((bx2 - bx1) * conf), by + p(28), H_GOLD, "", 1)
        # keys being read
        held = set(st.get("held", []))
        iw, gap, kh = (x2 - x1) - p(32), p(8), p(42)
        y = y1 + p(238)
        for row in KEYCAPS:
            n = len(row)
            kw = (iw - gap * (n - 1)) // n
            for i, k in enumerate(row):
                kx = x1 + p(16) + i * (kw + gap)
                on = k in held
                dr.rect(kx, y, kx + kw, y + kh, H_GOLD if on else H_PANEL2,
                        H_GOLD if on else H_GOLD_D, max(1, p(1)))
                fg = "#1a1208" if on else H_DIM
                role = LABELS.get(k, "")
                dr.text(kx + kw // 2, y + (p(4) if role else p(11)), KEYCAP_TEXT.get(k, k.upper()),
                        p(15), fg, bold=True, anchor="n")
                if role:
                    dr.text(kx + kw // 2, y + p(25), short(role, 11), p(11), fg, anchor="n")
            y += kh + p(6)

    def _feed_panel(self, W, slots, events, now, stopping):
        dr, p = self.dr, self.p
        x2 = W - p(24)
        x1, y2 = x2 - p(540), p(1080)
        tw = x2 - x1 - p(44)
        # newest advice first; empty slots shrink to one dim line, so the panel only grows
        # as tall as what it has to say (it stays anchored to the bottom-right corner)
        rows = []
        for key, label, col, empty in HUD_SLOTS:
            txt, ts = slots.get(key, (None, 0.0))
            lines = self._wrap(txt, p(17), tw, 2) if txt else []
            rows.append((-ts if txt else 1, label, col, empty, lines, now - ts))
        rows.sort(key=lambda r: r[0])
        heights = [p(30) + len(r[4]) * p(23) if r[4] else p(26) for r in rows]
        n_ev = max(1, len(events))
        y1 = y2 - (p(56) + sum(heights) + p(40) + n_ev * p(22) + p(14))
        self._panel(x1, y1, x2, y2, "COACH FEED", None if stopping else ("LIVE", H_GOOD))
        y = y1 + p(52)
        for (_, label, col, empty, lines, age), h in zip(rows, heights):
            if lines:
                dr.text(x1 + p(22), y, label, p(13), col, bold=True)
                dr.text(x2 - p(22), y, f"{int(age)}s ago", p(12), H_DIM, anchor="ne")
                tc = H_TEXT if age < 30 else H_DIM
                for j, ln in enumerate(lines):
                    dr.text(x1 + p(22), y + p(21) + j * p(23), ln, p(17), tc)
            else:
                dr.text(x1 + p(22), y, label, p(13), H_DIM, bold=True)
                dr.text(x1 + p(110), y, empty, p(13), H_DIM)
            y += h
        ey = y
        dr.line([x1 + p(22), ey, x2 - p(22), ey], H_GOLD_D, max(1, p(1)))
        dr.text(x1 + p(22), ey + p(8), "EVENT LOG", p(13), H_DIM, bold=True)
        if not events:
            dr.text(x1 + p(22), ey + p(32), "no impacts or deaths yet", p(16), H_DIM)
        for i, (ts, label, col) in enumerate(events[::-1]):
            dr.text(x1 + p(22), ey + p(32) + i * p(22), f"{ts}   {label}", p(16), col, bold=True)

    def _intro_card(self, rows):
        dr, p = self.dr, self.p
        x1, y1, w, row_h = p(24), p(110), p(560), p(60)
        rows = rows[:7]
        self._panel(x1, y1, x1 + w, y1 + p(54) + len(rows) * row_h, "GAME BASICS I START WITH")
        for i, s in enumerate(rows):
            m = re.match(r"\[(.*?)\]\s*(.*)", s)
            tag, body = (m.group(1), m.group(2)) if m else ("", s)
            label, col = BASIC_TAGS.get(tag.lower(), (tag.upper(), H_DIM))
            y = y1 + p(52) + i * row_h
            if label:
                dr.text(x1 + p(22), y, label, p(11), col, bold=True)
            for j, ln in enumerate(self._wrap(body, p(15), w - p(44), 2)):
                dr.text(x1 + p(22), y + p(15) + j * p(19), ln, p(15), H_TEXT)

    def _sword_layer(self, W, H, lv):
        """Over the game world: where to put the cursor to parry, and the enemy's next swing."""
        dr, p = self.dr, self.p
        if lv.get("dead"):
            return
        en, pred, pa = lv.get("enemy"), lv.get("enemy_pred"), lv.get("parry_at")
        fast = lv.get("en_turn", 0) > 6
        # vision positions are fractions of the GAME AREA; map them onto this monitor
        ox, oy, gw, gh = lv.get("rect") or (0, 0, W, H)
        state = lv.get("status")
        if state in ("staggered", "weakened"):
            # your sword can't follow the mouse (staggered) or follows it slowly (weakened)
            msg = ("STAGGERED: your sword won't move. Dash away, don't swing"
                   if state == "staggered" else "WEAKENED: slow sword. Short moves, don't commit to big swings")
            dr.text(ox + 0.5 * gw, oy + 0.78 * gh, msg, p(18), H_BAD if state == "staggered" else H_WARN,
                    bold=True, anchor="s")
            if state == "staggered":
                pa = None                          # you can't parry where the sword won't go
        if en and pred:
            px, py, pang = pred[:3]
            L = en["len"] * gw / 2
            dx, dy = math.cos(pang) * L, math.sin(pang) * L
            dr.line([ox + px * gw - dx, oy + py * gh - dy, ox + px * gw + dx, oy + py * gh + dy],
                    H_WARN, max(2, p(3)))
        if pa and fast:
            x, y, r = ox + pa[0] * gw, oy + pa[1] * gh, p(26)
            dr.oval(x - r, y - r, x + r, y + r, "", H_GOOD, max(2, p(4)))
            dr.line([x - r - p(10), y, x - r + p(8), y], H_GOOD, max(2, p(3)))
            dr.line([x + r - p(8), y, x + r + p(10), y], H_GOOD, max(2, p(3)))
            dr.text(x, y + r + p(6), "PARRY HERE", p(14), H_GOOD, bold=True, anchor="n")

    def _radar(self, lv):
        """Threat radar (from the red arrows) + the sword model's best move."""
        dr, p = self.dr, self.p
        x1, y1, x2, y2 = p(24), p(390), p(364), p(620)
        self._panel(x1, y1, x2, y2, "THREATS")
        cx, cy, r = x1 + p(90), y1 + p(130), p(62)
        dr.oval(cx - r, cy - r, cx + r, cy + r, "", H_GOLD_D, max(1, p(2)))
        dr.oval(cx - p(5), cy - p(5), cx + p(5), cy + p(5), H_TEXT)
        dr.line([cx, cy - r - p(6), cx, cy - r + p(6)], H_DIM, max(1, p(2)))
        thr = lv.get("threats", [])
        behind = 0.0
        for th in thr:
            a, c = th["angle"], th["close"]
            col = H_BAD if c > 0.6 else (H_WARN if c > 0.3 else H_DIM)
            tx, ty = cx + math.sin(a) * r, cy - math.cos(a) * r
            s = p(8) + int(c * p(8))
            dr.oval(tx - s, ty - s, tx + s, ty + s, col)
            if math.cos(a) < -0.3:
                behind = max(behind, c)
        tx = x1 + p(170)
        dr.text(tx, y1 + p(60), f"{len(thr)} locked on", p(16), H_TEXT, bold=True)
        if behind > 0.3:
            dr.text(tx, y1 + p(84), "ENEMY BEHIND!", p(16), H_BAD, bold=True)
        d = lv.get("duel")
        if d:
            for j, ln in enumerate(self._wrap(d["best"], p(14), x2 - tx - p(16), 2)):
                dr.text(tx, y1 + p(112) + j * p(18), ln, p(14), H_GOLD, bold=True)
            pp = f"{d['p_parry'] * 100:.0f}%" if d.get("parry_learned", True) else "n/a"
            dr.text(tx, y1 + p(152), f"hit {d['p_impact'] * 100:.0f}%  parry {pp}", p(12), H_DIM)
            dr.text(tx, y1 + p(170), f"get hit {d['p_hit'] * 100:.0f}%", p(12),
                    H_BAD if d["p_hit"] > 0.4 else H_DIM)
        else:
            own = lv.get("own")
            dr.text(tx, y1 + p(112), "blade " + ("out" if own else "not seen"), p(13), H_DIM)
            dr.text(tx, y1 + p(132), "enemy steel " + ("seen" if lv.get("enemy") else "-"),
                    p(13), H_DIM)
            note = lv.get("duel_note")
            if note:
                for j, ln in enumerate(self._wrap("sword model: " + note, p(11), x2 - tx - p(16), 2)):
                    dr.text(tx, y1 + p(154) + j * p(14), ln, p(11), H_DIM)
        fps = lv.get("fps")
        if fps is not None:
            dr.text(x1 + p(22), y2 - p(24), f"vision {fps:.0f}/s · {lv.get('capture', '')}", p(11),
                    H_BAD if fps < 10 else H_DIM)

    # ---- the whole frame
    def render(self, dr, W, H, now=None, stopping=False):
        now = time.time() if now is None else now
        self.dr = dr
        S = max(0.45, H / 1440.0)
        self.p = lambda v: int(round(v * S))
        with self.lock:
            st, slots = dict(self.state), dict(self.slots)
            events, toast, status = list(self.events[-3:]), self.toast, self.status
            intro, intro_until, done = list(self.intro), self.intro_until, self.done
        status_text = status[0] if now < status[1] else ""
        dr.clear()
        if not self.visible:
            self._chip(W, now, "HUD hidden  ·  F7 show")
            return
        full = self.mode == 0 or done or stopping       # the end of a session always shows everything
        lv = self.live
        if lv and not (done or stopping):
            self._sword_layer(W, H, lv)
        by = self._banner(W, st, now, done, stopping, status_text)
        if toast and now < toast[3]:
            self._toast(W, by, toast, now)
        if full:
            if not (intro and now < intro_until):
                self._radar(lv)
            self._status_panel(st)
            self._feed_panel(W, slots, events, now, stopping or bool(done))
            if intro and now < intro_until:
                self._intro_card(intro)
        nxt = "F7 focus" if self.mode == 0 else "F7 hide"
        self._chip(W, now, f"REC {fmt(st.get('t', 0))}   ·   F10 stop & report   ·   {nxt}",
                   status_text if not stopping else None)


def _hwnd_of(root):
    import ctypes
    root.update_idletasks()
    return ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()


class HudOverlay:
    """The transparent full-monitor window the Hud is drawn on (Windows)."""

    def __init__(self, hud, stop, geom, opacity=0.85, click_through=True, tick=None):
        self.hud, self.stop, self.tick = hud, stop, tick
        x, y, w, h = geom
        self.w, self.h = w, h
        r = self.root = tk.Tk()
        r.title("AKAYUKI HUD")
        r.overrideredirect(True)
        try:
            r.attributes("-topmost", True)
            r.attributes("-transparentcolor", HUD_KEY)
            r.attributes("-alpha", max(0.3, min(1.0, opacity)))
        except tk.TclError as e:
            r.destroy()
            raise RuntimeError("see-through HUD windows need Windows") from e
        r.configure(bg=HUD_KEY)
        r.geometry(f"{w}x{h}+{x}+{y}")
        self.canvas = tk.Canvas(r, width=w, height=h, bg=HUD_KEY, highlightthickness=0, bd=0)
        self.canvas.pack()
        self.dr = TkDraw(self.canvas)
        r.report_callback_exception = self._cb_exc
        r.update()
        self._win_styles(click_through)
        r.after(100, self._tick)

    def _win_styles(self, click_through):
        if sys.platform != "win32":
            return
        try:
            import ctypes
            u = ctypes.windll.user32
            h = _hwnd_of(self.root)
            # layered + tool window (no taskbar button) + never takes focus from the game
            style = u.GetWindowLongW(h, -20) | 0x80000 | 0x80 | 0x08000000
            if click_through:
                style |= 0x20     # mouse clicks pass straight through to the game
            u.SetWindowLongW(h, -20, style)
            u.SetWindowPos(h, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
            u.SetWindowDisplayAffinity(h, 0x11)   # keep the HUD out of screen captures
        except Exception:
            pass

    def post(self, text):
        self.hud.post(text)

    def done(self, text):
        self.hud.finish(text)

    def run(self):
        self.root.mainloop()

    def _cb_exc(self, exc, val, tb):
        if exc is KeyboardInterrupt:
            self.stop.set()
        else:
            traceback.print_exception(exc, val, tb)

    def _tick(self):
        try:
            if self.tick:
                self.tick()
            self.hud.render(self.dr, self.w, self.h, stopping=self.stop.is_set())
            if self.hud.done and time.time() - self.hud.done_at > 20:
                self.root.destroy()
                return
        except tk.TclError:
            return
        except Exception:
            traceback.print_exc()
        self.root.after(120, self._tick)


def monitor_geometry(index):
    with mss.MSS() as sct:
        mons = sct.monitors
        m = mons[index] if 0 < index < len(mons) else mons[1]
    return m["left"], m["top"], m["width"], m["height"]


def fill_demo(hud):
    hud.post("GAME BASICS I START WITH:\n" + "\n".join(KNOWLEDGE["basics"]))
    for line in [
        "WRONG: at 12:31 you did W + Left click (attack) (+0.12); Space + Left click (attack) "
        "looked better (+0.55)",
        "RIGHT: 68% of your recent inputs matched the model's best choice",
        "RULE: 9 of 13 swings ended with no impact. A missed swing leaves you open, so swing "
        "when you're in range and the opponent is committed.",
        "GAME INFO: right now D looks most helpful (+0.21), W least (-0.18)",
        "[11:02] auto-marked GOOD (impact flash)",
        "[11:48] auto-marked BAD (death screen)",
        "[12:20] auto-marked GOOD (impact flash)",
    ]:
        hud.post(line)
    hud.post("SWORD: enemies locked on from: back-left (close), right (far); best sword move: "
             "swing up-left fast (impact 41%, parry 22%, get hit 9%)")
    hud.update_live({
        "own": {"tip": (0.30, 0.62), "hilt": (0.45, 0.70), "angle": 0, "len": 0.17},
        "enemy": {"x": 0.52, "y": 0.45, "angle": -1.0, "len": 0.12,
                  "p1": (0.49, 0.40), "p2": (0.55, 0.50)},
        "enemy_pred": (0.50, 0.48, -0.6, 0.8), "parry_at": (0.517, 0.51), "en_turn": 9.0,
        "threats": [{"x": 0.3, "y": 0.8, "angle": -2.4, "close": 0.85},
                    {"x": 0.9, "y": 0.5, "angle": 1.6, "close": 0.2}],
        "duel": {"best": "swing up-left fast", "p_impact": 0.41, "p_parry": 0.22,
                 "p_hit": 0.09}})
    hud.update_state({"t": 754, "held": ["w", "mouse_left"], "impacts": 4, "deaths": 2,
                      "trained": True, "labels": 120, "swings": 13, "landed": 4,
                      "best": f"{pretty('space')} + {pretty('mouse_left')}", "best_q": 0.55,
                      "q_act": 0.12})


def demo_tick(hud, t0):
    """Makes the demo HUD move: clock, held keys, and an occasional toast."""
    e = time.time() - t0
    st = dict(hud.state)
    st["t"] = 754 + e
    cycle = [["w"], ["w", "mouse_left"], ["w", "shift"], ["d", "mouse_left"], ["f"], []]
    st["held"] = cycle[int(e / 1.2) % len(cycle)]
    hud.update_state(st)
    hud.update_live(hud.live)      # the fake reading stays "fresh" (v2 hides stale cues)
    if int(e) % 9 == 6 and (hud.toast is None or time.time() > hud.toast[3] + 2):
        hud.post(f"[{fmt(754 + e)}] auto-marked GOOD (impact flash)")


def make_hud(version="v2"):
    """v2 (default): akayuki_overlay.HudV2, laid out around the game's HUD, retained drawing,
    hides stale cues. v1: the Hud above, unchanged."""
    if version == "v1":
        return Hud()
    import akayuki_overlay as OV
    return OV.HudV2(MIN_LABELS, LABELS)


def make_hud_window(hud, stop, geom, opacity, tick=None):
    if isinstance(hud, Hud):
        return HudOverlay(hud, stop, geom, opacity, tick=tick)
    import akayuki_overlay as OV
    return OV.HudWindow(hud, stop, geom, opacity, tick=tick)


def fill_debug_demo(hud):
    """--debug-view with --demo / --preview: the debug view over fake readings (HUD v2)."""
    if not hasattr(hud, "toggle_debug"):
        print("The debug view needs HUD v2 (leave out --hud v1).")
        return
    import akayuki_debugview as DV
    lv = dict(hud.live)
    lv.update(DV.demo_live())
    hud.update_live(lv)
    hud.toggle_debug(True)


def run_preview(path, version="v2", debug=False):
    img = Image.open(path).convert("RGBA")
    hud = make_hud(version)
    fill_demo(hud)
    if debug:
        fill_debug_demo(hud)
    out = P.debug_file("hud_preview.png")
    if version == "v1":
        dr = PilDraw(img.width, img.height)
        hud.render(dr, img.width, img.height)
        Image.alpha_composite(img, dr.img).convert("RGB").save(out)
    else:
        import akayuki_overlay as OV
        OV.render_png(hud, img).save(out)
    print(f"Saved {out} (fonts and exact spacing differ slightly from the live HUD).")


def run_demo(args):
    if tk is None:
        print("tkinter isn't installed, so no HUD (Linux: sudo apt install python3-tk).")
        return
    hud, stop, t0 = make_hud(args.hud), threading.Event(), time.time()
    fill_demo(hud)
    if args.debug_view:
        fill_debug_demo(hud)
    try:
        ov = make_hud_window(hud, stop, monitor_geometry(args.monitor), args.opacity,
                             tick=lambda: demo_tick(hud, t0))
    except Exception as e:
        print(f"Can't open the HUD here: {e}")
        return

    def grab():
        """Grab through the same capture the coach really uses (DXcam or mss)."""
        out = P.debug_file("capture_check.png")
        arr, how = None, "mss"
        if VIS is not None:
            src = VIS.ScreenSource(args.monitor)
            src.start()
            seq = 0
            for _ in range(40):
                seq, _, arr, _ = src.wait_new(seq)
                if arr is not None and src.backend != "starting":
                    break
            how = src.backend
            src.stop()
        if arr is None:
            with mss.MSS() as sct:
                idx = args.monitor if 0 < args.monitor < len(sct.monitors) else 1
                shot = sct.grab(sct.monitors[idx])
            arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
        Image.fromarray(np.ascontiguousarray(arr[..., 2::-1])).save(out)
        print(f"Saved {out} (captured with {how}). Open it: if the HUD panels are NOT in that "
              "picture, the coach won't record them. If they are, tell me.")

    if args.check_capture:
        ov.root.after(3000, grab)
    ov.root.after(8000 if args.check_capture else 20000, ov.root.destroy)
    print("HUD demo running (fake data). Switch to Roblox to see it over the game...")
    ov.run()


# ------------------------------------------------------------------- main
def onnx_mode_better():
    """True on a PC without a usable NVIDIA GPU (P.torch_device() is 'cpu') that has ONNX Runtime and
    the shipped ONNX models (models/laptop/): DirectML runs them on any DirectX 12 GPU, and laptop mode
    reads 12 times a second instead of 30, which a CPU keeps up with. Not when AKAYUKI_DEVICE is set
    (you chose the device)."""
    import os
    if os.environ.get("AKAYUKI_DEVICE") or P.torch_device() != "cpu":
        return False
    onnx = P.LAPTOP_MODELS / "bladenet.onnx"
    if not (P.LAPTOP_MODELS / "meta.json").exists() or not onnx.exists() or P.is_lfs_pointer(onnx):
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def apply_gpu_mode(mode, laptop=False):
    """light: keep the NVIDIA card to Roblox + BladeNet. The session video is encoded on the CPU
    (libx264, 2 threads; then the AMD/Intel media engines; never NVENC) and the depth helper (a
    second CUDA process running Depth Anything) stays off; RangeNet still gives distances. The
    coach and sword models run on the CPU while you play (Session.live_models_to_cpu), so the
    vision thread is the only CUDA user. full: the old setup. Laptop mode keeps its own settings (no NVIDIA card there).
    -> a one-line description for the feed and the report"""
    if VIS is None:
        return "vision not loaded"
    if laptop:
        return "laptop mode (its own settings)"
    if mode == "light":
        VIS.DEPTH_HELPER = False
        VIS.VIDEO_ENCODERS = ("libx264", "h264_amf", "h264_qsv")
        VIS.X264_THREADS = 2
        return ("light (only the vision uses the GPU: video encoded and advice models run on the CPU, "
                "depth helper off; --gpu full for the old setup)")
    return "full (NVENC video + depth helper on the GPU)"


def tag_saved_session(sess, control_mode=None, game_version=None):
    """CLAUDE.md: tag every recorded session with the game version and control mode. Recorder-v2 folders carry
    their own meta.json; the session_<stamp>.npz the coach always saves is tagged in legacy_meta.json (night
    school reads its game versions from there). Laptop sessions are tagged on the desktop when imported."""
    path = DATA_DIR / f"session_{sess.stamp}.npz" if sess.stamp else None
    if sess.laptop or path is None or not path.exists():
        return
    try:
        import akayuki_recorder as REC
        extra = {"recorder_v2": sess.rec.dir.name} if getattr(sess, "rec", None) is not None else None
        e = REC.tag_legacy_session(path.stem, control_mode=sess.rec_meta.get("control_mode") or control_mode,
                                   game_version=sess.rec_meta.get("game_version") or game_version,
                                   source="coach", extra=extra)
        if not e.get("control_mode"):
            print("[session tagged without a control mode: pick it on the launcher card (--control-mode)]")
    except Exception as e:  # noqa: BLE001  (the session is saved; only the tag is missing)
        print(f"[session not tagged in legacy_meta.json: {e}]")


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI coach: learns from your play")
    ap.add_argument("--minutes", type=float, default=0,
                    help="auto-stop after N minutes (default: until you stop it)")
    ap.add_argument("--monitor", type=int, default=0,
                    help="monitor number (1 = primary; default 0 = the one Roblox is on)")
    ap.add_argument("--epochs", type=int, default=8, help="training epochs after each session (epoch sweep 5 Dec: best held-out at 6)")
    ap.add_argument("--advice-every", type=float, default=10.0, help="seconds between live tips")
    ap.add_argument("--no-train", action="store_true", help="record only, skip training")
    ap.add_argument("--train-only", action="store_true",
                    help="retrain on saved sessions without playing")
    ap.add_argument("--no-auto-marks", action="store_true",
                    help="turn off automatic flash/death labels (use F8/F9 only)")
    ap.add_argument("--test-image", metavar="PNG",
                    help="check how the detector classifies a screenshot, then exit")
    ap.add_argument("--overlay", action="store_true",
                    help="PRACTICE ONLY (dojo / private servers): show the live HUD over the game "
                         "(PARRY HERE ring, threat radar, best move). Off by default: the full-screen "
                         "see-through window is suspected in the 30 Nov GPU freezes, and live help "
                         "against real opponents breaks the rules. Without it the feed prints here")
    ap.add_argument("--debug-view", action="store_true",
                    help="with --overlay: start with the debug view on (F6 shows / hides it): every sword the "
                         "vision reads, enemy name tags, threat arrows and the pose model's fighters "
                         "(skeleton, blade type, player number, position) drawn over the game")
    ap.add_argument("--debug-pose-model", metavar="ENGINE",
                    help="pose engine for the debug view (default: the newest models/fighter_v*/best_fp16.engine)")
    ap.add_argument("--no-overlay", action="store_true",
                    help="terminal output only (the default now; kept so old commands still work)")
    ap.add_argument("--no-collect", action="store_true",
                    help="don't save frames with enemies to data/blade_frames/ for the blade labeller")
    ap.add_argument("--rec-v2", action="store_true",
                    help="recorder v2 (design 8.1): also save per-reading states.npz, attack clips, hard "
                         "frames and meta.json in data/sessions/<date>_<n>/ (the .npz and video are unchanged)")
    ap.add_argument("--control-mode", choices=("free", "lock-on"),
                    help="with --rec-v2: the control mode you play in (free = swing without lock-on)")
    ap.add_argument("--game-version", help="with --rec-v2: game version (default: assets/recorder_profile.json)")
    ap.add_argument("--blade", choices=("katana", "dual", "iai", "tachi", "tachi_one_hand", "tanto"),
                    help="with --rec-v2: the style you play this session, saved as own_blade in meta.json "
                         "(default: own_blade in assets/recorder_profile.json). Per-style stats and models need it")
    ap.add_argument("--clip-crop", choices=("main", "steady", "hold"), default="main",
                    help="with --rec-v2: attack-clip crop. main (default): the main enemy blade, else a name "
                         "tag; steady: follow ONE opponent (docs/recorder_v2.md)")
    ap.add_argument("--clip-rate", choices=("reading", "capture"), default="reading",
                    help="with --rec-v2: attack-clip frames per vision reading (default, ~30/s) or per "
                         "grabbed frame (capture, 60/s; docs/recorder_v2.md)")
    ap.add_argument("--clip-pack", choices=("zip", "files"), default="zip",
                    help="with --rec-v2: how clip JPEGs go into the tar shards. zip (default): one stored zip "
                         "per clip, 19%% smaller shards, same JPEGs; files: one tar member per JPEG (the "
                         "layout before 5 Dec). Readers take both (docs/storage.md)")
    ap.add_argument("--no-video", action="store_true",
                    help="don't save the session's footage to data/video/ (it lets "
                         "akayuki_reread.py redo old sessions when the vision improves)")
    ap.add_argument("--gpu", choices=("light", "full"), default="light",
                    help="light (default): the NVIDIA card only renders Roblox and runs BladeNet; the "
                         "session video is encoded on the CPU and the depth helper is off. full: the "
                         "old setup (NVENC video + depth helper on the GPU)")
    ap.add_argument("--sword", choices=("yolo", "bladenet"), default=None,
                    help="sword finder: yolo (default, models/sword_yolo_v1 as a TensorRT engine) or bladenet "
                         "(the finder before 9 Dec). Default: akayuki_vision.SWORD_FINDER / AKAYUKI_SWORD_FINDER")
    ap.add_argument("--laptop", action="store_true",
                    help="laptop mode: frozen FP16 ONNX models on DirectML (models/laptop/), lighter "
                         "reading, NO training; sessions saved to outbox/ for the desktop "
                         "(python tools/akayuki_laptop.py pack)")
    ap.add_argument("--opacity", type=float, default=0.85, help="overlay opacity 0.3-1.0")
    ap.add_argument("--corner", default="top-right",
                    choices=["top-right", "top-left", "bottom-right", "bottom-left"])
    ap.add_argument("--click-through", action="store_true",
                    help="classic overlay only: ignore the mouse (the HUD always does)")
    ap.add_argument("--hud", choices=("v2", "v1"), default="v2",
                    help="with --overlay / --demo / --preview: v2 (default) the redesigned HUD in "
                         "akayuki_overlay.py; v1 the previous one")
    ap.add_argument("--classic", action="store_true",
                    help="use the old text-window overlay instead of the game-style HUD")
    ap.add_argument("--demo", action="store_true",
                    help="show the HUD with fake data for 20 s, then exit")
    ap.add_argument("--check-capture", action="store_true",
                    help="like --demo, and saves capture_check.png to show whether the "
                         "HUD leaks into what the coach records")
    ap.add_argument("--check-mouse", action="store_true",
                    help="show what the cursor-dot tracker sees for 10 s, then exit")
    ap.add_argument("--preview", metavar="PNG",
                    help="draw the HUD over a screenshot and save hud_preview.png")
    args = ap.parse_args()

    if args.preview:
        run_preview(args.preview, args.hud, args.debug_view)
        return

    if args.test_image:
        test_image(args.test_image)
        return

    P.dpi_aware()  # screen/overlay coordinates = real pixels at any display scale
    if args.monitor <= 0:
        args.monitor = VIS.roblox_monitor() if VIS else 1


    if args.check_mouse:
        check_mouse(args.monitor)
        return

    if args.demo or args.check_capture:
        run_demo(args)
        return

    if args.laptop and args.train_only:
        print("Laptop mode never trains: send your sessions to the desktop instead "
              "(python tools/akayuki_laptop.py pack).")
        return
    if not args.laptop and not args.train_only and onnx_mode_better():
        args.laptop = True
        print("No NVIDIA GPU that this PyTorch can use (AMD, Intel, or a GTX 10-series or older): "
              "playing in ONNX mode (the shipped models on DirectML / the CPU, no training on this PC). "
              "AKAYUKI_DEVICE=cpu forces the PyTorch CPU path instead.")
    gpu_note = apply_gpu_mode(args.gpu, args.laptop)
    if args.sword and VIS is not None:
        VIS.SWORD_FINDER = args.sword
    try:
        sess = Session(args.monitor, args.epochs, args.advice_every, not args.no_auto_marks,
                       laptop=args.laptop)
    except FileNotFoundError as e:
        print(e)
        return
    sess.collect = not args.no_collect
    sess.record_video = not args.no_video
    if args.rec_v2:
        import akayuki_recorder as REC
        mode = args.control_mode or REC.load_profile().get("control_mode")
        if not mode:
            print("--rec-v2 needs the control mode: add --control-mode free (swing without lock-on) "
                  "or --control-mode lock-on, or set control_mode in assets/recorder_profile.json.")
            return
        sess.rec_v2 = True
        sess.rec_meta = {"control_mode": mode, "game_version": args.game_version, "own_blade": args.blade,
                         "clip_crop": args.clip_crop, "clip_rate": args.clip_rate,
                         "clip_pack": args.clip_pack}
    sess.gpu_note = gpu_note
    sess.debug_start, sess.debug_pose_model = args.debug_view, args.debug_pose_model
    if args.gpu == "light" and not args.laptop and not args.train_only:
        sess.live_models_to_cpu()
    print(f"GPU: {gpu_note}")
    if args.laptop:
        args.no_train = True                  # frozen models; the desktop trains on what's sent back
        print(f"LAPTOP MODE: models exported {sess.laptop_meta['exported']}, vision "
              f"{sess.vision_hz} readings/s, no training. Sessions go to {OUTBOX}.")
    if args.train_only:
        sess.retrain(print)
        return

    stop = threading.Event()
    ov = None
    want_overlay = args.overlay and not args.no_overlay
    sess.live_help = bool(want_overlay)       # live help only with the practice switch (CLAUDE.md)
    if want_overlay and tk is not None:
        if sys.platform == "win32" and not args.classic:
            try:
                hud = make_hud(args.hud)
                ov = make_hud_window(hud, stop, monitor_geometry(args.monitor), args.opacity,
                                tick=lambda: hud.update_live(sess.live()))
                sess.on_state, sess.on_toggle = hud.update_state, hud.toggle
                sess.on_debug = getattr(hud, "toggle_debug", None)     # HUD v2 only
            except Exception as e:
                print(f"HUD unavailable ({e}); using the classic window overlay.")
                ov = None
        if ov is None:
            ov = Overlay(args.opacity, args.corner, args.click_through, on_stop=stop.set,
                         on_ask=lambda: ov.post("COACH: " + sess.best_now()))
        post = ov.post
    else:
        if want_overlay:
            print("tkinter isn't installed, so no overlay (Linux: sudo apt install python3-tk).")

        def post(text):
            print("\n" + text + "\n", flush=True)
        print("Press F10 in game (or Ctrl+C in this terminal) to stop and write the report."
              + ("" if want_overlay else " Live HUD off: add --overlay for practice."))

    def worker():
        try:
            sess.run(stop, post, args.minutes)
            tag_saved_session(sess, args.control_mode, args.game_version)
            if not args.no_train:
                sess.retrain(post)
            msg = f"Report saved to {sess.write_report()}"
        except Exception as e:
            traceback.print_exc()
            msg = f"Error: {e}"
        if ov:
            ov.done(msg)
        else:
            print(msg)

    t = threading.Thread(target=worker)
    t.start()
    try:
        if ov:
            ov.run()
        else:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        pass
    stop.set()
    t.join()


if __name__ == "__main__":
    main()
