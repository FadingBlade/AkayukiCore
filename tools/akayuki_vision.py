#!/usr/bin/env python3
"""
AKAYUKI Vision - reads the fight off the screen so the coach (and agent) can learn swordplay.

Everything here is read-only: it only looks at screenshots. Pixel work runs on the GPU with
PyTorch (CUDA) when available, otherwise on the CPU.

One ScreenSource thread grabs the Roblox window (just the game area, not the title bar or
the Windows taskbar) and every reader shares that frame. It uses DXcam (WinRT capture,
~120 grabs/s, correct colours with HDR on) when installed, else mss. About 20 times a second
it finds:
    YOUR BLADE      the glowing katana: tip, hilt, angle, turn speed, tip speed. It has a hot
                    orange-white core, which is how it is told apart from your red scabbard,
                    red armour and blood.
    ENEMY BLADE     the thin dark steel line nearest an enemy name tag (an estimate).
    THREAT ARROWS   the red V-chevrons around the middle of the screen = enemies locked on
                    from off-screen; the redder, the closer. Must be a lone chevron of the
                    right size, seen in 2 readings in a row.
    DEATH           the death screen's 1V1 / SPECTATE buttons (works in any light/weather).
                    The red flash just before it counts as the start of the death.
    HIT TAKEN       a red flash that is NOT followed by a death.
    LANDED HITS     new gold "+XP" lines in the kill feed: +8 wounded, +25 severed, +100 kill.
    CLASH / PARRY   both blades touching while one moves fast; a parry if you aren't hit after.

    python tools/akayuki_vision.py --calib                   check every image in assets/calib/ (pass/fail)
    python tools/akayuki_vision.py --image shot.png          what it sees in one screenshot
    python tools/akayuki_vision.py --video clip.mp4 --sheet  analyse a recording (needs opencv)
    python tools/akayuki_vision.py --live                    10 s of live readings from the game
"""
import argparse
import json
import math
import os
import pathlib
import sys
import threading
import time
from collections import deque

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import mss
    from PIL import Image, ImageDraw
except ImportError as e:
    print(f"Missing package ({e}). Run: pip install -r setup/requirements.txt")
    sys.exit(1)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402  (every file location; see akayuki_paths.py)
DEV = P.torch_device()          # "cpu" on PCs without a GPU this PyTorch can run on
P.dpi_aware()                   # window rectangles and grabs in real pixels at any display scale
MSS = mss.MSS
try:                              # optional: much faster blob labelling (pip install opencv-python-headless)
    import cv2 as _cv2
except Exception:
    _cv2 = None

# ==== CALIBRATION ===========================================================
# Measured on real recordings at night, in daylight, at sunset and in a snowstorm. Positions
# are fractions of the GAME AREA (the Roblox window without its title bar).
WORK_W = 640                  # frames are shrunk to this width before analysis
# your blade: red edge + a hot glowing core (night ~ (200,100,..), day (255,100-220,..))
BLADE_RED = (105, 60, 62)     # R >=, R-G >=, R-B >=
BLADE_HOT = (195, 75)         # a "hot" pixel: R >=, G >=   (scabbard/armour never get this)
BLADE_MIN_HOT = 3
BLADE_MIN_LEN = 0.035         # screen widths
BLADE_MIN_ELONG = 4.0
BLADE_MAX_WIDTH = 0.045       # (the daylight glow is thick)
# a blade too dim to have a hot core (night, fog) is still accepted if it is a long, very
# thin, very straight red line; the scabbard is thicker and broken up by black bands
THIN_BLADE = (0.06, 0.014, 10.0)   # length >=, width <=, elongation >=
SHORT_BLADE = (0.015, 2.5, 6)      # foreshortened stub: length >=, elongation >=, hot pixels >=
# threat arrows: a flat PURE red (G ~ B), e.g. (119,40,42); names are (143,54,72)
ARROW_MIN_R, ARROW_MIN_SAT, ARROW_MAX_BG = 90, 45, 15
ARROW_RING = (0.20, 0.95)     # distance from the centre, in screen heights (they reach
                              # the lower corners, next to the level / hotbar HUD)
ARROW_SIZE = (0.010, 0.045)   # chevron length, screen widths (measured 0.020-0.026)
ARROW_FILL = (0.18, 0.50)     # share of its bounding box a "V" fills (measured 0.29-0.31)
ARROW_MAX_ELONG = 2.2         # a V is about as wide as tall (measured 1.0)
ARROW_ISOLATION = 0.6         # other red right around it (within half its size), relative
                              # to its own pixels: arrows sit close to the scabbard
# game HUD (x1, y1, x2, y2): never treated as the world
HUD_ALL = [(0.0, 0.0, 1.0, 0.11),       # roblox buttons, lock-on name
           (0.25, 0.11, 0.75, 0.25),    # 1v1 banner / duel score
           (0.86, 0.05, 1.0, 0.30),     # streak counter
           (0.30, 0.86, 0.70, 1.0),     # hotbar, stamina, death buttons
           (0.76, 0.86, 1.0, 1.0),      # level / currency / ping
           (0.0, 0.70, 0.24, 1.0)]      # chat (when open)
HUD_FEED = [(0.60, 0.24, 1.0, 0.68)]    # kill feed (red names): ignored for arrows only
# arrows can sit just above the hotbar and the level box, so for arrows those two boxes
# are cut down to the HUD itself
HUD_ARROWS = [b for b in HUD_ALL if b not in ((0.30, 0.86, 0.70, 1.0), (0.76, 0.86, 1.0, 1.0))] + \
    [(0.32, 0.915, 0.68, 1.0), (0.78, 0.905, 1.0, 1.0)] + HUD_FEED
# enemy steel: thin dark line on a lighter background, near an enemy name tag
STEEL_TOPHAT = 28
STEEL_MIN_LEN, STEEL_MAX_LEN = 0.045, 0.30
STEEL_VOTES = 14
NAME_COL = (110, 60, 8, 45)   # name tag text: R >=, R-G >=, B-G between 8 and 45
# hit / death
HIT_EDGE = 8.0                # red flash: edge band R-B above this
DEATH_NCC = 0.50              # match with templates/death_buttons.png (death 0.8-1.0, play < 0.5)
DEATH_BOX = (0.30, 0.86, 0.60, 0.97)
# kill feed "+XP" (gold ~ (191,172,123)), right-aligned
FEED_BOX = (0.72, 0.12, 0.995, 0.80)
FEED_W = (0.018, 0.075)       # +8XP ~0.031, +25XP ~0.038, +100XP ~0.045 of the screen width (2552 wide)
FEED_RIGHT = 0.93             # the right end of "+XP" sits beyond this
# Full-size check of each "+XP" line (text at least FEED_MIN_PX tall): width / height of the
# gold text is 3.64 for "+8XP", 4.36-4.41 "+25XP", 5.18 "+100XP" (measured live 2552x1377);
# outside FEED_RATIO it's not a whole XP line. Bounds, then the wound|sever and sever|kill cuts.
FEED_RATIO = (3.2, 4.0, 4.77, 5.8)
FEED_UPRIGHT = 0.30           # share of text columns spanning cap top to baseline: XP 0.41-0.52,
                              # a gold name with lower-case letters ("Fujin") 0.08
FEED_MIN_PX = 12
CLASH_DIST = 0.025
# your state: white text centred above the poise bar ("Staggered" / "Weakened" / "Safe zone: ...")
# read by template on a "bright thin strokes" image (white text minus its surroundings), so it
# works on snow too. Session 25/11: own template 0.77-1.0, others / normal play <= 0.60.
STATUS_BOX = (0.30, 0.84, 0.70, 0.92)
STATUS_THR = 0.62             # best template at least this, AND ahead of the next best by
STATUS_MARGIN = 0.15          # this much (normal play scores alike on all three; real text
                              # beats the other templates by >= 0.22). Snow at 2552 wide: 0.70.
STATUS_NAMES = {"staggered": "staggered", "weakened": "weakened", "safezone": "safe_zone"}
MAX_CROPS = 3                 # close-ups of far enemies read per frame (BladeNet, one batch)
DETECTOR_FACTORY = None       # laptop mode: a function returning the ONNX BladeNet stand-in
# Which trained sword finder reads the blades (9 Dec 2026, bench/sword_model_compare.py, docs/DEVELOPMENT_NOTES):
#   "yolo"     models/sword_yolo_v1 (tools/akayuki_swordyolo.py): YOLO26n-pose, my_sword / enemy_sword with
#              hilt + tip. Held-out, read like the coach: enemy F1 0.62 (TensorRT engine) vs BladeNet 0.50,
#              your blade 93% vs 90%, 1.5 ms vs BladeNet's 2+ ms. Falls back to BladeNet if it can't load.
#   "bladenet" models/blade_net.pt (the finder before 9 Dec; also gives enemy distance through RangeNet).
# AKAYUKI_SWORD_FINDER or the coach's --sword flag overrides it.
SWORD_FINDER = os.environ.get("AKAYUKI_SWORD_FINDER", "").strip().lower() or "yolo"
TRACK_GATE = 0.09             # a found enemy blade continues a track if its ends moved less than this
TRACK_COAST = 0.15            # s: a track survives this long unseen (blur, one missed frame)
MOTION_MAX_GAP = 0.25         # s: an older previous frame isn't compared (motion map left empty)
# A confirmed blade next to a visible enemy name tag may stay tracked (held still) this long
# when BladeNet misses it: the enemy is still there. 0 = off. Labelled clip (25/11, 60 frames,
# 71 blades): tracker F1 0.52 -> 0.55 (found 46% -> 49%, real 60% -> 62%), same id kept 13/14;
# 0.5 / 1 s no better. Re-check with  python tools/akayuki_bladenet.py trackcheck
TRACK_TAG_COAST = 0.3
TAG_NEAR = 0.12               # "next to a tag": within this of the body under it (screen widths)
DUAL_HILT = 0.06              # no tag: two blades whose hilts are this close = one player's pair
# Where the enemy blade will be: current place + PRED_VEL x its tracked velocity. Swords follow
# the cursor and stop / reverse fast: on the labelled clip (26/11, 15 tips, 1/6 s ahead) full
# velocity missed by 0.114 screen heights (median), no prediction 0.050, a quarter 0.050,
# half 0.069. An arc around the hilt was no better than a straight line (labels: 18/36).
PRED_VEL = 0.25
DEPTH_HELPER = True           # ask the full depth model in confusing moments (akayuki_depthhelp.py)
DEPTH_HOLD = 1.0              # s: its answer replaces RangeNet's for this long
CLASH_FAR = 0.10              # an enemy blade nearer than this (0 far .. 1 near) can't touch yours:
                              # screen overlap with a FAR blade isn't a clash (akayuki_depth.NEAR_CUTS far)
# A new blade next to an enemy's name tag counts on its FIRST reading if BladeNet is at least
# this sure (else it waits for a 2nd reading); None = off. For quick draws (iai). Clip (26/11):
# swords reported on the first labelled frame they appear 6/23 -> 7/23, F1 0.55 either way.
TAG_CONFIRM = 0.6
# The game's own HUD (tools/hud.py, Prompt 4): blood bar, poise (own + opponent), stagger, dashes,
# ping. Added to each reading as out["hud"]; the readers above are kept as they are (the death
# template and status text are passed to it and merged). False = off (out["hud"] is None).
HUD_READERS = True
# ============================================================================

VIS_COLS = ["own_seen", "own_tip_x", "own_tip_y", "own_hilt_x", "own_hilt_y", "own_sin",
            "own_cos", "own_turn_mean", "own_turn_peak", "own_tip_speed",
            "en_seen", "en_x", "en_y", "en_sin", "en_cos", "en_turn_peak", "en_speed_peak",
            "blade_gap",
            "thr_0", "thr_1", "thr_2", "thr_3", "thr_4", "thr_5", "thr_6", "thr_7",
            "thr_count", "thr_max", "hit", "clash", "death", "landed",
            # tracked enemy blade (added 25/11; older sessions have these as 0)
            "en_tip_x", "en_tip_y", "en_hilt_x", "en_hilt_y", "en_tip_vx", "en_tip_vy",
            "en_count", "en_track_age",
            # enemies themselves, armed or not (added 26/11; older sessions: 0 with tags_known 0)
            "tag_count",    # enemy name tags visible (most in the tick, / 6)
            "tag_x", "tag_y",   # the tag nearest the middle of the screen (latest)
            "tag_bare",     # an enemy tag in the middle third with NO tracked sword near it
                            # (sheathed: an iai quick draw can come from there)
            "en_near",      # how near the main enemy sword is (0 far .. 1 near; BladeNet's distance output)
            "tags_known",   # 1 = recorded with these columns (0 = older session: unknown, not "none")
            # the main enemy's SECOND sword (dual wielders): another tracked blade under the same
            # name tag, or right by the main blade's hilt
            "en2_seen", "en2_x", "en2_y", "en2_sin", "en2_cos",
            # your state, from the text above the poise bar (share of the tick's readings)
            "staggered",    # "Staggered": your sword doesn't follow the mouse at all
            "weakened",     # "Weakened": it follows slowly
            "safe_zone"]    # "Safe zone: ...": no fighting possible here
VIS_DIM = len(VIS_COLS)
VI = {c: i for i, c in enumerate(VIS_COLS)}
VIS_DIM_32 = 32                   # sessions recorded before enemy tracking
VIS_DIM_40 = 40                   # sessions recorded before the enemy-presence columns


def upgrade_rows(vis):
    """Vision rows from an older version -> current width (new columns 0), or None if the
    old rows can't be used (the 30-column version had wrong labels)."""
    v = np.asarray(vis, np.float32)
    if v.ndim != 2:
        return None
    if v.shape[1] == VIS_DIM:
        return v
    if v.shape[1] in (VIS_DIM_32, VIS_DIM_40):
        return np.concatenate([v, np.zeros((len(v), VIS_DIM - v.shape[1]), np.float32)], 1)
    return None
SECTOR_NAMES = ["front", "front-right", "right", "back-right", "back", "back-left", "left",
                "front-left"]
SWING_TURN = 6.0              # rad/s: a blade turn faster than this counts as a swing


# --------------------------------------------------------------------------- screen
def roblox_rect():
    """Screen rectangle of the Roblox game area (client area, no title bar), or None."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(h, _):
            if u.IsWindowVisible(h) and not u.IsIconic(h):
                b = ctypes.create_unicode_buffer(64)
                u.GetWindowTextW(h, b, 64)
                if b.value == "Roblox":
                    found.append(h)
            return True
        u.EnumWindows(cb, 0)
        if not found:
            return None
        h = found[0]
        r = wintypes.RECT()
        u.GetClientRect(h, ctypes.byref(r))
        p = wintypes.POINT(0, 0)
        u.ClientToScreen(h, ctypes.byref(p))
        if r.right < 200 or r.bottom < 150:
            return None
        return {"left": p.x, "top": p.y, "width": r.right, "height": r.bottom}
    except Exception:
        return None


# With Windows HDR on, read the desktop in half floats and convert it back to normal colours
# (tools/akayuki_hdrcap.py, 9 Dec 2026: 98.8% of still pixels identical to normal capture, mean
# error 0.04 levels, ~10 ms a 1440p frame on the GPU). AKAYUKI_HDR_CAPTURE=0 turns it off (the
# old order: DXGI, then WinRT).
HDR_CAPTURE = __import__("os").environ.get("AKAYUKI_HDR_CAPTURE", "1").strip() not in ("0", "off", "no")


def _dxcam_colours_ok(cam, sct, mon, tries=6):
    """Does this DXcam camera return the same colours as normal (GDI / mss) capture? Every
    colour threshold in this file was measured with normal capture. With HDR switched on in
    Windows, DXcam's DXGI mode came back 1.36x too bright with 88% of pixels clipped to 255,
    while its WinRT mode matched (0.999x). Only pixels that did not change between two
    grabs are compared, so a moving game doesn't spoil the test. -> (ok, brightness ratio)"""
    D, M = [], []
    for _ in range(tries):
        a = cam.grab(new_frame_only=False)
        s = sct.grab(mon)
        time.sleep(0.03)
        a2 = cam.grab(new_frame_only=False)
        if a is None or a2 is None:
            continue
        b = np.frombuffer(s.bgra, np.uint8).reshape(s.height, s.width, 4)
        if a.shape[:2] != b.shape[:2]:
            return False, float("nan")
        a, a2, b = (x[::4, ::4, :3].astype(np.int16) for x in (a, a2, b))
        still = np.abs(a - a2).max(2) <= 2
        D.append(a[still])
        M.append(b[still])
        time.sleep(0.05)
    if not D or sum(len(d) for d in D) < 1000:
        return False, float("nan")
    d, m = np.concatenate(D), np.concatenate(M)
    ratio = float((d.mean() + 1) / (m.mean() + 1))
    clipped = float((d == 255).mean() - (m == 255).mean())
    return abs(ratio - 1) <= 0.06 and clipped < 0.02, ratio


def _monitor_of(rect, mons):
    """the monitor (mss dict) that holds the centre of `rect`, or None"""
    cx, cy = rect["left"] + rect["width"] // 2, rect["top"] + rect["height"] // 2
    for m in mons:
        if m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]:
            return m
    return None


def roblox_monitor(default=1):
    """mss number (1 = primary) of the monitor the Roblox window is on, else `default`. For
    --monitor 0 (auto): with two screens the game is often not on the primary one."""
    r = roblox_rect()
    if r:
        with MSS() as sct:
            for i, m in enumerate(sct.monitors[1:], 1):
                if _monitor_of(r, [m]):
                    return i
    return default


def _dxcam_output(dxcam, mon, number):
    """(DXGI adapter, output) showing the monitor `mon`, matched by its desktop position. Windows and
    DXGI can number monitors differently, and on laptops and multi-GPU PCs a monitor can hang off the
    second adapter. Falls back to the first adapter's output number-1 (the old behaviour)."""
    try:
        fac = getattr(dxcam, "__factory")
        for d, outs in enumerate(fac.outputs):
            for o, out in enumerate(outs):
                r = out.desc.DesktopCoordinates
                if (r.left, r.top) == (mon["left"], mon["top"]):
                    return d, o
    except Exception:
        pass
    return 0, max(0, number - 1)


class ScreenSource(threading.Thread):
    """Grabs the game area and shares the latest frame with every reader.

    backend:
        "auto"   (default) with Windows HDR on, the HDR capture first (akayuki_hdrcap: DXGI
                 in half floats, converted back to normal colours, no yellow border); then
                 DXcam's DXGI capture, then its WinRT capture, then mss: the first one whose
                 colours match normal capture (checked at start-up). With Windows HDR off
                 that is DXGI; with HDR on, the HDR capture (or WinRT if it can't start).
        "dxcam"  DXcam only (HDR capture, DXGI, then WinRT), still colour-checked.
        "mss"    plain GDI capture (slower, ~55 grabs/s at 1440p, but always works).
    DXcam captures the whole monitor (~120/s); the Roblox game area is cut out of it.
    Falls back to the whole monitor when no Roblox window is found."""

    def __init__(self, monitor=1, hz=60, backend="auto"):
        super().__init__(daemon=True)
        self.monitor, self.hz, self.want = monitor, hz, backend
        self.cond = threading.Condition()
        self.halt = threading.Event()
        self.frame = None            # uint8 [H, W, 4] BGRA
        self.seq, self.t = 0, 0.0
        self.rect = None             # grabbed area, screen pixels
        self.mon = None              # the monitor, screen pixels
        self.error = None
        self.fps = 0.0
        self.backend = "starting"
        self.note = ""               # why a faster backend was not used

    def _open_dxcam(self, sct):
        """-> a started DXcam camera whose colours match normal capture, or None."""
        try:
            import logging
            import os
            os.environ.setdefault("DXCAM_WINRT_CURSOR_CAPTURE", "0")   # no OS arrow in frames
            os.environ.setdefault("DXCAM_WINRT_BORDER_REQUIRED", "0")  # (Windows 11 only)
            logging.getLogger("dxcam").setLevel(logging.ERROR)
            import dxcam
        except Exception as e:
            self.note = f"DXcam not installed ({e})"
            return None
        notes = []
        if HDR_CAPTURE:
            cam = None
            try:
                import akayuki_hdrcap as HC
                cam = HC.HdrCamera(self.mon["left"], self.mon["top"])      # raises if HDR is off
                ok, ratio = _dxcam_colours_ok(cam, sct, self.mon)
                if ok:
                    cam.start(target_fps=self.hz, video_mode=True)
                    self.backend = "dxcam-hdr"
                    self.note = f"HDR on: SDR white {cam.white:.0f} nits, converted on the {cam.conv.device}"
                    return cam
                notes.append(f"hdr: colours {ratio:.2f}x normal capture")
            except Exception as e:
                if "HDR is off" not in str(e):
                    notes.append(f"hdr: {e}")
            if cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass
        # DXGI first: no yellow capture border and up to 120 grabs/s. Its colours are only
        # right with Windows HDR off; with HDR on the colour check fails and WinRT is used.
        for kind in ("dxgi", "winrt"):
            cam = None
            try:
                dev_i, out_i = _dxcam_output(dxcam, self.mon, self.monitor)
                cam = dxcam.create(device_idx=dev_i, output_idx=out_i, output_color="BGRA",
                                   backend=kind)
                time.sleep(0.2)
                ok, ratio = _dxcam_colours_ok(cam, sct, self.mon)
                if ok:
                    cam.start(target_fps=self.hz, video_mode=True)
                    self.backend = f"dxcam-{kind}"
                    return cam
                notes.append(f"{kind}: colours {ratio:.2f}x normal capture (HDR?)")
            except Exception as e:
                notes.append(f"{kind}: {e}")
            if cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass
        self.note = "DXcam not used: " + "; ".join(notes)
        return None

    def _publish(self, arr, rect, n_t0):
        with self.cond:
            self.frame, self.rect = arr, dict(rect)
            self.seq += 1
            self.t = time.perf_counter()
            self.cond.notify_all()
        n, t0 = n_t0
        n += 1
        if self.t - t0 > 2:
            self.fps, n, t0 = n / (self.t - t0), 0, self.t
        return n, t0

    def run(self):
        cam = None
        try:
            with MSS() as sct:
                mons = sct.monitors
                self.mon = mons[self.monitor] if 0 < self.monitor < len(mons) else mons[1]
                if self.want in ("auto", "dxcam"):
                    cam = self._open_dxcam(sct)
                if cam is None:
                    self.backend = "mss"
                n_t0 = (0, time.perf_counter())
                period, nxt, last_find = 1.0 / self.hz, time.perf_counter(), -9.0
                rect = self.mon
                cam_ok = time.perf_counter()

                def on_cam(r):
                    """is (at least 90 % of) the game window on DXcam's monitor? Elsewhere (another monitor)
                    the crop came out empty (audit V5): grab that window with mss instead."""
                    m = self.mon
                    w = min(r["left"] + r["width"], m["left"] + m["width"]) - max(r["left"], m["left"])
                    h = min(r["top"] + r["height"], m["top"] + m["height"]) - max(r["top"], m["top"])
                    return w > 0 and h > 0 and w * h >= 0.9 * r["width"] * r["height"]
                while not self.halt.is_set():
                    now = time.perf_counter()
                    if now - last_find > 1.0:
                        rect = roblox_rect() or self.mon
                        last_find = now
                    if cam is not None:
                        full = cam.get_latest_frame()          # waits for the next frame
                        if full is None:
                            # no frame: wait a little instead of spinning a core, and after 2 s without
                            # frames give up on DXcam for mss (audit 11 Dec, V3)
                            if time.perf_counter() - cam_ok > 2.0:
                                self.note = "DXcam gave no frames for 2 s: switched to mss"
                                for fn in ("stop", "release"):
                                    try:
                                        getattr(cam, fn)()
                                    except Exception:
                                        pass
                                cam, self.backend, nxt = None, "mss", time.perf_counter()
                            else:
                                self.halt.wait(0.005)
                            continue
                        cam_ok = time.perf_counter()
                    if cam is not None and on_cam(rect):
                        x0 = max(0, rect["left"] - self.mon["left"])
                        y0 = max(0, rect["top"] - self.mon["top"])
                        x1 = min(full.shape[1], x0 + rect["width"])
                        y1 = min(full.shape[0], y0 + rect["height"])
                        # Windows 10 draws a yellow border (~2 px) round a WinRT-captured
                        # screen and it lands in the frame: trim it where we touch the edge
                        b = 4
                        x0, y0 = max(x0, b), max(y0, b)
                        x1, y1 = min(x1, full.shape[1] - b), min(y1, full.shape[0] - b)
                        arr = np.ascontiguousarray(full[y0:y1, x0:x1])
                        shown = {"left": self.mon["left"] + x0, "top": self.mon["top"] + y0,
                                 "width": x1 - x0, "height": y1 - y0}
                        n_t0 = self._publish(arr, shown, n_t0)
                        continue
                    shot = sct.grab(rect)
                    arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                    n_t0 = self._publish(arr, rect, n_t0)
                    nxt += period
                    d = nxt - time.perf_counter()
                    if d > 0:
                        self.halt.wait(d)
                    else:
                        nxt = time.perf_counter()
        except Exception as e:
            self.error = e
            with self.cond:
                self.cond.notify_all()
        finally:
            if cam is not None:
                for fn in ("stop", "release"):
                    try:
                        getattr(cam, fn)()
                    except Exception:
                        pass

    def wait_new(self, seq, timeout=0.5):
        """-> (seq, time, BGRA frame, rect) newer than `seq`, or the latest after timeout. No frame (None) once
        the grabber has failed: callers grab the screen themselves instead of reading a frozen picture."""
        with self.cond:
            if self.seq <= seq and not self.halt.is_set() and self.error is None:
                self.cond.wait(timeout)
            return self.seq, self.t, (None if self.error is not None else self.frame), self.rect

    def latest(self):
        with self.cond:
            return self.seq, self.t, (None if self.error is not None else self.frame), self.rect

    def stop(self):
        self.halt.set()


# --------------------------------------------------------------------------- GPU blobs
def blobs(mask, img=None, min_px=4, max_iter=600):
    """Connected blobs of a bool [h, w] GPU mask, all on the GPU. Returns a dict of numpy
    arrays (one entry per blob) plus 'inv'/'ys'/'xs'/'keep' to recover each blob's pixels."""
    h, w = mask.shape
    dev = mask.device
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(xs) == 0:
        return None
    if _cv2 is not None:
        # OpenCV labels a small mask on the CPU in ~0.1 ms; the GPU loop below needs many
        # rounds that each wait for the GPU (4-5 ms per call). Same 8-neighbour blobs.
        m8 = mask.to(torch.uint8).cpu().numpy()
        _, lab_np = _cv2.connectedComponents(m8, connectivity=8, ltype=_cv2.CV_32S)
        lab = torch.from_numpy(lab_np).to(dev)
    else:
        # Connected-component labelling: every pixel starts with its own id; each round takes
        # the biggest id among its neighbours and then "jumps" to the label that pixel holds
        # (pointer jumping), so labels cross a blob in ~log2(length) rounds instead of one
        # pixel per round. Ids are exact in float32 up to 16M pixels.
        m = mask.float()
        lab = torch.arange(1, h * w + 1, device=dev, dtype=torch.float32).view(h, w) * m
        for i in range(max_iter):
            new = F.max_pool2d(lab[None, None], 3, 1, 1)[0, 0] * m
            nf = new.flatten()
            for _ in range(2):                   # jump: take the label of the pixel we point at
                nf = torch.maximum(nf, nf[(nf - 1).clamp(min=0).long()] * (nf > 0))
            new = nf.view(h, w)
            if i % 4 == 3 and torch.equal(new, lab):
                break
            lab = new
    uq, inv = torch.unique(lab[ys, xs], return_inverse=True)
    K = len(uq)                       # (its size is known once unique ran: no extra GPU read)
    xf, yf = xs.float(), ys.float()

    def ssum(v):
        return torch.zeros(K, device=dev).index_add_(0, inv, v)

    def red(v, how):
        init = torch.full((K,), float("inf") if how == "amin" else -float("inf"), device=dev)
        return init.scatter_reduce(0, inv, v, how)
    n = ssum(torch.ones_like(xf))
    cx, cy = ssum(xf) / n, ssum(yf) / n
    vxx = ssum(xf * xf) / n - cx * cx
    vyy = ssum(yf * yf) / n - cy * cy
    vxy = ssum(xf * yf) / n - cx * cy
    th = 0.5 * torch.atan2(2 * vxy, vxx - vyy)
    dx, dy = torch.cos(th), torch.sin(th)
    proj = (xf - cx[inv]) * dx[inv] + (yf - cy[inv]) * dy[inv]
    perp = -(xf - cx[inv]) * dy[inv] + (yf - cy[inv]) * dx[inv]
    pmin, pmax = red(proj, "amin"), red(proj, "amax")
    qmin, qmax = red(perp, "amin"), red(perp, "amax")
    out = {"n": n, "cx": cx, "cy": cy, "dx": dx, "dy": dy, "pmin": pmin, "pmax": pmax,
           "length": pmax - pmin + 1, "width": qmax - qmin + 1,
           "x0": red(xf, "amin"), "x1": red(xf, "amax"), "y0": red(yf, "amin"),
           "y1": red(yf, "amax")}
    if img is not None:
        for j, c in enumerate("rgb"):
            out[c] = ssum(img[j][ys, xs]) / n
        out["hot"] = ssum(((img[0][ys, xs] >= BLADE_HOT[0]) &
                           (img[1][ys, xs] >= BLADE_HOT[1])).float())
    keys = list(out)
    packed = torch.stack([out[k] for k in keys]).cpu().numpy()     # ONE GPU->CPU copy
    res = {k: packed[j] for j, k in enumerate(keys)}
    res["elong"] = res["length"] / np.maximum(res["width"], 1.0)
    res["keep"] = res["n"] >= min_px
    res["inv"], res["ys"], res["xs"] = inv, ys, xs
    return res


def _feed_shape(slab):
    """slab: full-resolution RGB rows around one kill-feed line (whole feed width).
    -> (width / height of the rightmost gold text, share of its columns that reach from the
    text's top to its bottom), or None if the text is too small to judge at this size."""
    a = slab.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    gold = (r > 150) & (g > 110) & (r - b > 45) & (r - g > 8) & (r - g < 75) & (g - b > 25)
    colon = gold.any(0)
    cols = np.nonzero(colon)[0]
    if len(cols) == 0:
        return None
    rows = np.nonzero(gold.any(1))[0]
    h = rows.max() - rows.min() + 1
    if h < FEED_MIN_PX:
        return None
    # the rightmost run of text: stop at a gap wider than the text is tall
    j, gap, left = int(cols.max()), 0, int(cols.max())
    while j >= 0:
        if colon[j]:
            left, gap = j, 0
        else:
            gap += 1
            if gap > h:
                break
        j -= 1
    sub = gold[:, left:cols.max() + 1]
    rows = np.nonzero(sub.any(1))[0]
    top, bot = rows.min(), rows.max()
    hh = bot - top + 1
    c = sub.any(0)
    tops = np.argmax(sub, 0)
    bots = sub.shape[0] - 1 - np.argmax(sub[::-1], 0)
    tol = max(1, round(0.15 * hh))
    upright = c & (tops <= top + tol) & (bots >= bot - tol)
    return (cols.max() - left + 1) / hh, upright.sum() / max(c.sum(), 1)


def box_mask(boxes, h, w, dev):
    m = torch.zeros(h, w, dtype=torch.bool, device=dev)
    for x1, y1, x2, y2 in boxes:
        m[int(y1 * h):int(math.ceil(y2 * h)), int(x1 * w):int(math.ceil(x2 * w))] = True
    return m


def seg_dist(a1, a2, b1, b2):
    """shortest distance between two 2-D segments (0 if they cross)"""
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2 = cross(b1, b2, a1), cross(b1, b2, a2)
    d3, d4 = cross(a1, a2, b1), cross(a1, a2, b2)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return 0.0

    def pd(p, s1, s2):
        vx, vy = s2[0] - s1[0], s2[1] - s1[1]
        L = vx * vx + vy * vy
        t = 0 if L == 0 else max(0, min(1, ((p[0] - s1[0]) * vx + (p[1] - s1[1]) * vy) / L))
        return math.hypot(p[0] - s1[0] - t * vx, p[1] - s1[1] - t * vy)
    return min(pd(a1, b1, b2), pd(a2, b1, b2), pd(b1, a1, a2), pd(b2, a1, a2))


def ang_diff(a, b, half=False):
    p = math.pi if half else 2 * math.pi
    d = (a - b) % p
    return d - p if d > p / 2 else d


# --------------------------------------------------------------------------- one frame
class FrameReader:
    """One game-area frame (uint8 RGB numpy [H, W, 3]) -> everything visible in it."""

    def __init__(self, device=None):
        self.dev = device or DEV          # DEV read now, so laptop mode can switch it to the CPU
        self._masks = {}
        self._prev_gray = self._prev_t = None     # previous working image (motion BladeNet)
        self._small = None                        # CPU copy of the working image (live frames)
        self.status_tmpl = {}                     # "Staggered" / "Weakened" / "Safe zone" text
        if _cv2 is not None:
            for f, col in STATUS_NAMES.items():
                p = P.TEMPLATES / f"status_{f}.png"
                if p.exists():
                    self.status_tmpl[col] = _cv2.imread(str(p), 0).astype(np.float32)
            self._tophat_k = _cv2.getStructuringElement(_cv2.MORPH_RECT, (9, 9))
        self.tmpl = None
        p = P.TEMPLATES / "death_buttons.png"
        if p.exists():
            t = torch.from_numpy(np.asarray(Image.open(p).convert("L"), np.float32)).to(self.dev)
            self.tmpl = (t - t.mean()) / (t.std() + 1e-6)
        # trained enemy-blade finder (akayuki_bladenet.py), if you've trained one
        # It's used for each job only if it scored well enough on frames it never trained on:
        # enemy blades (held-out F1) and your own blade (held-out accuracy) separately.
        self.blade_det = None
        self.net_enemy = self.net_own = self.use_crops = False
        self.steel_mode = "line finder (untrained)"
        self.own_mode = "colour rules"
        self.sword_note = None
        try:
            import akayuki_bladenet
            det = None
            # laptop mode plugs in the ONNX / DirectML detector here (DETECTOR_FACTORY)
            if DETECTOR_FACTORY:
                det = DETECTOR_FACTORY()
            elif SWORD_FINDER == "yolo" and str(self.dev).startswith("cuda"):   # TensorRT needs the GPU
                try:
                    import akayuki_swordyolo
                    det = akayuki_swordyolo.YoloSwordDetector(device=self.dev)
                except Exception as e:                 # no engine / TensorRT / model: the old finder
                    self.sword_note = f"YOLO sword finder unavailable ({e}): BladeNet used"
                    print(f"[vision] {self.sword_note}")
            if det is None and not DETECTOR_FACTORY:
                det = akayuki_bladenet.load_detector(require_good=False)
            if det is not None:
                self.net_enemy = det.usable
                self.net_own = det.own_usable
                if self.net_enemy or self.net_own:
                    self.blade_det = det
                if self.net_enemy:
                    self.steel_mode = det.info
                else:
                    self.steel_mode = (f"line finder (BladeNet enemy F1 {det.f1:.2f} is below "
                                       f"{akayuki_bladenet.MIN_F1:.2f}: label more enemy blades)")
                if self.net_own:
                    who = "YOLO sword finder" if type(det).__name__ == "YoloSwordDetector" else "BladeNet"
                    self.own_mode = f"{who} ({det.own_score * 100:.0f}% right on held-out frames)"
                self.use_crops = self.net_enemy and det.crops
                if self.use_crops:
                    self.steel_mode += " + close-ups of far enemies"
        except Exception:
            self.blade_det = None
        # the colour rules were measured on, and BladeNet's own-blade head learned from, your red blade
        # skin (assets/cosmetics.json): say so when the skin in assets/recorder_profile.json is another
        # colour. Nothing else changes.
        self.skin_note = None
        try:
            import akayuki_cosmetics
            self.skin_note = akayuki_cosmetics.own_blade_warning()
        except Exception:
            self.skin_note = None
        if self.skin_note:
            self.own_mode += f" (WARNING {self.skin_note})"
        # how near each enemy sword is (akayuki_range.py), on the CPU: a few 64x64 close-ups
        # cost well under a millisecond there, and on the GPU every frame would wait for it
        self.range = None
        if self.blade_det is not None and self.net_enemy:
            try:
                import akayuki_range
                if akayuki_range.NET_PATH.exists():
                    self.range = akayuki_range.RangeEstimator(device="cpu")
            except Exception:
                self.range = None
        self.hud = None
        if HUD_READERS:
            try:
                import hud as _hud
                self.hud = _hud.HudReader()
            except Exception as e:               # never let the HUD readers stop the coach
                print(f"HUD readers off ({e})")

    def _prep(self, frame, bgra=None):
        H, W = frame.shape[:2]
        h = int(round(H * WORK_W / W))
        if _cv2 is not None and W >= 2 * WORK_W:
            # Live game frames (1900-2560 wide): OpenCV shrinks the whole frame straight to the
            # working size (area average, SIMD) and only that small image is uploaded. The
            # PyTorch way below converts the full frame to float first: 19-40 ms on a 6-core
            # CPU, ~4 ms this way. At these 3-4x shrinks both average the same ~4x4 blocks.
            # Smaller frames (960-wide videos / test images, 1.5x) keep the PyTorch maths
            # BladeNet's threshold was tuned with: there the two differ (held-out F1 0.56 vs 0.64).
            if bgra is not None:
                small = _cv2.cvtColor(_cv2.resize(bgra, (WORK_W, h), interpolation=_cv2.INTER_AREA),
                                      _cv2.COLOR_BGRA2RGB if bgra.shape[2] == 4 else _cv2.COLOR_BGR2RGB)
            else:
                small = _cv2.resize(np.ascontiguousarray(frame[..., :3]), (WORK_W, h), interpolation=_cv2.INTER_AREA)
            self._small = small
            t = torch.from_numpy(small).to(self.dev).permute(2, 0, 1).float()
            return t, h, WORK_W
        self._small = None
        step = max(1, frame.shape[1] // (2 * WORK_W))     # 2560 wide -> send 1280 to the GPU
        if step > 1:
            frame = frame[::step, ::step]
        t = torch.from_numpy(np.require(frame, requirements="CW")).to(self.dev)
        t = t.permute(2, 0, 1).float().unsqueeze(0)
        H, W = frame.shape[:2]
        h = int(round(H * WORK_W / W))
        if W != WORK_W:
            t = F.interpolate(t, size=(h, WORK_W), mode="area")
        return t[0], h, WORK_W

    def masks(self, h, w):
        if (h, w) not in self._masks:
            self._masks[(h, w)] = (box_mask(HUD_ALL, h, w, self.dev),
                                   box_mask(HUD_ARROWS, h, w, self.dev))
        return self._masks[(h, w)]

    def _motion(self, img, t):
        """Motion map for BladeNet: how much each working-image pixel changed since the
        previous reading (same formula as the training maps, akayuki_bladenet.motion_np).
        None for the first reading, after a gap (> MOTION_MAX_GAP s) or a size change."""
        import akayuki_bladenet as B
        # grey from the CPU copy of the working image when there is one (no GPU round trip)
        small = self._small
        g = small.astype(np.float32).mean(2) if small is not None else img.mean(0).float().cpu().numpy()
        prev, pt = self._prev_gray, self._prev_t
        self._prev_gray, self._prev_t = g, t
        if prev is None or prev.shape != g.shape or \
                (t is not None and pt is not None and not 0 < t - pt <= MOTION_MAX_GAP):
            return None
        return torch.from_numpy(B.motion_gray(g, prev)).to(self.dev)[None]

    def read(self, frame, bgra=None, t=None):
        """frame: RGB [H, W, 3]; bgra: optional the same frame as the grabber gave it (B, G, R,
        A order, contiguous), which shrinks faster than the channel-swapped view; t: its time
        (seconds), so a motion BladeNet knows when the previous frame is too old to compare"""
        img, h, w = self._prep(frame, bgra)
        hud, hud_arrows = self.masks(h, w)
        r, g, b = img[0], img[1], img[2]
        out = {"w": w, "h": h}
        # red flash + death buttons: computed as GPU tensors and copied in ONE read (they were
        # 1 + 5 separate float() reads, each waiting for the GPU queue)
        out["hit"], out["death"] = self._hit_death(r, b, img, h, w)
        out["feed"] = self._feed(frame)
        out["status"] = self._status(frame)
        out["hud"] = self._hud(frame, out) if self.hud is not None else None
        if self.net_own and self.net_enemy:
            own, own_pix = None, None      # BladeNet reads both blades: the colour rules aren't needed
        else:
            own, own_pix = self._own_blade(img, r, g, b, hud, w, h)
        net_enemies = None
        out["names"] = self._names(r, g, b, hud, w, h)
        if self.blade_det is not None:
            crops = self._enemy_crops(frame, out["names"]) if self.use_crops else None
            if getattr(self.blade_det, "n_in", 3) == 4:
                net_enemies = self.blade_det.find_tensor(img, crops, motion=self._motion(img, t))
            else:
                net_enemies = self.blade_det.find_tensor(img, crops)
            if self.net_own:
                rule_own = own
                o = self.blade_det.last_own
                # on the death screen you have no sword (BladeNet never saw death screens)
                own = None if o is None or out["death"] >= DEATH_NCC else {
                    "hilt": o["hilt"], "tip": o["tip"], "len": o["len"],
                    "angle": math.atan2(o["tip"][1] - o["hilt"][1], o["tip"][0] - o["hilt"][0])}
                # the colour rules' pixels only stand for your blade if both agree on it
                if own is None or rule_own is None or \
                        seg_dist(own["hilt"], own["tip"], rule_own["hilt"], rule_own["tip"]) > 0.03:
                    own_pix = None
        out["own"] = own
        out["threats"] = self._arrows(img, r, g, b, hud_arrows, own, w, h)
        if self.net_enemy:
            out["enemies"] = self._learned_steel(net_enemies, own)
            if self.range is not None and out["enemies"]:
                small = self._small if self._small is not None else \
                    img.permute(1, 2, 0).clamp(0, 255).to(torch.uint8).cpu().numpy()
                for e, v in zip(out["enemies"], self.range.predict(small, [[*e["hilt"], *e["tip"]] for e in out["enemies"]])):
                    e["near"] = v
            out["enemy"] = out["enemies"][0] if out["enemies"] else None
        else:
            out["enemy"] = self._steel(img, hud, own_pix, own, out["names"], w, h)
            out["enemies"] = [out["enemy"]] if out["enemy"] else []
        return out

    def _enemy_crops(self, frame, names):
        """Close-ups of the FULL-resolution frame around up to MAX_CROPS enemy name tags:
        at the working size a far-away blade is ~1 pixel thick, in the close-up it's ~3."""
        if not names:
            return None
        import akayuki_bladenet as BN
        H, W = frame.shape[:2]
        out = []
        for nx, ny in names[:MAX_CROPS]:
            x0, y0, x1, y1 = BN.enemy_crop(nx, ny, W / H)
            px0, py0, px1, py1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
            if px1 - px0 < 16 or py1 - py0 < 16:
                continue
            sub = np.ascontiguousarray(frame[py0:py1, px0:px1, :3])
            t = torch.from_numpy(sub).to(self.dev).permute(2, 0, 1).float()
            out.append(((px0 / W, py0 / H, px1 / W, py1 / H), t))
        return out or None

    def _learned_steel(self, found, own):
        """Enemy blades from the trained BladeNet, best first, in the same format as _steel."""
        res = []
        for bd in found:
            (hx, hy), (tx, ty) = bd["hilt"], bd["tip"]
            if own is not None and seg_dist((hx, hy), (tx, ty), own["hilt"], own["tip"]) < 0.01 and \
                    abs(ang_diff(math.atan2(ty - hy, tx - hx), own["angle"], half=True)) < 0.3:
                continue                                  # that's your own blade
            gap = seg_dist((hx, hy), (tx, ty), own["hilt"], own["tip"]) if own is not None else None
            res.append({"p1": (hx, hy), "p2": (tx, ty), "x": (hx + tx) / 2, "y": (hy + ty) / 2,
                        "angle": math.atan2(ty - hy, tx - hx), "len": bd["len"], "gap": gap,
                        "conf": bd["conf"], "hilt": (hx, hy), "tip": (tx, ty), "near": bd.get("near")})
        return res

    def _hit_death(self, r, b, img, h, w):
        """-> (hit, death) as floats, with one GPU->CPU copy for both"""
        parts = [self._hit_t(r, b, h, w)]
        d = self._death_t(img, h, w)
        if d is not None:
            parts.append(d)
        v = torch.cat([p.reshape(-1) for p in parts]).tolist()
        hit = float(np.clip((v[0] - HIT_EDGE) / 40.0, 0, 1))
        death = (max(v[1:]) if len(v) > 1 else -1.0) if self.tmpl is not None else 0.0
        return hit, death

    # ---- red flash at the screen edge (the start of a death, or a hit)
    @staticmethod
    def _hit_t(r, b, h, w):
        """mean R-B of the edge band, as a 0-d tensor (no GPU sync)"""
        bw = max(2, w // 14)
        rb = r - b
        band = torch.cat([rb[:, :bw].flatten(), rb[:, -bw:].flatten(), rb[-max(2, h // 10):, :].flatten()])
        return band.mean()

    # ---- death screen buttons
    def _death_t(self, img, h, w):
        """template score of the death buttons at 5 heights, as a (k,) tensor (no GPU sync), or
        None (no template / box too small)"""
        if self.tmpl is None:
            return None
        gray = img.mean(0)
        th, tw = self.tmpl.shape
        cs = []
        for off in (-0.02, -0.01, 0.0, 0.01, 0.02):
            x1, y1, x2, y2 = DEATH_BOX
            y1, y2 = y1 + off, min(1.0, y2 + off)
            c = gray[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            if c.numel() < 50:
                continue
            cs.append(F.interpolate(c[None, None], size=(th, tw), mode="bilinear", align_corners=False)[0, 0])
        if not cs:
            return None
        c = torch.stack(cs)                                   # (k, th, tw)
        mu = c.mean((1, 2), keepdim=True)
        sd = c.flatten(1).std(1).view(-1, 1, 1)
        return (((c - mu) / (sd + 1e-6)) * self.tmpl).mean((1, 2))


    # ---- the game's HUD (tools/hud.py): blood, poise, stagger, dashes, ping
    def _hud(self, frame, out):
        try:
            return self.hud.read(frame, death=out["death"], status=out["status"])
        except Exception:
            return None

    # ---- your state: "Staggered" / "Weakened" / "Safe zone" above the poise bar
    def _status(self, frame):
        """-> "staggered" / "weakened" / "safe_zone" or None (from the full-resolution frame)"""
        if not self.status_tmpl:
            return None
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = STATUS_BOX
        reg = np.ascontiguousarray(frame[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W), :3])
        if reg.size == 0:
            return None
        if W != 960:                               # the templates were cut at 960 wide
            reg = _cv2.resize(reg, (max(1, round(reg.shape[1] * 960 / W)), max(1, round(reg.shape[0] * 960 / W))),
                              interpolation=_cv2.INTER_AREA)
        g = _cv2.cvtColor(reg, _cv2.COLOR_RGB2GRAY)
        th = _cv2.morphologyEx(g, _cv2.MORPH_TOPHAT, self._tophat_k).astype(np.float32)
        sc = {}
        for col, t in self.status_tmpl.items():
            if th.shape[0] >= t.shape[0] and th.shape[1] >= t.shape[1]:
                sc[col] = float(_cv2.matchTemplate(th, t, _cv2.TM_CCOEFF_NORMED).max())
        if not sc:
            return None
        order = sorted(sc.items(), key=lambda kv: -kv[1])
        best = order[0]
        second = order[1][1] if len(order) > 1 else 0.0
        return best[0] if best[1] >= STATUS_THR and best[1] - second >= STATUS_MARGIN else None

    # ---- kill feed "+XP" lines (full-resolution, small region)
    @staticmethod
    def _feed(frame):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = FEED_BOX
        reg = frame[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]
        if reg.size == 0:
            return []
        step = max(1, W // 960)                          # look at ~960-wide resolution
        reg = reg[::step, ::step].astype(np.int16)
        hh = H / step
        r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
        gold = (r > 150) & (g > 110) & (r - b > 45) & (r - g > 8) & (r - g < 75) & (g - b > 25)
        on = gold.sum(1) >= 2
        lines, start = [], None
        for i, v in enumerate(list(on) + [False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                if 3 <= i - start <= 14 * hh / 511:
                    cols = np.nonzero(gold[start:i].any(0))[0]
                    width = (cols.max() - cols.min() + 1) * step / W
                    right = x1 + (cols.max() + 1) * step / W
                    if FEED_W[0] <= width <= FEED_W[1] and right >= FEED_RIGHT:
                        y = y1 + (start + i) / 2 * step / H
                        # count the separate glyphs of "+25XP": + digits X P. This doesn't
                        # depend on screen resolution (the width does: Roblox scales UI text)
                        # walk left from the right end of the text; stop at a gap wider than
                        # a letter (gold lantern light / sparks further left aren't text)
                        colon = gold[start:i].any(0)
                        gap_max = max(2, int(0.9 * (i - start)))
                        # a 1-column break inside a letter (text fading in, compression)
                        # doesn't start a new letter; real letter gaps are 2+ columns
                        glyphs, j, gap = 1, int(cols.max()), 0
                        while j >= 0:
                            if colon[j]:
                                if gap >= 2:
                                    glyphs += 1
                                gap = 0
                            else:
                                gap += 1
                                if gap > gap_max:
                                    break
                            j -= 1
                        lum = float(r[start:i][gold[start:i]].mean())     # fades as it ages
                        # At full resolution the glyph count above merges letters (it reads a
                        # half-size copy) and gold player names ("X killed Fujin") pass the
                        # colour test. So when the text is big enough, look at the line again
                        # at full size: "+8XP" / "+25XP" / "+100XP" are all capitals and digits
                        # standing on one baseline, and their width / height tells them apart.
                        oy, ox = int(y1 * H), int(x1 * W)
                        full = _feed_shape(frame[oy + max(0, start - 1) * step:oy + (i + 1) * step,
                                                 ox:int(x2 * W)])
                        if full is not None:
                            ratio, upright = full
                            if upright < FEED_UPRIGHT or not FEED_RATIO[0] <= ratio <= FEED_RATIO[-1]:
                                start = None
                                continue                          # a name, or a faded / merged line
                            glyphs = 4 if ratio < FEED_RATIO[1] else (5 if ratio < FEED_RATIO[2] else 6)
                        if lines and y - lines[-1]["y"] < 0.016:      # one line split in two
                            lines[-1]["w"] = max(lines[-1]["w"], width)
                            lines[-1]["glyphs"] = max(lines[-1]["glyphs"], glyphs)
                        else:
                            lines.append({"y": y, "w": width, "glyphs": glyphs, "lum": lum})
                start = None
        return lines

    # ---- your glowing blade
    def _own_blade(self, img, r, g, b, hud, w, h):
        red = (r >= BLADE_RED[0]) & (r - g >= BLADE_RED[1]) & (r - b >= BLADE_RED[2])
        hot = (r >= BLADE_HOT[0]) & (g >= BLADE_HOT[1]) & (r - g >= 25) & (r - b >= 25)
        m = (red | hot) & ~hud
        # close 1-pixel gaps (fog and snowflakes break a dim blade into pieces)
        m = (F.max_pool2d(m[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~hud
        bl = blobs(m, img, min_px=6)
        if bl is None:
            return None, None
        glowing = bl["hot"] >= BLADE_MIN_HOT
        thin = ((bl["length"] >= THIN_BLADE[0] * w) & (bl["width"] <= THIN_BLADE[1] * w + 2)
                & (bl["elong"] >= THIN_BLADE[2]))
        normal = (bl["length"] >= BLADE_MIN_LEN * w) & (bl["elong"] >= BLADE_MIN_ELONG) & (glowing | thin)
        # pointing toward / away from the camera the glowing blade is only a short stub
        stub = (bl["length"] >= SHORT_BLADE[0] * w) & (bl["elong"] >= SHORT_BLADE[1]) & \
            (bl["hot"] >= SHORT_BLADE[2]) & (bl["cy"] > 0.25 * h)
        ok = bl["keep"] & (normal | stub) & (bl["width"] <= BLADE_MAX_WIDTH * w)
        if not ok.any():
            return None, None
        k = int(np.argmax(np.where(ok, bl["length"] + 3 * bl["hot"], -1)))
        cx, cy, dx, dy = bl["cx"][k], bl["cy"][k], bl["dx"][k], bl["dy"][k]
        e1 = (cx + dx * bl["pmin"][k], cy + dy * bl["pmin"][k])
        e2 = (cx + dx * bl["pmax"][k], cy + dy * bl["pmax"][k])
        gray = img.mean(0)

        def dark_beyond(e, sgn):          # the hilt is dark, right past one end of the glow
            px = int(np.clip(e[0] + sgn * dx * 6, 0, w - 1))
            py = int(np.clip(e[1] + sgn * dy * 6, 0, h - 1))
            return float(gray[max(0, py - 1):py + 2, max(0, px - 1):px + 2].mean())
        b1, b2 = dark_beyond(e1, -1), dark_beyond(e2, +1)
        if abs(b1 - b2) > 25:
            hilt, tip = (e1, e2) if b1 < b2 else (e2, e1)
        else:                              # tie: the hilt is the end nearer your hands
            d1 = math.hypot(e1[0] - w / 2, e1[1] - h)
            d2 = math.hypot(e2[0] - w / 2, e2[1] - h)
            hilt, tip = (e1, e2) if d1 < d2 else (e2, e1)
        pix = (bl["ys"][bl["inv"] == k], bl["xs"][bl["inv"] == k])
        own = {"tip": (tip[0] / w, tip[1] / h), "hilt": (hilt[0] / w, hilt[1] / h),
               "angle": math.atan2(tip[1] - hilt[1], tip[0] - hilt[0]),
               "len": float(bl["length"][k]) / w}
        return own, pix

    # ---- threat arrows
    def _arrows(self, img, r, g, b, hud, own, w, h):
        mx = torch.maximum(g, b)
        red = (r >= ARROW_MIN_R) & (r - mx >= ARROW_MIN_SAT) & ((b - g).abs() <= ARROW_MAX_BG) & ~hud
        bl = blobs(red, img, min_px=4)
        if bl is None:
            return []
        # any red-ish thing at all, for the "is it alone?" test
        loose = ((r >= 80) & (r - mx >= 30)).float()
        integ = F.pad(loose.cumsum(0).cumsum(1), (1, 0, 1, 0)).cpu().numpy()

        def area_sum(x0, y0, x1, y1):
            x0, y0 = int(max(0, x0)), int(max(0, y0))
            x1, y1 = int(min(w, x1)), int(min(h, y1))
            if x1 <= x0 or y1 <= y0:
                return 0.0
            return float(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])
        seg = None
        if own is not None:
            (hx, hy), (tx, ty) = own["hilt"], own["tip"]
            ex, ey = (tx - hx) * 0.35, (ty - hy) * 0.35
            seg = ((hx - ex, hy - ey), (tx + ex, ty + ey))
        out = []
        for k in np.nonzero(bl["keep"])[0]:
            cx, cy = bl["cx"][k], bl["cy"][k]
            bw, bh = bl["x1"][k] - bl["x0"][k] + 1, bl["y1"][k] - bl["y0"][k] + 1
            size = max(bw, bh) / w
            rr = math.hypot((cx - w / 2) / h, (cy - h / 2) / h)
            fill = bl["n"][k] / max(1.0, bw * bh)
            if not (ARROW_RING[0] <= rr <= ARROW_RING[1] and ARROW_SIZE[0] <= size <= ARROW_SIZE[1]
                    and ARROW_FILL[0] <= fill <= ARROW_FILL[1] and bl["elong"][k] <= ARROW_MAX_ELONG):
                continue
            around = area_sum(bl["x0"][k] - 0.5 * bw, bl["y0"][k] - 0.5 * bh,
                              bl["x1"][k] + 1 + 0.5 * bw, bl["y1"][k] + 1 + 0.5 * bh) - bl["n"][k]
            if around > ARROW_ISOLATION * bl["n"][k]:
                continue                      # part of something bigger: armour, scabbard, blood
            if seg is not None and seg_dist((cx / w, cy / h), (cx / w, cy / h), *seg) < 0.03:
                continue
            sat = bl["r"][k] - (bl["g"][k] + bl["b"][k]) / 2
            close = float(np.clip((sat - 25) / 80.0, 0.05, 1.0))
            out.append({"x": cx / w, "y": cy / h, "angle": math.atan2(cx - w / 2, -(cy - h / 2)),
                        "close": close})
        return out

    # ---- enemy name tags (anchor for where enemy blades are)
    @staticmethod
    def _names(r, g, b, hud, w, h):
        m = (r >= NAME_COL[0]) & (r - g >= NAME_COL[1]) & (b - g >= NAME_COL[2]) & \
            (b - g <= NAME_COL[3]) & ~hud
        m[int(0.8 * h):] = False
        if int(m.sum()) < 6:
            return []
        if _cv2 is not None:
            # OpenCV: join letters (3x9 dilation) and get each tag's box + centre in one call.
            # The blob statistics below cost ~20 ms on a laptop CPU; this ~1 ms. Same result.
            mm = _cv2.dilate(m.to(torch.uint8).cpu().numpy(), np.ones((3, 9), np.uint8))
            n, _, st, cen = _cv2.connectedComponentsWithStats(mm, connectivity=8)
            out = []
            for k in range(1, n):
                x0, y0, bw, bh, area = st[k]
                if area >= 10 and 0.02 * w <= bw <= 0.2 * w and 0.006 * h <= bh <= 0.035 * h and bw > 2.5 * bh:
                    out.append((float(cen[k][0]) / w, float(y0) / h))
            return out[:6]
        m = F.max_pool2d(m[None, None].float(), (3, 9), 1, (1, 4))[0, 0] > 0   # join letters
        bl = blobs(m, None, min_px=10)
        if bl is None:
            return []
        out = []
        for k in np.nonzero(bl["keep"])[0]:
            bw, bh = bl["x1"][k] - bl["x0"][k] + 1, bl["y1"][k] - bl["y0"][k] + 1
            if 0.02 * w <= bw <= 0.2 * w and 0.006 * h <= bh <= 0.035 * h and bw > 2.5 * bh:
                out.append((float(bl["cx"][k]) / w, float(bl["y0"][k]) / h))
        return out[:6]

    # ---- enemy steel
    def _steel(self, img, hud, own_pix, own, names, w, h):
        gray = img.mean(0, keepdim=True).unsqueeze(0)
        closed = -F.max_pool2d(-F.max_pool2d(gray, 7, 1, 3), 7, 1, 3)
        tophat = (closed - gray)[0, 0]
        roi = torch.zeros(h, w, dtype=torch.bool, device=self.dev)
        if names:                                       # search below/around enemy name tags
            for nx, ny in names:
                roi[int(max(0, ny - 0.02) * h):int(min(1, ny + 0.40) * h),
                    int(max(0, nx - 0.13) * w):int(min(1, nx + 0.13) * w)] = True
        else:
            roi[int(0.2 * h):int(0.85 * h), int(0.2 * w):int(0.8 * w)] = True
        m = (tophat > STEEL_TOPHAT) & roi & ~hud
        if own_pix is not None:
            bm = torch.zeros(h, w, dtype=torch.bool, device=self.dev)
            bm[own_pix[0], own_pix[1]] = True
            m &= ~(F.max_pool2d(bm[None, None].float(), 13, 1, 6)[0, 0] > 0)
        ys, xs = torch.nonzero(m, as_tuple=True)
        if len(xs) < STEEL_VOTES:
            return None
        if len(xs) > 6000:
            k = torch.topk(tophat[ys, xs], 6000).indices
            ys, xs = ys[k], xs[k]
        line = hough_best(xs.float(), ys.float(), w, h, self.dev,
                          check=lambda p1, p2: thin_line(gray[0, 0], p1, p2))
        if line is None:
            return None
        (x1, y1), (x2, y2), votes = line
        ln = math.hypot(x2 - x1, y2 - y1) / w
        if not (STEEL_MIN_LEN <= ln <= STEEL_MAX_LEN) or votes < STEEL_VOTES:
            return None
        if votes / max(ln * w, 1) < 0.55:
            return None
        if abs(math.sin(math.atan2(y2 - y1, x2 - x1))) < 0.12 and ln > 0.10:
            return None                                  # horizon / arena edge
        gap = None
        if own is not None:
            gap = seg_dist((x1 / w, y1 / h), (x2 / w, y2 / h), own["hilt"], own["tip"])
        return {"p1": (x1 / w, y1 / h), "p2": (x2 / w, y2 / h), "x": (x1 + x2) / 2 / w,
                "y": (y1 + y2) / 2 / h, "angle": math.atan2(y2 - y1, x2 - x1), "len": ln, "gap": gap}


def thin_line(gray, p1, p2, off=4, need=18.0):
    """True if the segment is a THIN dark line: lighter than the line on BOTH sides."""
    h, w = gray.shape
    x1, y1 = p1
    x2, y2 = p2
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 4:
        return False
    nx, ny = -(y2 - y1) / L, (x2 - x1) / L
    t = torch.linspace(0.1, 0.9, 16, device=gray.device)
    px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t

    def samp(dx, dy):
        xx = (px + dx).round().long().clamp(0, w - 1)
        yy = (py + dy).round().long().clamp(0, h - 1)
        return gray[yy, xx]
    mid = samp(0, 0)
    both = torch.minimum(samp(nx * off, ny * off) - mid, samp(-nx * off, -ny * off) - mid)
    return float((both > need).float().mean()) >= 0.6


def hough_best(xs, ys, w, h, dev, n_theta=90, tol=1.5, check=None):
    """GPU Hough transform: best straight line through the points and the longest solid run
    along it. -> ((x1,y1), (x2,y2), votes) in pixels, or None."""
    th = torch.linspace(0, math.pi, n_theta + 1, device=dev)[:-1]
    c, s = torch.cos(th), torch.sin(th)
    diag = int(math.hypot(w, h)) + 1
    rho = (xs[:, None] * c[None] + ys[:, None] * s[None]).round().long() + diag
    nb = 2 * diag + 1
    idx = rho + torch.arange(n_theta, device=dev)[None] * nb
    acc = torch.bincount(idx.flatten(), minlength=n_theta * nb).view(n_theta, nb).float()
    acc = acc + torch.roll(acc, 1, 1) + torch.roll(acc, -1, 1)
    for _ in range(6):
        k = int(acc.argmax())
        ti, ri = divmod(k, nb)
        if acc[ti, ri] < 6:
            return None
        acc[max(0, ti - 3):ti + 4, max(0, ri - 4):ri + 5] = 0
        r0 = ri - diag
        ct, st = float(c[ti]), float(s[ti])
        on = (xs * ct + ys * st - r0).abs() <= tol
        if int(on.sum()) < 6:
            continue
        px, py = xs[on], ys[on]
        t = px * -st + py * ct
        order = torch.argsort(t)
        t, px, py = t[order], px[order], py[order]
        gaps = torch.nonzero(t[1:] - t[:-1] > 5).flatten().tolist()
        starts, ends = [0] + [g + 1 for g in gaps], gaps + [len(t) - 1]
        a, b = max(zip(starts, ends), key=lambda se: se[1] - se[0])
        if b - a + 1 < 6:
            continue
        p1, p2 = (float(px[a]), float(py[a])), (float(px[b]), float(py[b]))
        if check is not None and not check(p1, p2):
            continue
        return (p1, p2, b - a + 1)
    return None


# --------------------------------------------------------------------------- over time
class BladeTracks:
    """Follows each enemy blade from frame to frame: the same blade keeps its id, its ends
    are smoothed (alpha-beta filter), it keeps going for TRACK_COAST seconds when a frame
    misses it (motion blur), and it has a velocity, so swings can be measured and predicted.
    BladeNet now and then swaps hilt and tip on a blurry frame; a track keeps its own
    orientation unless the new reading is confident."""

    def __init__(self, gate=TRACK_GATE, coast=TRACK_COAST, alpha=0.65, beta=0.35, confirm=2, sure=0.85,
                 tag_coast=None):
        self.gate, self.coast, self.alpha, self.beta = gate, coast, alpha, beta
        self.confirm, self.sure = confirm, sure    # readings needed before a blade counts
        self.tag_coast = TRACK_TAG_COAST if tag_coast is None else tag_coast
        self.tag_confirm = TAG_CONFIRM
        self.tracks = []
        self.next_id = 1

    @staticmethod
    def near_tag(tr, names):
        """is this track's blade next to an enemy's body (under a visible name tag)?"""
        if not names:
            return False
        for k in (0.0, 0.5, 1.0):
            x = tr["hilt"][0] + (tr["tip"][0] - tr["hilt"][0]) * k
            y = tr["hilt"][1] + (tr["tip"][1] - tr["hilt"][1]) * k
            for nx, ny in names:
                dy = 0.0 if ny <= y <= ny + 0.30 else min(abs(y - ny), abs(y - ny - 0.30))
                if math.hypot(x - nx, dy) <= TAG_NEAR:
                    return True
        return False

    def clear(self):
        self.tracks = []

    @staticmethod
    def _err(h1, t1, h2, t2):
        same = max(math.dist(h1, h2), math.dist(t1, t2))
        flip = max(math.dist(h1, t2), math.dist(t1, h2))
        return (same, False) if same <= flip else (flip, True)

    def update(self, t, found, names=None):
        """found: enemy blades this frame ({"hilt", "tip", "conf", ...}); names: enemy name
        tags seen this frame [(x, y)] (for tag_coast). -> live tracks,
        each {"id", "hilt", "tip", "v_hilt", "v_tip", "conf", "age", "coasting", "len"}"""
        for tr in self.tracks:                     # where each track should be now
            dt = max(0.0, t - tr["t"])
            tr["ph"] = (tr["hilt"][0] + tr["v_hilt"][0] * dt, tr["hilt"][1] + tr["v_hilt"][1] * dt)
            tr["pt"] = (tr["tip"][0] + tr["v_tip"][0] * dt, tr["tip"][1] + tr["v_tip"][1] * dt)
        pairs = []
        for i, tr in enumerate(self.tracks):
            # the gate was tuned at 30 readings/s; at fewer (laptop) a blade moves further
            # between readings, so it widens with the time since the track was last updated
            gate = self.gate * min(3.0, max(1.0, (t - tr["t"]) * 30.0))
            for j, f in enumerate(found):
                e, flip = self._err(tr["ph"], tr["pt"], f["hilt"], f["tip"])
                if e <= gate:
                    pairs.append((e, i, j, flip))
        used_t, used_f = set(), set()
        for e, i, j, flip in sorted(pairs):
            if i in used_t or j in used_f:
                continue
            used_t.add(i)
            used_f.add(j)
            tr, f = self.tracks[i], found[j]
            h, tp = (f["tip"], f["hilt"]) if (flip and f.get("conf", 0) < 0.8) else (f["hilt"], f["tip"])
            if flip and f.get("conf", 0) >= 0.8:  # a confident reading wins: turn the track round
                tr["ph"], tr["pt"] = tr["pt"], tr["ph"]
                tr["v_hilt"], tr["v_tip"] = tr["v_tip"], tr["v_hilt"]
            dt = max(1e-3, t - tr["t"])
            for key, pk, meas in (("hilt", "ph", h), ("tip", "pt", tp)):
                vk = "v_" + key
                rx, ry = meas[0] - tr[pk][0], meas[1] - tr[pk][1]       # surprise
                tr[key] = (tr[pk][0] + self.alpha * rx, tr[pk][1] + self.alpha * ry)
                tr[vk] = (tr[vk][0] + self.beta * rx / dt, tr[vk][1] + self.beta * ry / dt)
                # a blade can't cross the screen in a moment: clamp silly velocities
                sp = math.hypot(*tr[vk])
                if sp > 6.0:
                    tr[vk] = (tr[vk][0] * 6.0 / sp, tr[vk][1] * 6.0 / sp)
            tr["t"], tr["seen"], tr["coasting"] = t, t, False
            tr["conf"] = 0.7 * tr["conf"] + 0.3 * f.get("conf", 0.5)
            tr["len"] = f.get("len", tr["len"])
            fresh_depth = t - tr.get("near_depth_t", -9.0) < DEPTH_HOLD   # helper's answer still stands
            if f.get("near") is not None and not fresh_depth:   # distance changes slowly: smooth it
                tr["near"] = f["near"] if tr.get("near") is None else 0.7 * tr["near"] + 0.3 * f["near"]
            tr["hits"] += 1
        keep = []
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                # an unconfirmed track (seen once) that's missing now was a one-frame false find
                if tr["hits"] < self.confirm:
                    continue                       # gone
                unseen = t - tr["seen"]
                if unseen > self.coast:
                    # past the normal coast: kept only next to a visible enemy, held still
                    if not (self.tag_coast > 0 and unseen <= self.tag_coast and self.near_tag(tr, names)):
                        continue                   # gone
                    tr["v_hilt"] = tr["v_tip"] = (0.0, 0.0)
                    tr["ph"], tr["pt"] = tr["hilt"], tr["tip"]
                tr["hilt"], tr["tip"], tr["t"], tr["coasting"] = tr["ph"], tr["pt"], t, True
            keep.append(tr)
        for j, f in enumerate(found):
            if j not in used_f:
                # a new blade counts at once if BladeNet is very sure, or (TAG_CONFIRM) if it is
                # next to an enemy's name tag and fairly sure: a quick draw is over in ~4 readings
                instant = f.get("conf", 0) >= self.sure or (
                    self.tag_confirm is not None and f.get("conf", 0) >= self.tag_confirm
                    and self.near_tag({"hilt": f["hilt"], "tip": f["tip"]}, names))
                keep.append({"id": self.next_id, "hilt": tuple(f["hilt"]), "tip": tuple(f["tip"]),
                             "v_hilt": (0.0, 0.0), "v_tip": (0.0, 0.0), "conf": f.get("conf", 0.5),
                             "len": f.get("len", math.dist(f["hilt"], f["tip"])), "t": t, "seen": t,
                             "born": t, "coasting": False, "near": f.get("near"),
                             "hits": self.confirm if instant else 1})
                self.next_id += 1
        self.tracks = keep
        out = []
        for tr in keep:
            if tr["hits"] < self.confirm:
                continue                           # not reported until seen twice (or very sure)
            d = {k: tr.get(k) for k in ("id", "hilt", "tip", "v_hilt", "v_tip", "conf", "len", "coasting", "near")}
            d["age"] = t - tr["born"]
            out.append(d)
        return out

    def predict(self, track, ahead):
        h = (track["hilt"][0] + track["v_hilt"][0] * ahead, track["hilt"][1] + track["v_hilt"][1] * ahead)
        tp = (track["tip"][0] + track["v_tip"][0] * ahead, track["tip"][1] + track["v_tip"][1] * ahead)
        return h, tp


def enemy_dict(track, own):
    """a track in the format the rest of the vision uses for an enemy blade"""
    (hx, hy), (tx, ty) = track["hilt"], track["tip"]
    gap = seg_dist((hx, hy), (tx, ty), own["hilt"], own["tip"]) if own is not None else None
    return {"p1": (hx, hy), "p2": (tx, ty), "x": (hx + tx) / 2, "y": (hy + ty) / 2,
            "angle": math.atan2(ty - hy, tx - hx), "len": math.dist((hx, hy), (tx, ty)), "gap": gap,
            "conf": track["conf"], "hilt": (hx, hy), "tip": (tx, ty), "id": track["id"],
            "v_tip": track["v_tip"], "v_hilt": track["v_hilt"], "age": track["age"],
            "coasting": track["coasting"],
            # 0 far .. 1 near (BladeNet's distance output, smoothed over the track), or None
            "near": track.get("near")}


OWN_HILT_JUMP = 0.15     # screen widths: a bigger hilt move in one reading is a different object (Tracker)
# where your own hilt can be on screen (x0, x1, y0): 808 of 815 hand-checked own blades are inside; static red
# look-alikes in the dojo (hilt at 0.99,0.25 / 0.26,0.28) are outside (live minute 11 Dec)
OWN_HILT_ZONE = (0.10, 0.92, 0.30)


class Tracker:
    """Feeds readings in time order: smooths them, confirms arrows over 2 readings, turns
    flashes / death buttons / kill-feed lines into events, and packs one VIS_DIM row per
    coach tick."""

    def __init__(self):
        self.lock = threading.Lock()
        self.prev_own = self.prev_en = None
        self.prev_own_t = None            # when prev_own was seen (speeds divide by the time since then)
        self.prev_t = None
        self.latest = {}
        self.events = deque(maxlen=80)    # (time, kind, text)
        self.fresh = []                   # (time, kind) not yet collected by the coach
        self.clash_t = -9.0
        self.counts = {k: 0 for k in ("hit", "death", "clash", "parry", "wound", "sever", "kill")}
        self.flash_t = None               # start of the latest red flash
        self.flash_on = False
        self.death_run = 0
        self.dead_until = -9.0
        self.feed_tracks = []             # (y, last seen) of kill-feed lines already counted
        self.prev_arrows = []
        self.own_cand = None              # a blade jump waiting for a second look
        self.en_track = deque(maxlen=12)
        self.blades = BladeTracks()       # every enemy blade, followed frame to frame
        self.ema_turn = 0.0
        # recorder v2 (akayuki_recorder.py): also pack a VIS_DIM row for EVERY reading (not only
        # the 4/s coach tick). Off unless a recorder switches it on, so the tick rows don't change.
        self.per_frame = False
        self.frame_row = None
        self._reset()

    def _reset(self):
        self.n = 0
        self.acc = np.zeros(VIS_DIM, np.float32)
        self.cnt_own = self.cnt_en = self.cnt_en2 = 0
        self.cnt_status = {c: 0 for c in STATUS_NAMES.values()}
        self.thr = np.zeros(8, np.float32)
        self.peaks = {"own_turn_peak": 0.0, "own_tip_speed": 0.0, "en_turn_peak": 0.0,
                      "en_speed_peak": 0.0, "hit": 0.0, "clash": 0.0, "thr_count": 0.0,
                      "death": 0.0, "landed": 0.0, "en_count": 0.0, "tag_count": 0.0, "tag_bare": 0.0}
        self.turn_sum = 0.0
        self.gap_min = 1.0

    def _event(self, t, kind, text):
        self.events.append((t, kind, text))
        self.fresh.append((t, kind))
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def take_events(self):
        """New events since the last call: [(perf_counter time, kind)], kind one of
        hit, death, parry, wound, sever, kill"""
        with self.lock:
            ev, self.fresh = [e for e in self.fresh if e[1] != "clash"], []
        return ev

    @property
    def parries(self):
        return self.counts["parry"]

    @property
    def clashes(self):
        return self.counts["clash"]

    def feed(self, t, r):
        with self.lock:
            self._feed(t, r)

    def depth_answer(self, ids, near):
        """the depth helper's nearness for these tracks (by id): replaces RangeNet's for a while"""
        now = time.perf_counter()
        with self.lock:
            for tr in self.blades.tracks:
                for i, v in zip(ids, near):
                    if i is not None and tr.get("id") == i:
                        tr["near"], tr["near_depth_t"] = float(v), now

    @staticmethod
    def _second_blade(en, tracked, names):
        """the main enemy's other sword (dual wielders), or None: another tracked blade under
        the same name tag as the main one, or (no tag) with its hilt right by the main hilt"""
        if en is None or len(tracked) < 2:
            return None
        others = [e for e in tracked if e.get("id") != en.get("id")]
        tag = None
        for n in names or []:
            if BladeTracks.near_tag(en, [n]):
                tag = n
                break
        if tag is not None:
            same = [e for e in others if BladeTracks.near_tag(e, [tag])]
        else:
            same = [e for e in others if math.dist(e["hilt"], en["hilt"]) < DUAL_HILT]
        if not same:
            return None
        return min(same, key=lambda e: math.dist(e["hilt"], en["hilt"]))

    def _own_filter(self, t, own):
        """Ignore a single-reading jump to a different red thing; accept it if seen twice. A "blade" whose hilt
        is where your hands can't be (OWN_HILT_ZONE) is not yours."""
        if own is not None:
            x0, x1, y0 = OWN_HILT_ZONE
            if not (x0 <= own["hilt"][0] <= x1 and own["hilt"][1] >= y0):
                own = None
        p = self.prev_own
        if own is None or p is None or t - self.prev_t > 0.25:
            self.own_cand = None
            return own
        # your hilt is in your hands: between readings it moves < 0.05 of the screen (live minute 11 Dec: p90
        # 0.045), while a detection on another red thing jumps ~0.4. A hilt jump alone is a jump too: before, the
        # angle also had to change by 1 rad, so a same-angle look-alike flickered in and out every reading
        hilt_jump = math.dist(own["hilt"], p["hilt"]) > OWN_HILT_JUMP
        jump = hilt_jump or (abs(ang_diff(own["angle"], p["angle"], half=True)) > 1.0 and
                             math.hypot(own["tip"][0] - p["tip"][0], own["tip"][1] - p["tip"][1]) > 0.15)
        if not jump:
            self.own_cand = None
            return own
        c = self.own_cand
        if c is not None and abs(ang_diff(own["angle"], c["angle"], half=True)) < 0.5 and \
                math.dist(own["hilt"], c["hilt"]) <= OWN_HILT_JUMP:
            self.own_cand = None
            return own
        self.own_cand = own
        return p                                         # hold the last good blade one reading

    def _feed(self, t, r):
        dt = (t - self.prev_t) if self.prev_t is not None else None
        ok_dt = dt is not None and 0 < dt < 0.3
        dead = r["death"] >= DEATH_NCC or t < self.dead_until
        own = None if dead else self._own_filter(t, r.get("own"))
        if dead:
            self.blades.clear()
            tracked = []
        else:
            found = [dict(e, hilt=e.get("hilt", e["p1"]), tip=e.get("tip", e["p2"]))
                     for e in (r.get("enemies") or [])]
            tracked = [enemy_dict(tr, own) for tr in self.blades.update(t, found, r.get("names"))]
        # the enemy blade that matters most: the one nearest your blade (the duel you're in),
        # else the steadiest one
        en = min(tracked, key=lambda e: (e["gap"] if e["gap"] is not None else 1.0)
                 - 0.05 * min(e["age"], 1.0) - 0.1 * e["conf"]) if tracked else None
        seen_now = [e for e in tracked if not e["coasting"]]
        # enemies themselves (their name tags), armed or not: a player in the middle of the
        # screen with no sword tracked near them may have it sheathed (iai quick draw)
        status = None if dead else r.get("status")
        if status in self.cnt_status:
            self.cnt_status[status] += 1
        names = [] if dead else list(r.get("names") or [])
        focus = min(names, key=lambda n: abs(n[0] - 0.5)) if names else None
        en2 = self._second_blade(en, tracked, names)
        bare = 0.0
        for nx, ny in names:
            if abs(nx - 0.5) < 1 / 6 and not any(BladeTracks.near_tag(e, [(nx, ny)]) for e in tracked):
                bare = 1.0
                break
        own_turn = tip_v = en_turn = en_v = 0.0
        # divide by the time since your blade was last SEEN: after a missed reading `dt` is one interval
        # while the blade moved over two, which doubled both speeds (audit 11 Dec, V1)
        own_dt = (t - self.prev_own_t) if self.prev_own_t is not None else None
        if own and self.prev_own and ok_dt and own_dt is not None and 0 < own_dt < 0.3:
            own_turn = abs(ang_diff(own["angle"], self.prev_own["angle"], half=True)) / own_dt
            tip_v = math.hypot(own["tip"][0] - self.prev_own["tip"][0],
                               own["tip"][1] - self.prev_own["tip"][1]) / own_dt
            if own_turn > 40 or tip_v > 8:
                own_turn = tip_v = 0.0
        if en and self.prev_en and ok_dt and en.get("id") == self.prev_en.get("id"):
            en_turn = abs(ang_diff(en["angle"], self.prev_en["angle"], half=True)) / dt
            # speed of the blade's middle, from the tracker's smoothed velocities
            en_v = math.hypot((en["v_tip"][0] + en["v_hilt"][0]) / 2, (en["v_tip"][1] + en["v_hilt"][1]) / 2)
            if en_turn > 25 or en_v > 6:
                en_turn = en_v = 0.0
        self.ema_turn = 0.6 * self.ema_turn + 0.4 * own_turn
        if en:
            self.en_track.append((t, en["x"], en["y"], en["angle"]))

        # red flash -> start of a death, or (if no death follows) a hit taken
        if r["hit"] > 0.25 and not self.flash_on:
            self.flash_on, self.flash_t = True, t
        elif r["hit"] < 0.1:
            self.flash_on = False
        # death screen: buttons seen in 2 readings in a row
        landed_now = death_now = 0.0
        self.death_run = self.death_run + 1 if r["death"] >= DEATH_NCC else 0
        if self.death_run == 2 and t >= self.dead_until:
            start = self.flash_t if (self.flash_t is not None and 0 <= t - self.flash_t < 3.0) else t
            self._event(start, "death", "you died")
            self.flash_t = None
            self.dead_until = t + 4.0
            death_now = 1.0
        if self.flash_t is not None and t - self.flash_t > 3.0 and t >= self.dead_until:
            self._event(self.flash_t, "hit", "you took a hit")
            self.flash_t = None
        # kill feed: new gold "+XP" lines = hits you landed. Each line is tracked by its
        # height on screen (lines drift slowly upward; new ones appear at the bottom), so a
        # line that flickers out for a moment is not counted again when it comes back.
        lines = r.get("feed", [])
        self.feed_tracks = [(y, ts) for y, ts in self.feed_tracks if t - ts < 0.8]
        used = set()
        for ln in sorted(lines, key=lambda x: x["y"]):
            hit, best = None, 9.0
            for j, (y, ts) in enumerate(self.feed_tracks):
                if j in used:
                    continue
                # lines scroll up at up to ~0.12 screen heights a second
                dy = ln["y"] - y
                if -max(0.02, 0.15 * (t - ts)) <= dy <= 0.012 and abs(dy) < best:
                    hit, best = j, abs(dy)
            if hit is not None:
                self.feed_tracks[hit] = (ln["y"], t)
                used.add(hit)
                continue
            self.feed_tracks.append((ln["y"], t))
            used.add(len(self.feed_tracks) - 1)
            if dead or len(self.feed_tracks) > 8:
                continue
            g = ln.get("glyphs", 0)                       # "+8XP" 4, "+25XP" 5, "+100XP" 6
            kind = "wound" if g <= 4 else ("sever" if g == 5 else "kill")
            self._event(t, kind, {"wound": "wounded them (+8 XP)", "sever": "severed a limb (2-digit XP)",
                                  "kill": "killed them (3-digit XP)"}[kind])
            landed_now = max(landed_now, {"wound": 0.4, "sever": 0.7, "kill": 1.0}[kind])
        # clash / parry
        clash = 0.0
        # a far enemy's blade only overlaps yours on screen (it's behind): not a clash
        gaps = [e["gap"] for e in seen_now if e.get("gap") is not None
                and (e.get("near") is None or e["near"] >= CLASH_FAR)]
        near_gap = min(gaps) if gaps and not dead else None
        if own and near_gap is not None and near_gap <= CLASH_DIST \
                and max(own_turn, en_turn) > 3.0 and t - self.clash_t > 0.4:
            self.clash_t = t
            clash = 1.0
            self.events.append((t, "clash", "blades met"))
            self.counts["clash"] += 1
        for i, (et, kind, _) in enumerate(list(self.events)):
            if kind == "clash" and 0.35 < t - et < 0.6:
                if self.flash_t is None and not any(k in ("hit", "death") and 0 <= tt - et < 0.6
                                                    for tt, k, _ in self.events):
                    self.events[i] = (et, "parry_done", "parried")
                    self._event(et, "parry", "parried")
        # arrows: keep those that were also there last reading
        arrows = [] if dead else r["threats"]
        conf = [a for a in arrows if any(math.hypot(a["x"] - p["x"], a["y"] - p["y"]) < 0.04
                                         for p in self.prev_arrows)]
        self.prev_arrows = arrows

        self.n += 1
        a = self.acc
        # positions: keep the LATEST reading of the tick. Averaging over a 0.25 s tick put
        # the blade where it never was during a fast swing (checked against screenshots).
        if own:
            self.cnt_own += 1
            a[VI["own_tip_x"]], a[VI["own_tip_y"]] = own["tip"]
            a[VI["own_hilt_x"]], a[VI["own_hilt_y"]] = own["hilt"]
            a[VI["own_sin"]], a[VI["own_cos"]] = math.sin(own["angle"]), math.cos(own["angle"])
            self.turn_sum += own_turn
        if en:
            self.cnt_en += 1
            a[VI["en_x"]], a[VI["en_y"]] = en["x"], en["y"]
            a[VI["en_sin"]], a[VI["en_cos"]] = math.sin(2 * en["angle"]), math.cos(2 * en["angle"])
            a[VI["en_tip_x"]], a[VI["en_tip_y"]] = en["tip"]
            a[VI["en_hilt_x"]], a[VI["en_hilt_y"]] = en["hilt"]
            a[VI["en_tip_vx"]], a[VI["en_tip_vy"]] = en["v_tip"]
            a[VI["en_track_age"]] = min(en["age"], 10.0)
            if en.get("near") is not None:
                a[VI["en_near"]] = en["near"]
            if en.get("gap") is not None:
                self.gap_min = min(self.gap_min, en["gap"])
        if focus is not None:
            a[VI["tag_x"]], a[VI["tag_y"]] = focus
        if en2 is not None:
            self.cnt_en2 += 1
            a[VI["en2_x"]], a[VI["en2_y"]] = en2["x"], en2["y"]
            a[VI["en2_sin"]], a[VI["en2_cos"]] = math.sin(2 * en2["angle"]), math.cos(2 * en2["angle"])
        pk = self.peaks
        for key, val in (("own_turn_peak", own_turn), ("own_tip_speed", tip_v),
                         ("en_turn_peak", en_turn), ("en_speed_peak", en_v), ("hit", r["hit"]),
                         ("clash", clash), ("thr_count", len(conf)), ("death", death_now),
                         ("landed", landed_now), ("en_count", len(seen_now)),
                         ("tag_count", min(1.0, len(names) / 6.0)), ("tag_bare", bare)):
            pk[key] = max(pk[key], val)
        for th in conf:
            s = int(((th["angle"] + math.pi / 8) % (2 * math.pi)) // (math.pi / 4))
            self.thr[s] = max(self.thr[s], th["close"])
        self.latest = {"own": own, "enemy": en, "enemies": tracked, "threats": conf, "hit": r["hit"],
                       "own_turn": own_turn, "own_turn_smooth": self.ema_turn,
                       "en_turn": en_turn, "dead": dead, "t": t, "names": r.get("names", []),
                       "tag_bare": bare, "status": status}
        if self.per_frame:
            self.frame_row = self._frame_row(own, en, en2, focus, seen_now, names, bare, status, own_turn,
                                             tip_v, en_turn, en_v, r["hit"], clash, conf, death_now, landed_now)
        self.prev_own = own or (self.prev_own if ok_dt else None)
        self.prev_own_t = t if own else (self.prev_own_t if self.prev_own is not None else None)
        self.prev_en = en
        self.prev_t = t

    @staticmethod
    def _frame_row(own, en, en2, focus, seen_now, names, bare, status, own_turn, tip_v, en_turn, en_v,
                   hit, clash, conf, death_now, landed_now):
        """one VIS_DIM row for this reading alone: the same columns as snapshot(), as if the
        tick held just this reading (seen = 0/1, peaks = this reading's values)"""
        a = np.zeros(VIS_DIM, np.float32)
        if own:
            a[VI["own_seen"]] = 1.0
            a[VI["own_tip_x"]], a[VI["own_tip_y"]] = own["tip"]
            a[VI["own_hilt_x"]], a[VI["own_hilt_y"]] = own["hilt"]
            a[VI["own_sin"]], a[VI["own_cos"]] = math.sin(own["angle"]), math.cos(own["angle"])
            a[VI["own_turn_mean"]] = own_turn
        gap = 1.0
        if en:
            a[VI["en_seen"]] = 1.0
            a[VI["en_x"]], a[VI["en_y"]] = en["x"], en["y"]
            a[VI["en_sin"]], a[VI["en_cos"]] = math.sin(2 * en["angle"]), math.cos(2 * en["angle"])
            a[VI["en_tip_x"]], a[VI["en_tip_y"]] = en["tip"]
            a[VI["en_hilt_x"]], a[VI["en_hilt_y"]] = en["hilt"]
            a[VI["en_tip_vx"]], a[VI["en_tip_vy"]] = en["v_tip"]
            a[VI["en_track_age"]] = min(en["age"], 10.0)
            if en.get("near") is not None:
                a[VI["en_near"]] = en["near"]
            if en.get("gap") is not None:
                gap = min(gap, en["gap"])
        a[VI["blade_gap"]] = gap
        if focus is not None:
            a[VI["tag_x"]], a[VI["tag_y"]] = focus
        if en2 is not None:
            a[VI["en2_seen"]] = 1.0
            a[VI["en2_x"]], a[VI["en2_y"]] = en2["x"], en2["y"]
            a[VI["en2_sin"]], a[VI["en2_cos"]] = math.sin(2 * en2["angle"]), math.cos(2 * en2["angle"])
        a[VI["own_turn_peak"]], a[VI["own_tip_speed"]] = own_turn, tip_v
        a[VI["en_turn_peak"]], a[VI["en_speed_peak"]] = en_turn, en_v
        a[VI["hit"]], a[VI["clash"]], a[VI["death"]], a[VI["landed"]] = hit, clash, death_now, landed_now
        a[VI["thr_count"]] = len(conf)
        a[VI["en_count"]] = len(seen_now)
        a[VI["tag_count"]] = min(1.0, len(names) / 6.0)
        a[VI["tag_bare"]] = bare
        for th in conf:
            s = VI["thr_0"] + int(((th["angle"] + math.pi / 8) % (2 * math.pi)) // (math.pi / 4))
            a[s] = max(a[s], th["close"])
        a[VI["thr_max"]] = a[VI["thr_0"]:VI["thr_7"] + 1].max()
        if status in STATUS_NAMES.values():
            a[VI[status]] = 1.0
        a[VI["tags_known"]] = 1.0
        return a

    def snapshot(self):
        with self.lock:
            a = self.acc.copy()
            if self.cnt_own:
                a[VI["own_turn_mean"]] = self.turn_sum / self.cnt_own
            n = max(self.n, 1)
            a[VI["own_seen"]] = self.cnt_own / n
            a[VI["en_seen"]] = self.cnt_en / n
            a[VI["en2_seen"]] = self.cnt_en2 / n
            for c, k in self.cnt_status.items():
                a[VI[c]] = k / n
            for k, v in self.peaks.items():
                a[VI[k]] = v
            a[VI["blade_gap"]] = self.gap_min
            a[VI["thr_0"]:VI["thr_7"] + 1] = self.thr
            a[VI["thr_max"]] = self.thr.max()
            a[VI["tags_known"]] = 1.0
            self._reset()
        return a

    def current(self):
        with self.lock:
            return dict(self.latest)

    def enemy_prediction(self, ahead=0.2, learned=None):
        """Where the main enemy blade will be `ahead` seconds from now, from its tracked
        hilt / tip velocities. learned: optional (tip_x, tip_y) the sword model predicts for
        the next tick; blended in when given (it knows this player's swing patterns).
        -> (mid x, mid y, angle, speed, tip x, tip y) or None"""
        with self.lock:
            en = self.latest.get("enemy")
        if not en or en.get("age", 0) < 0.1:
            return None
        (hx, hy), (tx, ty) = en["hilt"], en["tip"]
        vh = (en["v_hilt"][0] * PRED_VEL, en["v_hilt"][1] * PRED_VEL)
        vt = (en["v_tip"][0] * PRED_VEL, en["v_tip"][1] * PRED_VEL)
        ph = (hx + vh[0] * ahead, hy + vh[1] * ahead)
        pt = (tx + vt[0] * ahead, ty + vt[1] * ahead)
        if learned is not None:
            pt = (0.5 * pt[0] + 0.5 * learned[0], 0.5 * pt[1] + 0.5 * learned[1])
        rv_h, rv_t = en["v_hilt"], en["v_tip"]              # the measured (undamped) speed
        speed = math.hypot((rv_h[0] + rv_t[0]) / 2, (rv_h[1] + rv_t[1]) / 2)
        return ((ph[0] + pt[0]) / 2, (ph[1] + pt[1]) / 2, math.atan2(pt[1] - ph[1], pt[0] - ph[0]),
                speed, pt[0], pt[1])


def parry_point(cur, pred=None):
    """Where to put the cursor to block the enemy blade (fractions of the game area): on the
    blade's strong half where it WILL be (pred from enemy_prediction), pulled a little toward
    you so your blade meets it on the way in."""
    en = cur.get("enemy")
    if not en:
        return None
    if pred is not None:
        mx, my, _, _, ptx, pty = pred
        x, y = mx + 0.2 * (ptx - mx), my + 0.2 * (pty - my)   # between middle and tip
    else:
        x, y = en["x"], en["y"]
    return (x + (0.5 - x) * 0.15, y + (0.85 - y) * 0.15)


def threat_text(row):
    thr = row[VI["thr_0"]:VI["thr_7"] + 1]
    if thr.max() < 0.05:
        return ""
    order = np.argsort(thr)[::-1]
    parts = [f"{SECTOR_NAMES[i]} ({'close' if thr[i] > 0.6 else 'near' if thr[i] > 0.3 else 'far'})"
             for i in order if thr[i] > 0.05][:3]
    return "enemies locked on from: " + ", ".join(parts)


def swing_ticks(vis):
    """Tick indices where a sword swing starts (blade turn speed rises past SWING_TURN)."""
    v = np.asarray(vis)
    if v.ndim != 2 or v.shape[1] != VIS_DIM:
        return []
    fast = (v[:, VI["own_turn_peak"]] > SWING_TURN) & (v[:, VI["own_seen"]] > 0.2)
    return [i for i in range(len(fast)) if fast[i] and (i == 0 or not fast[i - 1])]


# --------------------------------------------------------------------------- live
# Session video: H.264 through ffmpeg (pip install imageio-ffmpeg) on the first encoder that
# works here: NVIDIA NVENC, AMD AMF (laptop Radeon / Ryzen graphics), Intel QSV, then x264 on the
# CPU; OpenCV's mp4v if ffmpeg is missing. VIDEO_CQ = quality (lower = better and bigger).
# Measured 26/11 re-encoding the mp4v footage (BladeNet finding the same swords, of 105):
# mp4v 32 MB/min 70; NVENC cq22 25 MB/min 68, cq30 8 MB/min 56. Fragmented MP4: a crash
# still leaves a readable video (mp4v's index is only written at the end).
VIDEO_CQ = 22
# Encoders tried in this order (the first that works is used). The coach's light GPU mode
# (--gpu light, its default) puts libx264 first and leaves NVENC out, so the NVIDIA card only
# renders Roblox and runs BladeNet. 30/11: two hard freezes with the new 617.42 driver while
# Roblox, BladeNet, the depth helper and NVENC all shared the card.
VIDEO_ENCODERS = ("h264_nvenc", "h264_amf", "h264_qsv", "libx264")
# libx264 threads (0 = ffmpeg's choice). Measured 30/11 on 30 s of 960x518 session video:
# 2 threads ~4.7 s CPU per 30 s (~16% of one core), 15x faster than real time.
X264_THREADS = 0
_ENCODER = "unprobed"


def _encoder_args(name, cq):
    return {"h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(cq),
                           "-b:v", "0", "-spatial-aq", "1", "-aq-strength", "10"],
            "h264_amf": ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", str(cq),
                         "-qp_p", str(cq + 2)],
            "h264_qsv": ["-c:v", "h264_qsv", "-global_quality", str(cq)],
            "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(max(0, cq - 2))]
            + (["-threads", str(X264_THREADS)] if X264_THREADS else [])}[name]


def video_encoder():
    """(ffmpeg path, encoder name) of the first H.264 encoder that works on this PC, or None"""
    global _ENCODER
    if _ENCODER != "unprobed":
        return _ENCODER
    _ENCODER = None
    try:
        import subprocess
        import tempfile
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        test = np.zeros((144, 256, 3), np.uint8)
        for name in VIDEO_ENCODERS:
            out = pathlib.Path(tempfile.gettempdir()) / f"akayuki_enc_{name}.mp4"
            try:
                r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                                    "-pix_fmt", "bgr24", "-s", "256x144", "-r", "30", "-i", "-",
                                    *_encoder_args(name, VIDEO_CQ), "-pix_fmt", "yuv420p", str(out)],
                                   input=test.tobytes() * 5, capture_output=True, timeout=20,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                ok = r.returncode == 0 and out.exists() and out.stat().st_size > 200
            except Exception:
                ok = False
            try:
                out.unlink()
            except Exception:
                pass
            if ok:
                _ENCODER = (ff, name)
                break
    except Exception:
        _ENCODER = None
    return _ENCODER


class VideoRecorder:
    """Saves the game area as a small MP4 while the coach records (frames are shrunk on the
    vision thread, encoded on this one) plus the exact time of every frame, so a session can
    be read again later with a better vision (akayuki_reread.py)."""

    def __init__(self, path, width=960, fps=30, max_queue=8):   # 8 full-size frames ~110 MB at most
        self.path = pathlib.Path(path)
        self.width, self.fps = width, fps
        self.size = None                 # (w, h) of every written frame, fixed by the first one
        self.q = deque()
        self.max_queue = max_queue
        self.times = []
        self.dropped = 0
        self.frames = 0
        self.error = None
        self.ok = _cv2 is not None
        if not self.ok:
            self.error = "OpenCV missing (pip install opencv-python-headless)"
            return
        self.halt = threading.Event()
        self.wake = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.writer = None
        self.proc = None                  # ffmpeg (H.264), or OpenCV's writer (mp4v)
        self.codec = "starting"
        self.thread.start()

    def _open(self, w, h):
        """ffmpeg with the best H.264 encoder here; OpenCV mp4v if that isn't possible"""
        import subprocess
        self.path.parent.mkdir(parents=True, exist_ok=True)
        enc = video_encoder()
        if enc is not None:
            ff, name = enc
            try:
                self.proc = subprocess.Popen(
                    [ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", *_encoder_args(name, VIDEO_CQ),
                     "-pix_fmt", "yuv420p", "-movflags", "+frag_keyframe+empty_moov", "-g", str(2 * int(self.fps)),
                     str(self.path)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.codec = name
                return
            except Exception:
                self.proc = None
        self.writer = _cv2.VideoWriter(str(self.path), _cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not self.writer.isOpened():
            raise RuntimeError("could not open the video writer")
        self.codec = "mp4v"

    def add(self, t, bgr):
        """t: perf_counter time of the frame; bgr: uint8 [H, W, >=3] in B, G, R order. The
        frame is only queued here (the grabber hands out a new array per frame, so it's safe):
        shrinking it took ~5 ms of every reading on the vision thread, now the encoder does it."""
        if not self.ok:
            return
        if len(self.q) >= self.max_queue:      # encoder can't keep up: drop, never block the vision
            self.dropped += 1
            return
        self.q.append((t, bgr))
        self.wake.set()

    def _shrink(self, bgr):
        h, w = bgr.shape[:2]
        # every frame at the FIRST frame's size: if the game window changes size mid-session
        # the writer silently drops odd-sized frames, and the saved times would no longer
        # line up with the video (found 25/11)
        if self.size is None:
            self.size = (self.width, max(2, round(self.width * h / w / 2) * 2))
        return _cv2.resize(np.ascontiguousarray(bgr[..., :3]), self.size, interpolation=_cv2.INTER_AREA)

    def _run(self):
        try:
            while not (self.halt.is_set() and not self.q):
                if not self.q:
                    self.wake.wait(0.2)
                    self.wake.clear()
                    continue
                t, f = self.q.popleft()
                f = self._shrink(f)
                if self.writer is None and self.proc is None:
                    self._open(f.shape[1], f.shape[0])
                if self.proc is not None:
                    self.proc.stdin.write(np.ascontiguousarray(f).tobytes())   # (outside Python's lock)
                else:
                    self.writer.write(f)
                self.times.append(t)
                self.frames += 1
                if self.frames % 300 == 0:        # every ~10 s: a crash still leaves usable timings
                    self._save_times()
        except Exception as e:
            self.error = str(e)
            self.ok = False
        finally:
            if self.writer is not None:
                self.writer.release()
            if self.proc is not None:
                try:
                    self.proc.stdin.close()
                    self.proc.wait(timeout=30)
                except Exception:
                    self.proc.kill()

    def _save_times(self):
        tp = self.path.with_suffix(".times.npy")
        tmp = tp.with_name(tp.stem + ".tmp.npy")
        np.save(tmp, np.asarray(self.times, np.float64))
        tmp.replace(tp)
        return tp

    def close(self):
        """finish writing; -> path of the time file, or None"""
        if not hasattr(self, "thread"):
            return None
        self.halt.set()
        self.wake.set()
        self.thread.join(timeout=30)
        if not self.times:
            return None
        return self._save_times()


class VisionTrack(threading.Thread):
    """Reads frames from a ScreenSource ~20 times a second and keeps a Tracker up to date."""

    def __init__(self, monitor=1, hz=30, source=None, collect_dir=None, collect_every=4.0,
                 collect_max=1500, video_path=None, video_width=960, stage_timer=None, recorder=None):
        super().__init__(daemon=True)
        # per-stage times (read / track / loop), printed once a second; off unless asked for
        # (stage_timer=True or AKAYUKI_STAGE_TIMER=1). See akayuki_timing.py and bench/.
        if stage_timer is None:
            import os
            stage_timer = os.environ.get("AKAYUKI_STAGE_TIMER", "") not in ("", "0")
        self.timer = None
        if stage_timer:
            import akayuki_timing
            self.timer = akayuki_timing.StageTimer(("read", "track", "loop"))
        self.hz = hz                      # 30 readings/s, steady (tracking fills short gaps)
        # the session's footage, so readings can be redone when the vision improves
        self.video = VideoRecorder(video_path, video_width, hz) if video_path else None
        # every few seconds, save a frame that shows enemies, for labelling blades later
        self.collect_dir = pathlib.Path(collect_dir) if collect_dir else None
        self.collect_every, self.collect_max = collect_every, collect_max
        self.collected = 0
        self._last_collect = 0.0
        self._collect_n = None
        self._prev_arr = self._prev_t = None
        self.own_source = source is None
        self.source = source or ScreenSource(monitor)
        self.halt = threading.Event()
        self.reader = FrameReader()
        self.track = Tracker()
        # recorder v2 (akayuki_recorder.Recorder, coach --rec-v2): one on_reading() call per
        # reading, with that reading's own VIS_DIM row. None = off (nothing changes).
        self.recorder = recorder
        self.track.per_frame = recorder is not None
        # a blade may go unseen for ~2 readings before its track ends, however slow the rate
        self.track.blades.coast = max(TRACK_COAST, 2.0 / hz)
        # the full depth model, asked only in confusing moments (desktop NVIDIA GPU only)
        self.helper = None
        if DEPTH_HELPER and self.reader.range is not None:
            try:
                import akayuki_depthhelp as DH
                if DH.available():
                    self.helper = DH.DepthHelper().start()
            except Exception:
                self.helper = None
        self.error = None
        self.fps = 0.0
        self.rect = None

    def run(self):
        try:
            if self.own_source:
                self.source.start()
            seq, n, t0 = 0, 0, time.perf_counter()
            period = 1.0 / self.hz
            # Fixed deadlines, not "sleep what's left": Windows rounds short sleeps up to its
            # ~15.6 ms timer tick, which held 30/s down to ~24/s and 12/s to ~10.7/s (measured
            # 25/11). With deadlines an oversleep is made up on the next reading.
            nxt = time.perf_counter()
            while not self.halt.is_set():
                nxt += period
                s2, t, arr, rect = self.source.wait_new(seq)
                if arr is None or s2 == seq:      # no new frame: never read the same one again (audit V2)
                    if self.source.error:
                        raise self.source.error
                    if not self.source.is_alive():
                        raise RuntimeError("the screen grabber stopped")
                    continue
                seq = s2
                self.rect = rect
                tm = self.timer
                if tm is not None:
                    c0 = time.perf_counter()
                res = self.reader.read(arr[..., 2::-1], bgra=arr if arr.flags.c_contiguous else None, t=t)
                if tm is not None:
                    c1 = time.perf_counter()
                self.track.feed(t, res)
                if tm is not None:
                    c2 = time.perf_counter()
                rec = self.recorder
                if rec is not None:
                    rec.on_reading(t, arr, res, self.track.frame_row, self.track.latest)
                    if tm is not None:
                        c3 = time.perf_counter()
                        tm.add("record", (c3 - c2) * 1e3)
                if self.helper is not None:
                    self._ask_helper(t)
                if self.video is not None:
                    self.video.add(t, arr)
                if self.collect_dir is not None and t - self._last_collect >= self.collect_every \
                        and res["names"] and res["death"] < DEATH_NCC:
                    self._last_collect = t
                    prev = self._prev_arr if self._prev_t is not None and \
                        0 < t - self._prev_t <= MOTION_MAX_GAP else None
                    self._collect(arr, prev)
                self._prev_arr, self._prev_t = arr, t     # the grabber hands out a new array per frame
                if tm is not None:
                    tm.add("read", (c1 - c0) * 1e3)
                    tm.add("track", (c2 - c1) * 1e3)
                    tm.add("loop", (time.perf_counter() - c0) * 1e3)
                    tm.maybe_print()
                n += 1
                now = time.perf_counter()
                if now - t0 > 2:
                    self.fps, n, t0 = n / (now - t0), 0, now
                d = nxt - time.perf_counter()
                if d > 0:
                    self.halt.wait(d)
                elif d < -period:
                    nxt = time.perf_counter()     # fell well behind (slow frame): start again from now
        except Exception as e:
            self.error = e

    def _ask_helper(self, t):
        """hand the depth helper's answers to the tracker; ask it again if this moment is confusing"""
        import akayuki_depthhelp as DH
        import akayuki_depth as D
        for _, ids, near, _ in self.helper.poll():
            self.track.depth_answer(ids, near)
        if self.reader._small is None:
            return
        trig = DH.triggers(self.track.current(), D.NEAR_CUTS)
        if trig is not None:
            reason, segs, ids = trig
            self.helper.ask(t, self.reader._small, segs, ids, reason)

    def _collect(self, arr, prev=None):
        """Save one game-area frame (960 wide JPEG) for the blade labeller, plus its motion map
        (motion/<name>.png: the change since the previous reading) when that frame is given."""
        try:
            self.collect_dir.mkdir(exist_ok=True)
            if self._collect_n is None:
                self._collect_n = len(list(self.collect_dir.glob("*.jpg")))
            if self._collect_n >= self.collect_max:
                return
            size = (960, max(1, round(960 * arr.shape[0] / arr.shape[1])))
            im = Image.fromarray(np.ascontiguousarray(arr[..., 2::-1]))
            im = im.resize(size, Image.BILINEAR)
            name = time.strftime("live_%Y%m%d_%H%M%S") + f"_{int(time.time() * 10) % 10}.jpg"
            im.save(self.collect_dir / name, quality=90)
            if prev is not None and prev.shape == arr.shape:
                import akayuki_bladenet as B
                before = Image.fromarray(np.ascontiguousarray(prev[..., 2::-1])).resize(size, Image.BILINEAR)
                mdir = self.collect_dir / "motion"
                mdir.mkdir(exist_ok=True)
                mim = Image.fromarray(B.motion_np(np.asarray(im), np.asarray(before)))
                mw = B.MOTION_SAVE_W                  # saved smaller: training reads it at 384 wide
                mim.resize((mw, max(1, round(mw * mim.height / mim.width))), Image.BILINEAR).save(
                    mdir / (name[:-4] + ".png"), optimize=True)
            self._collect_n += 1
            self.collected += 1
        except Exception:
            pass

    def snapshot(self):
        return self.track.snapshot()

    def current(self):
        return self.track.current()

    def take_events(self):
        return self.track.take_events()

    def stop(self):
        self.halt.set()
        if self.own_source:
            self.source.stop()
        if self.helper is not None:
            self.helper.stop()

    def close_video(self):
        """after stop(): finish the session video. -> (video path, times path) or None"""
        if self.video is None:
            return None
        self.join(timeout=2)
        tp = self.video.close()
        return (self.video.path, tp) if tp else None


# --------------------------------------------------------------------------- offline
def annotate(frame, r):
    im = Image.fromarray(np.ascontiguousarray(frame)).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    own, en = r.get("own"), r.get("enemy")
    if own:
        h, t = own["hilt"], own["tip"]
        d.line([h[0] * W, h[1] * H, t[0] * W, t[1] * H], fill=(0, 255, 0), width=3)
        d.ellipse([t[0] * W - 6, t[1] * H - 6, t[0] * W + 6, t[1] * H + 6], outline=(0, 255, 0), width=2)
    for e in (r.get("enemies") or ([en] if en else [])):
        d.line([e["p1"][0] * W, e["p1"][1] * H, e["p2"][0] * W, e["p2"][1] * H],
               fill=(255, 0, 255), width=3)
        if "tip" in e:
            tx, ty = e["tip"]
            d.ellipse([tx * W - 5, ty * H - 5, tx * W + 5, ty * H + 5], fill=(255, 230, 0))
    for nx, ny in r.get("names", []):
        d.rectangle([nx * W - 30, ny * H - 4, nx * W + 30, ny * H + 10], outline=(0, 160, 255), width=1)
    for th in r["threats"]:
        x, y = th["x"] * W, th["y"] * H
        d.rectangle([x - 14, y - 14, x + 14, y + 14], outline=(255, 255, 0), width=3)
    for ln in r.get("feed", []):
        d.rectangle([0.93 * W - ln["w"] * W, ln["y"] * H - 6, 0.995 * W, ln["y"] * H + 6],
                    outline=(255, 200, 0), width=2)
    tag = []
    if r["death"] >= DEATH_NCC:
        tag.append(f"DEATH {r['death']:.2f}")
    if r["hit"] > 0.25:
        tag.append(f"RED FLASH {r['hit']:.2f}")
    d.text((8, 8), "  ".join(tag) or "-", fill=(255, 60, 60))
    return im


def run_calib(folder):
    """Check every image in assets/calib/ against its expected.json; sheet goes to debug/."""
    folder = pathlib.Path(folder)
    exp_p = folder / "expected.json"
    exp = json.loads(exp_p.read_text()) if exp_p.exists() else {}
    fr = FrameReader()
    tiles, fails = [], 0
    for p in sorted(folder.glob("*.png")):
        if p.name.startswith("_"):
            continue
        a = np.asarray(Image.open(p).convert("RGB"))
        r = fr.read(a)
        got = {"blade": r["own"] is not None, "death": r["death"] >= DEATH_NCC,
               "arrows": len(r["threats"]), "feed": len(r["feed"])}
        want = exp.get(p.stem, {})
        bad = [f"{k}: got {got.get(k)} want {v}" for k, v in want.items()
               if not k.startswith("_") and got.get(k) != v]          # "_note" etc. are comments
        fails += bool(bad)
        print(f"{'FAIL' if bad else 'ok  '} {p.stem:22s} blade={got['blade']!s:5} death={got['death']!s:5} "
              f"arrows={got['arrows']} feed={got['feed']} enemy={'yes' if r['enemy'] else 'no'}"
              + (f"   <- {'; '.join(bad)}" if bad else ""))
        im = annotate(a, r).resize((480, 270))
        ImageDraw.Draw(im).text((8, 255), p.stem, fill=(255, 255, 0))
        tiles.append(im)
    if tiles:
        cols = 4
        sheet = Image.new("RGB", (cols * 480, ((len(tiles) + cols - 1) // cols) * 270))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 480, (i // cols) * 270))
        out = P.debug_file("calib_sheet.png")          # generated: kept out of assets/calib
        sheet.save(out)
        print(f"\n{len(tiles) - fails}/{len(tiles)} images as expected. Annotated: {out}")
    return fails


def analyse_video(path, sheet=False, step=2):
    try:
        import cv2
    except ImportError:
        print("Reading video files needs OpenCV:  pip install opencv-python-headless")
        return None
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    reader, tr = FrameReader(), Tracker()
    rows, i, k, t_wall = [], 0, 0, time.perf_counter()
    st = {"frames": 0, "own": 0, "enemy": 0, "thr": 0}
    out_dir = P.DEBUG / "vision_check"
    tick_every = max(1, int(round(0.25 * fps / step)))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step:
            i += 1
            continue
        rgb = f[..., ::-1]
        r = reader.read(rgb)
        tr.feed(i / fps, r)
        c = tr.current()
        st["frames"] += 1
        st["own"] += c.get("own") is not None
        st["enemy"] += c.get("enemy") is not None
        st["thr"] += bool(c.get("threats"))
        k += 1
        if k % tick_every == 0:
            rows.append(tr.snapshot())
        if sheet and i % 30 == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            annotate(rgb, r).resize((960, 540)).save(out_dir / f"v{i:05d}.jpg", quality=80)
        i += 1
    el = time.perf_counter() - t_wall
    n = max(st["frames"], 1)
    print(f"{st['frames']} frames in {el:.1f}s ({st['frames'] / max(el, 1e-6):.0f} fps on {DEV})")
    print(f"  blade {st['own'] / n * 100:.0f}%  enemy steel {st['enemy'] / n * 100:.0f}%  "
          f"arrows {st['thr'] / n * 100:.0f}%")
    print("  events: " + ", ".join(f"{k} {v}" for k, v in tr.counts.items()))
    return np.stack(rows) if rows else np.zeros((0, VIS_DIM), np.float32)


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI vision: what the coach sees")
    ap.add_argument("--calib", nargs="?", const=str(P.CALIB),
                    help="check the calibration images (default folder: assets/calib/)")
    ap.add_argument("--video", help="analyse a recorded clip (needs opencv-python-headless)")
    ap.add_argument("--sheet", action="store_true", help="save annotated frames to debug/vision_check/")
    ap.add_argument("--image", help="analyse one screenshot and save vision_image.png")
    ap.add_argument("--live", action="store_true", help="10 s of live readings")
    ap.add_argument("--monitor", type=int, default=1)
    a = ap.parse_args()
    P.dpi_aware()  # screen/overlay coordinates = real pixels at any display scale
    if a.calib:
        sys.exit(1 if run_calib(a.calib) else 0)
    elif a.video:
        analyse_video(a.video, a.sheet)
    elif a.image:
        fr = np.asarray(Image.open(a.image).convert("RGB"))
        r = FrameReader().read(fr)
        print({k: v for k, v in r.items() if k not in ("w", "h")})
        annotate(fr, r).save(P.debug_file("vision_image.png"))
        print(f"Saved {P.debug_file('vision_image.png')}")
    elif a.live:
        v = VisionTrack(a.monitor)
        v.start()
        print("Switch to Roblox and fight for 10 seconds...")
        time.sleep(1.5)
        print(f"capture: {v.source.backend}" + (f"  ({v.source.note})" if v.source.note else ""))
        for _ in range(20):
            time.sleep(0.5)
            c = v.current()
            rect = v.rect or {}
            print(f"  grab {v.source.fps:4.0f}/s  vision {v.fps:4.1f}/s  area "
                  f"{rect.get('width', '?')}x{rect.get('height', '?')} | "
                  f"blade {'yes' if c.get('own') else 'no '} turn {c.get('own_turn', 0):5.1f} | "
                  f"enemy {'yes' if c.get('enemy') else 'no '} | arrows {len(c.get('threats', []))} | "
                  f"dead {c.get('dead', False)}", flush=True)
        print("events: " + ", ".join(f"{k} {n}" for k, n in v.track.counts.items()))
        v.stop()
        if v.error:
            print(f"error: {v.error}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
