#!/usr/bin/env python3
"""
AKAYUKI recorder v2 (design 8.1, Prompt 5, tasks 5a-5c). Records every vision reading as numbers
and images only around attacks. Coach mode only: it reads the screen, the keyboard state and the
raw mouse counts, and sends nothing to the game.

    python tools/akayuki_coach.py --rec-v2 --control-mode free        (or lock-on)

One folder per session, next to the coach's own files (which don't change: the .npz in
data/sessions/ and the video in data/video/ keep working, the re-read loop needs the video):

    data/sessions/<YYYYMMDD>_<n>/
      states.npz      one row per vision reading (~30/s):
                        t_ms      int32  ms since the first reading (t0_pc = its perf_counter time,
                                         the clock the session video's .times.npy uses)
                        vis       float16 [N, VIS_DIM]  this reading's vision row (VIS_COLS)
                        keys      uint8  [N, 2]  packed bits of KEY_NAMES (np.unpackbits(.., axis=1)[:, :K])
                        mouse     int32  [N, 2]  raw mouse counts dx, dy since the previous reading (WM_INPUT)
                        intervention uint8 [N]  1 = you had control while the bot ran (always 0 in coach mode)
                        ev_t_ms, ev_kind   coach events (hit, death, parry, wound, sever, kill, manual marks)
      clips/clips_NNN.tar   attack clips: clip_XXXXXX/<frame index>.jpg (96x96 JPEG q90 enemy crops)
                            + clip_XXXXXX.json (frame indices, crop boxes, trigger, contacts)
                            (pack "zip", the default since 5 Dec: each clip's JPEGs are ONE tar member,
                             clip_XXXXXX.zip, stored uncompressed; read any shard with iter_clip_shard())
                            (--clip-crop steady / --clip-rate capture: other crop / frame rate, see
                             CLIP_CROPS / CLIP_RATES below and docs/recorder_v2.md "Clip modes")
      clips/index.json
      hard_frames/hard_<frame index>.jpg (+ .json)   full frames BladeNet was unsure about
      meta.json       game version, control mode, settings, sensitivity, px_per_count, aim-dot
                      profile, model versions, capture rate (assets/recorder_profile.json + flags)

Check a recording with:  python tools/akayuki_reccheck.py data/sessions/<folder>
"""
import datetime
import math
import hashlib
import io
import json
import os
import pathlib
import platform
import queue
import sys
import tarfile
import threading
import zipfile
import time
from collections import deque

import numpy as np

import akayuki_paths as P

try:
    import cv2
except Exception:          # the coach runs without OpenCV too; then no clips / hard frames
    cv2 = None

RECORDER_VERSION = 2
PROFILE = P.ASSETS / "recorder_profile.json"
DOT_PROFILE = P.ASSETS / "dot_profile.json"

# keys whose held state is logged each reading (GetAsyncKeyState, physical state). X = calm draw,
# G = bow (starts a 1v1); R and Z are logged so the report can see wipes / unequips (logging only:
# coach mode sends nothing).
KEY_NAMES = ["w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "g", "r", "z",
             "mouse_left", "mouse_right"]
_VK = {"w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, "shift": 0x10, "f": 0x46, "e": 0x45, "x": 0x58,
       "space": 0x20, "q": 0x51, "g": 0x47, "r": 0x52, "z": 0x5A, "mouse_left": 0x01, "mouse_right": 0x02}

# attack clips (8.1): keep the last RING crops in RAM; a windup (or a contact) starts a clip with
# those; it ends POST readings after the last contact, or NO_CONTACT_S after the last windup sign
CLIP_RING = 30
CLIP_POST = 15
CLIP_NO_CONTACT_S = 1.0
CLIP_MAX = 240            # readings: a clip never runs longer than this (8 s at 30/s)
CLIP_SIZE = 96            # saved crop: 96x96 (design 8.1, user's choice 2 Dec)
CLIP_WIN = 0.30           # crop window side, as a share of the game-area height (~430 px at 1440p)
CLIP_JPEG_Q = 90
# Optimised Huffman tables (libjpeg's optimize_coding): the SAME pixels after decoding, 12% fewer
# bytes on 96x96 crops, +0.05 ms per crop on the writer thread (bench/storage_bench.py, 5 Dec).
CLIP_JPEG_OPTIMIZE = True
# How a clip's JPEGs go into the tar shard. tar pads every member to 512 bytes plus a 512-byte
# header, ~770 bytes on a ~2.6 KB crop (24% of a shard). "zip": one member per clip, a stored
# (uncompressed) zip of its JPEGs: same bytes, 19% smaller shards; still a tar, so a crash keeps every
# finished clip. "files": one tar member per JPEG (the v2 layout up to 5 Dec). Readers take both.
CLIP_PACKS = ("zip", "files")
SHARD_BYTES = 64 << 20    # a new tar shard every 64 MB
# clip modes (Prompt 6 follow-up, 5 Dec). Defaults = the measured v2 behaviour; the others are
# switches (--clip-crop / --clip-rate on the coach and the bench) until measured live.
#   crop "main":   centre on the main enemy blade, else the name tag nearest the middle, else the last box
#   crop "steady": follow ONE opponent (Follower): the locked target in lock-on mode (the camera keeps
#                  it near the middle), else the enemy nearest the last box; jump gate + light smoothing
#   rate "reading": one clip frame per vision reading (~30/s), JPEG name = states row
#   rate "capture": one clip frame per grabbed frame (the ScreenSource rate, 60/s in the coach), cut in
#                  a tap thread; JPEG name = capture frame number, json "rows" / "t_ms" map it to states
#   crop "hold":   (the 5 Dec audit's steady crop) keep the opponent it is on (nearest blade / tag within
#                  FOLLOW_GATE crop sides), hold still HOLD_READINGS readings when they're unseen, switch at
#                  once to a main enemy that swings (turn rate > WINDUP_TURN); bench/audit/sim_clip_follow.py
CLIP_CROPS = ("main", "steady", "hold")
HOLD_READINGS = 15        # crop "hold": readings to hold still before re-picking the main enemy
CLIP_RATES = ("reading", "capture")
FOLLOW_GATE = 0.5         # a candidate further than this x crop side from the followed point is someone else
FOLLOW_HOLD_S = 0.5       # s: keep the box still this long when the followed opponent isn't seen, then re-pick
FOLLOW_ALPHA = 0.6        # smoothing: move this share of the way to the opponent each reading
FOLLOW_SWITCH_N = 1       # readings a new main enemy must be the pick before the crop moves (bench sweep 5 Dec:
                          # 1 keeps the attacker in the crop before every contact; 2 = 93%, 3 = 90%)
CLIP_CAP_MARGIN = 1.5     # rate "capture": the tap keeps a window this much wider (shrunk to 144x144) and the
                          # final 96x96 crop is cut from it once the clip ends, with the box of the reading
                          # nearest in time (the box known at tap time is one reading old)
TAG_BODY_DY = 0.12        # name tag -> body: the tag floats this share of the game height above it
WINDUP_TURN = 6.0         # rad/s enemy blade turn (akayuki_vision.SWING_TURN) = a swing starting
HIT_ON = 0.25             # red-flash strength that starts a "hit" (Tracker uses the same)

# hard frames (8.1): BladeNet only reports blades whose mean mask probability is above its
# threshold (0.5), so the design's "confidence 0.3-0.5" never appears in its output. "Unsure" here
# = an enemy blade with confidence just above the threshold. Measured on the 2-min raw bench clip
# (~0.44 MB per frame), MB per 30 min: 0.50-0.65 every 2 s 211, 0.50-0.58 every 2 s 139,
# 0.50-0.55 every 5 s 59 (chosen by the user, 2 Dec: inside 8.1's 20-60 MB), every 10 s 46.
HARD_BAND = (0.5, 0.55)
HARD_EVERY = 5.0          # s: at most one hard frame every 5 s
HARD_MAX = 400            # per session (full 1440p JPEGs are ~0.5-1 MB)
HARD_JPEG_Q = 90


def _key_reader():
    """-> function returning a list of bools (KEY_NAMES order), or None off Windows"""
    if sys.platform != "win32":
        return None
    import ctypes
    u = ctypes.windll.user32
    gks = u.GetAsyncKeyState
    swap = bool(u.GetSystemMetrics(23))           # swapped mouse buttons: logical left = physical right
    vks = [_VK[k] for k in KEY_NAMES]
    if swap:
        vks = [{1: 2, 2: 1}.get(v, v) for v in vks]
    return lambda: [bool(gks(v) & 0x8000) for v in vks]


class StateLog:
    """Growing per-reading arrays (append = a few row writes, no allocation per reading)."""

    def __init__(self, vis_dim, n_keys, cap=8192):
        self.n = 0
        self.vis_dim, self.n_keys = vis_dim, n_keys
        self.t = np.zeros(cap, np.float64)
        self.vis = np.zeros((cap, vis_dim), np.float16)
        self.keys = np.zeros((cap, n_keys), bool)
        self.mouse = np.zeros((cap, 2), np.int32)
        self.interv = np.zeros(cap, np.uint8)

    def _grow(self):
        for name in ("t", "vis", "keys", "mouse", "interv"):
            a = getattr(self, name)
            b = np.zeros((2 * len(a),) + a.shape[1:], a.dtype)
            b[:len(a)] = a
            setattr(self, name, b)

    def add(self, t, row, keys, dx, dy, interv):
        i = self.n
        if i >= len(self.t):
            self._grow()
        self.t[i] = t
        if row is not None:
            self.vis[i] = row
        if keys is not None:
            self.keys[i] = keys
        self.mouse[i, 0], self.mouse[i, 1] = dx, dy
        self.interv[i] = interv
        self.n = i + 1
        return i


class _Writer(threading.Thread):
    """Runs the slow parts (JPEG encoding, tar writing) off the vision thread."""

    def __init__(self):
        super().__init__(daemon=True, name="recorder-writer")
        self.q = queue.SimpleQueue()
        self.error = None
        self.dropped = 0

    def put(self, fn, *args, must=False):
        """must=True: never dropped (closing the tar shard and writing index.json at the end:
        dropping that lost every clip's index when the disk was behind)"""
        if not must and self.q.qsize() > 64:   # disk can't keep up: drop rather than grow RAM or block vision
            self.dropped += 1
            return False
        self.q.put((fn, args))
        return True

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            fn, args = item
            try:
                fn(*args)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"

    def close(self, timeout=60):
        self.q.put(None)
        self.join(timeout)


class Follower:
    """Crop centre for clip_crop="steady": follows ONE opponent's blade (track id) at a time.

    The opponent is the Tracker's main enemy blade (the one nearest your blade, i.e. the duel you
    are in); in lock-on mode, the blade nearest the middle of the screen (the camera keeps the
    locked target there; the vision has no lock-target reader yet). The crop stays on the followed
    track id while it exists. It moves to a new opponent only when that one has been the pick for
    FOLLOW_SWITCH_N readings in a row, or is within FOLLOW_GATE x crop side of the followed point
    (same place, new track), or the followed blade is gone. With no blade at all the box holds still
    for FOLLOW_HOLD_S, then falls back to a name tag's body point (nearest the last point); on the
    PvE bench clip many "tags" are the red glow of your own blade, so tags never replace a blade.
    The box moves FOLLOW_ALPHA of the way per reading; a move further than the gate cuts (a switch)."""

    def __init__(self, lock_on=False):
        self.lock_on = lock_on
        self.p = None              # followed point, pixels
        self.id = None             # followed blade track id (None: tag or nothing)
        self.pend_id, self.pend_n = None, 0
        self.lost_t = None
        self.switches = self.holds = self.steps = 0

    @staticmethod
    def _blade(e, h, w):
        (hx, hy), (tx, ty) = e["hilt"], e["tip"]
        hx, tx, hy, ty = hx * w, tx * w, hy * h, ty * h
        return ((hx + tx) / 2, (hy + ty) / 2, "b", e.get("id"),
                (min(hx, tx), min(hy, ty), max(hx, tx), max(hy, ty)))

    def update(self, t, h, w, side, latest):
        """-> ((cx, cy) px, opponent dict or None)"""
        self.steps += 1
        latest = latest or {}
        blades = [self._blade(e, h, w) for e in latest.get("enemies") or []]
        gate = FOLLOW_GATE * side
        dist = (lambda c: float(np.hypot(c[0] - self.p[0], c[1] - self.p[1]))) if self.p is not None else None
        if self.lock_on:
            want = min(blades, key=lambda c: np.hypot(c[0] - w / 2, c[1] - h / 2)) if blades else None
        else:
            main = latest.get("enemy")
            want = next((c for c in blades if main is not None and c[3] == main.get("id")), None)
        cur = next((c for c in blades if self.id is not None and c[3] == self.id), None)
        pick = cur
        if want is not None and (cur is None or want[3] != cur[3]):
            if want[3] == self.pend_id:
                self.pend_n += 1
            else:
                self.pend_id, self.pend_n = want[3], 1
            if cur is None or self.pend_n >= FOLLOW_SWITCH_N or dist(want) <= gate:
                pick = want
        else:
            self.pend_id, self.pend_n = None, 0
        expired = self.p is None or (self.lost_t is not None and t - self.lost_t >= FOLLOW_HOLD_S)
        if pick is None and blades and (self.id is None or expired):
            pick = blades[0] if self.p is None else min(blades, key=dist)      # tag / nothing / lost -> a blade
        if pick is None and expired and not blades and not latest.get("dead"):
            tags = [(nx * w, (ny + TAG_BODY_DY) * h, "t", None, (nx * w, ny * h, nx * w, ny * h))
                    for nx, ny in latest.get("names") or []]
            if tags:
                pick = min(tags, key=dist) if self.p is not None else                     min(tags, key=lambda c: np.hypot(c[0] - w / 2, c[1] - h / 2))
        if pick is None:
            self.holds += 1
            if self.lost_t is None:
                self.lost_t = t
            return (self.p if self.p is not None else (w / 2, h / 2)), None
        self.lost_t = None
        self.id = pick[3] if pick[2] == "b" else None
        if pick[3] == self.pend_id:
            self.pend_id, self.pend_n = None, 0
        if self.p is None or dist(pick) > gate:
            self.switches += self.p is not None
            self.p = (pick[0], pick[1])
        else:
            self.p = (self.p[0] + FOLLOW_ALPHA * (pick[0] - self.p[0]), self.p[1] + FOLLOW_ALPHA * (pick[1] - self.p[1]))
        return self.p, {"src": pick[2], "id": pick[3], "box": [int(round(v)) for v in pick[4]]}


class ClipMaker:
    """30-reading RAM ring of enemy crop windows -> attack clips in tar shards (design 8.1).

    crop / rate: see CLIP_CROPS / CLIP_RATES. With rate "capture", feed() (vision thread) only
    decides where to crop and when a clip starts / ends; on_frame() (the tap thread, every grabbed
    frame) cuts and shrinks the crop and keeps it in a time ring."""

    def __init__(self, folder, writer, vi, crop="main", rate="reading", lock_on=False, pack="zip"):
        if crop not in CLIP_CROPS or rate not in CLIP_RATES or pack not in CLIP_PACKS:
            raise ValueError(f"clip crop {crop!r} / rate {rate!r} / pack {pack!r}: "
                             f"use {CLIP_CROPS} / {CLIP_RATES} / {CLIP_PACKS}")
        self.dir = pathlib.Path(folder)
        self.pack = pack
        self._zip = None                  # pack "zip": the clip being written (writer thread)
        self.writer = writer
        self.vi = vi
        self.crop, self.rate = crop, rate
        self.follow = Follower(lock_on) if crop == "steady" else None
        self.tgt = self.ctr = None        # crop "hold": followed opponent and smoothed centre (fractions)
        self.misses = 0
        self.ring = deque(maxlen=CLIP_RING)
        self.cur = None
        self.prev_hit = 0.0
        self.last_box = None
        self.n_clips = self.n_frames = 0
        self.tar = None
        self.shard = -1
        self.shard_bytes = 0
        self.index = []
        self.bytes = 0
        # capture rate: shared between the vision thread (box, clip start / end) and the tap thread
        self.lock = threading.Lock()
        self.cap_ring = deque()           # (capture n, t, 96x96 BGR crop, box)
        self.cap_n = 0                    # grabbed frames seen by the tap
        self.cap_box = None
        self.t0 = None                    # time of the first reading (= states.npz t0_pc)
        self.cap_exact = self.cap_between = 0   # clip frames that were also readings / cut from the wide window

    # ---- vision thread
    def _box(self, h, w, row, latest, t=None):
        """-> (crop window (x0, y0, side) in pixels around the main enemy, opponent dict or None)"""
        side = max(16, min(h, w, int(round(CLIP_WIN * h))))
        opp = None
        if self.follow is not None:
            (cx, cy), opp = self.follow.update(t, h, w, side, latest)
            cx, cy = cx / w, cy / h
        elif self.crop == "hold":
            c = self._hold_centre(row, latest, side / h, w / h)
            if c is None:
                if self.last_box is not None:
                    return self.last_box, None
                c = (0.5, 0.5)
            cx, cy = c
        else:
            en = (latest or {}).get("enemy")
            vi = self.vi
            if en:
                cx, cy = (en["tip"][0] + en["hilt"][0]) / 2, (en["tip"][1] + en["hilt"][1]) / 2
            elif row is not None and row[vi["tag_count"]] > 0:
                # the name tag floats above the head: the body is below it
                cx, cy = float(row[vi["tag_x"]]), float(row[vi["tag_y"]]) + TAG_BODY_DY
            elif self.last_box is not None:
                return self.last_box, None
            else:
                cx, cy = 0.5, 0.5
        x0 = int(min(max(cx * w - side / 2, 0), w - side))
        y0 = int(min(max(cy * h - side / 2, 0), h - side))
        self.last_box = (x0, y0, side)
        return self.last_box, opp

    def _main_centre(self, row, latest):
        """the main enemy's blade midpoint, else the name tag's body point, else None (fractions)"""
        en = (latest or {}).get("enemy")
        if en:
            return (en["tip"][0] + en["hilt"][0]) / 2, (en["tip"][1] + en["hilt"][1]) / 2
        vi = self.vi
        if row is not None and row[vi["tag_count"]] > 0:
            return float(row[vi["tag_x"]]), float(row[vi["tag_y"]]) + TAG_BODY_DY
        return None

    def _candidates(self, row, latest):
        """every opponent position seen this reading: blade midpoints and bodies under name tags"""
        latest = latest or {}
        out = [((e["tip"][0] + e["hilt"][0]) / 2, (e["tip"][1] + e["hilt"][1]) / 2)
               for e in (latest.get("enemies") or []) if e.get("tip") is not None]
        en = latest.get("enemy")
        if en and not out:
            out.append(((en["tip"][0] + en["hilt"][0]) / 2, (en["tip"][1] + en["hilt"][1]) / 2))
        out += [(float(x), float(y) + TAG_BODY_DY) for x, y in (latest.get("names") or [])]
        vi = self.vi
        if row is not None and row[vi["tag_count"]] > 0:
            out.append((float(row[vi["tag_x"]]), float(row[vi["tag_y"]]) + TAG_BODY_DY))
        return out

    def _hold_centre(self, row, latest, side, aspect):
        """crop "hold": nearest candidate within FOLLOW_GATE crop sides of the target, hold
        HOLD_READINGS readings when nobody is that close, then take the main enemy again"""
        cands = self._candidates(row, latest)
        # the main enemy swinging: that's the attack the clip is for, so switch to it at once
        if (latest or {}).get("enemy") and float((latest or {}).get("en_turn") or 0.0) > WINDUP_TURN:
            m = self._main_centre(row, latest)
            if self.tgt is None or math.hypot((m[0] - self.tgt[0]) * aspect, m[1] - self.tgt[1]) > FOLLOW_GATE * side:
                self.tgt = self.ctr = m
                self.misses = 0
                return self.ctr
        new = None
        if self.tgt is not None and cands:
            tx, ty = self.tgt
            d = [math.hypot((x - tx) * aspect, y - ty) for x, y in cands]
            k = min(range(len(d)), key=d.__getitem__)
            if d[k] <= FOLLOW_GATE * side:
                new = cands[k]
        if new is not None:
            self.misses = 0
            self.tgt = new
            a = FOLLOW_ALPHA
            self.ctr = (a * new[0] + (1 - a) * self.ctr[0], a * new[1] + (1 - a) * self.ctr[1])
            return self.ctr
        self.misses += 1
        if self.tgt is not None and self.misses <= HOLD_READINGS:
            return self.ctr                       # lost for a moment: hold still
        main = self._main_centre(row, latest) or (cands[0] if cands else None)
        if main is None:
            return self.ctr
        self.tgt = self.ctr = main                # (re)acquire: snap, no smoothing across people
        self.misses = 0
        return self.ctr

    def feed(self, i, t, arr, row, latest):
        h, w = arr.shape[:2]
        if self.t0 is None:
            self.t0 = t
        box, opp = self._box(h, w, row, latest, t)
        x0, y0, side = box
        # only COPY the window here (~0.05 ms; ~0.7 MB each, so the 30-ring holds ~22 MB): shrinking
        # it to 96x96 took 0.4-0.9 ms on the vision thread, so the writer thread does that. Rate
        # "capture" keeps it too: a grabbed frame that is also a reading gets this exact crop
        win = arr[y0:y0 + side, x0:x0 + side].copy()
        if self.rate == "capture":
            with self.lock:
                self.cap_box = box
        item = (i, win, box, t, opp)
        vi = self.vi
        contact = None
        windup = False
        if row is not None:
            hit = float(row[vi["hit"]])
            if row[vi["clash"]] > 0:
                contact = "clash"
            elif row[vi["death"]] > 0:
                contact = "death"
            elif row[vi["landed"]] > 0:
                contact = "landed"
            elif hit > HIT_ON >= self.prev_hit:
                contact = "hit"
            self.prev_hit = hit
            windup = row[vi["en_seen"]] > 0 and (row[vi["en_turn_peak"]] > WINDUP_TURN
                                                 or row[vi["thr_count"]] > 0)
        c = self.cur
        if c is None:
            self.ring.append(item)
            if windup or contact:
                c = {"frames": list(self.ring), "trigger": i, "trigger_kind":
                     "contact" if contact and not windup else "windup",
                     "contacts": [], "last_windup_t": t, "end_i": None}
                self.ring.clear()
                if self.rate == "capture":
                    t_first = c["frames"][0][3]
                    with self.lock:
                        c["cap"] = [f for f in self.cap_ring if f[1] >= t_first]
                        self.cap_ring.clear()
                        self.cur = c
                else:
                    self.cur = c
            else:
                if self.rate == "capture":
                    t_first = self.ring[0][3]
                    with self.lock:
                        while self.cap_ring and self.cap_ring[0][1] < t_first:
                            self.cap_ring.popleft()
                return
        else:
            c["frames"].append(item)
        if windup:
            c["last_windup_t"] = t
        if contact:
            c["contacts"].append([i, contact])
            c["end_i"] = i + CLIP_POST
        end = None
        if c["end_i"] is not None and i >= c["end_i"]:
            end = "contact"
        elif c["end_i"] is None and t - c["last_windup_t"] >= CLIP_NO_CONTACT_S:
            end = "no_contact"
        elif len(c["frames"]) >= CLIP_MAX:
            end = "max_length"
        if end:
            self._finish(end)

    # ---- tap thread (rate "capture"): every grabbed frame
    def on_frame(self, t, arr):
        with self.lock:
            box = self.cap_box
            n = self.cap_n
            self.cap_n += 1
        if box is None:
            return
        x0, y0, side = box
        h, w = arr.shape[:2]
        ms = min(h, w, int(round(side * CLIP_CAP_MARGIN)))
        mx0 = int(min(max(x0 + side / 2 - ms / 2, 0), w - ms))   # (also clamps when the game area changed size)
        my0 = int(min(max(y0 + side / 2 - ms / 2, 0), h - ms))
        m = int(round(CLIP_SIZE * CLIP_CAP_MARGIN))
        win = arr[my0:my0 + ms, mx0:mx0 + ms]
        crop = np.ascontiguousarray(cv2.resize(win, (m, m), interpolation=cv2.INTER_AREA)[..., :3])
        item = (n, t, crop, (mx0, my0, ms))
        with self.lock:
            if self.cur is not None:
                self.cur["cap"].append(item)
            else:
                self.cap_ring.append(item)
                if len(self.cap_ring) > 8 * CLIP_RING:        # safety: never more than ~1 s at 240/s
                    self.cap_ring.popleft()

    def _finish(self, why):
        if self.rate == "capture":
            with self.lock:
                c, self.cur = self.cur, None
        else:
            c, self.cur = self.cur, None
        if not c or not c["frames"]:
            return
        c["end"] = why
        c["id"] = self.n_clips
        c["t0"] = self.t0
        if self.rate == "capture":
            # states row of each grabbed frame = the last reading at or before it (the first reading
            # for frames just before it); frames after the clip's last reading are left out
            rt = np.array([f[3] for f in c["frames"]])
            ri = [f[0] for f in c["frames"]]
            cap = [f for f in c["cap"] if f[1] <= rt[-1] + 1e-6]
            c["cap"] = cap
            c["cap_rows"] = [ri[max(0, int(np.searchsorted(rt, f[1], "right")) - 1)] for f in cap]
            # final crop box of each grabbed frame: the box of the reading nearest in time
            near = [int(np.argmin(np.abs(rt - f[1]))) for f in cap]
            c["cap_boxes"] = [c["frames"][k][2] for k in near]
            # the same frame the vision read (same grab time): its exact window
            c["cap_wins"] = [c["frames"][k][1] if abs(rt[k] - f[1]) < 1e-6 else None for k, f in zip(near, cap)]
            ex = sum(w is not None for w in c["cap_wins"])
            self.cap_exact += ex
            self.cap_between += len(cap) - ex
            if not cap:
                return
        if not self.writer.put(self._write, c):
            return                    # dropped (disk behind): not counted, so meta.json matches the shards
        self.n_clips += 1
        self.n_frames += len(c["cap"]) if self.rate == "capture" else len(c["frames"])

    def flush(self):
        if self.cur is not None:
            self._finish("session_end")

    # ---- writer thread
    def _open_shard(self):
        if self.tar is not None:
            self.tar.close()
        self.shard += 1
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tar = tarfile.open(self.dir / f"clips_{self.shard:03d}.tar", "w")
        self.shard_bytes = 0

    def _add(self, name, data):
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        ti.mtime = int(time.time())
        self.tar.addfile(ti, io.BytesIO(data))
        self.shard_bytes += len(data) + 512
        self.bytes += len(data)

    def _jpg(self, name, crop):
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(crop),
                               [cv2.IMWRITE_JPEG_QUALITY, CLIP_JPEG_Q, cv2.IMWRITE_JPEG_OPTIMIZE, int(CLIP_JPEG_OPTIMIZE)])
        if not ok:
            return
        if self._zip is not None:         # pack "zip": "clip_XXXXXX/0000123.jpg" -> "0000123.jpg" in clip_XXXXXX.zip
            self._zip[1].writestr(name.split("/", 1)[1], buf.tobytes())
        else:
            self._add(name, buf.tobytes())

    def _write(self, c):
        if self.tar is None or self.shard_bytes > SHARD_BYTES:
            self._open_shard()
        name = f"clip_{c['id']:06d}"
        if self.pack == "zip":
            buf = io.BytesIO()
            self._zip = (buf, zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED))
        try:
            first, last, info = self._write_frames(c, name)
        finally:
            if self._zip is not None:
                buf, z = self._zip
                self._zip = None
                z.close()
                self._add(f"{name}.zip", buf.getvalue())
        self._add(f"{name}.json", json.dumps(info).encode())
        self.index.append({"clip": c["id"], "shard": f"clips_{self.shard:03d}.tar",
                           "first": first, "last": last,
                           "contacts": c["contacts"], "end": c["end"]})

    def _write_frames(self, c, name):
        """writes the clip's JPEGs (to the tar, or to self._zip) -> (first row, last row, clip json)"""
        info = {"clip": c["id"], "trigger": int(c["trigger"]), "trigger_kind": c["trigger_kind"],
                "contacts": c["contacts"], "end": c["end"], "size": CLIP_SIZE,
                "crop": self.crop, "rate": self.rate}
        if self.rate == "capture":
            boxes = []
            for (n, _, wide, (mx0, my0, ms)), (x0, y0, side), win in zip(c["cap"], c["cap_boxes"], c["cap_wins"]):
                if win is not None:
                    self._jpg(f"{name}/{n:07d}.jpg",
                              cv2.resize(win, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA)[..., :3])
                    boxes.append([int(x0), int(y0), int(side)])
                    continue
                # between readings: cut the reading's box out of the wider window (clamped to it)
                k = wide.shape[0] / ms
                sw = int(round(min(side, ms) * k))
                xx = int(round(min(max((x0 - mx0) * k, 0), wide.shape[1] - sw)))
                yy = int(round(min(max((y0 - my0) * k, 0), wide.shape[0] - sw)))
                sub = wide[yy:yy + sw, xx:xx + sw]
                if sw != CLIP_SIZE:
                    sub = cv2.resize(sub, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA)
                self._jpg(f"{name}/{n:07d}.jpg", sub)
                boxes.append([int(round(mx0 + xx / k)), int(round(my0 + yy / k)), int(round(sw / k))])
            t0 = c["t0"]
            # frames = capture frame numbers (JPEG names); rows = their states.npz row; t_ms on the
            # states clock (ms since t0_pc); boxes = the crop box each frame was cut with
            info.update(frames=[int(f[0]) for f in c["cap"]], rows=[int(r) for r in c["cap_rows"]],
                        t_ms=[int(round((f[1] - t0) * 1000)) for f in c["cap"]],
                        boxes=boxes)
            first, last = info["rows"][0], info["rows"][-1]
        else:
            for i, win, _, _, _ in c["frames"]:
                self._jpg(f"{name}/{i:07d}.jpg",
                          cv2.resize(win, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA)[..., :3])
            info.update(frames=[int(f[0]) for f in c["frames"]], boxes=[list(map(int, f[2])) for f in c["frames"]])
            first, last = info["frames"][0], info["frames"][-1]
        if self.follow is not None:
            # the followed opponent per READING (states row): "b" blade (track id, hilt-tip box) or
            # "t" name tag (a point box at the tag), null = not seen (box held still)
            info["opponent"] = {"rows": [int(f[0]) for f in c["frames"]],
                                "src": [f[4]["src"] if f[4] else None for f in c["frames"]],
                                "id": [f[4]["id"] if f[4] else None for f in c["frames"]],
                                "box": [f[4]["box"] if f[4] else None for f in c["frames"]]}
        if self.pack == "zip":
            info["pack"] = "zip"
        return first, last, info

    def close(self):
        """writer thread, at the very end"""
        if self.tar is not None:
            self.tar.close()
            self.tar = None
        if self.index:
            (self.dir / "index.json").write_text(json.dumps(self.index))


class HardFrames:
    """Full frames with an enemy blade BladeNet was unsure about (HARD_BAND), at most one every HARD_EVERY s."""

    def __init__(self, folder, writer, band=HARD_BAND, every=HARD_EVERY, max_n=HARD_MAX):
        self.dir = pathlib.Path(folder)
        self.writer = writer
        self.band, self.every, self.max_n = band, every, max_n
        self.last_t = -1e9
        self.n = 0
        self.bytes = 0

    def feed(self, i, t, arr, res):
        if self.n >= self.max_n or t - self.last_t < self.every:
            return
        ens = (res or {}).get("enemies") or []
        lo, hi = self.band
        if not any(lo <= e.get("conf", 1.0) < hi for e in ens):
            return
        self.last_t = t
        dets = [{"hilt": list(map(float, e["hilt"])), "tip": list(map(float, e["tip"])),
                 "conf": float(e.get("conf", 0))} for e in ens]
        if self.writer.put(self._write, i, t, arr, dets):  # the grabber hands out a new array per frame
            self.n += 1                                    # dropped ones don't count (nor use up max_n)

    def _write(self, i, t, arr, dets):
        self.dir.mkdir(parents=True, exist_ok=True)
        img = np.ascontiguousarray(arr[..., :3])
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, HARD_JPEG_Q])
        if not ok:
            return
        (self.dir / f"hard_{i:07d}.jpg").write_bytes(buf.tobytes())
        (self.dir / f"hard_{i:07d}.json").write_text(json.dumps(
            {"frame": int(i), "t_pc": float(t), "size": [int(arr.shape[1]), int(arr.shape[0])],
             "band": list(self.band), "enemies": dets}))
        self.bytes += len(buf)


def unpack_keys(packed, n_keys):
    """states.npz "keys" (np.packbits(.., axis=1), NumPy's default big-endian bit order) -> bool
    [N, n_keys] in KEY_NAMES order. Every reader of states.npz should use this one function: a
    different bit order silently reads the wrong keys (shift came back as "d")."""
    return np.unpackbits(np.asarray(packed, np.uint8), axis=1)[:, :n_keys].astype(bool)


def iter_clip_shard(shard):
    """Every file of a clips_NNN.tar shard as (name, bytes), in the shard's order, with the names of
    the "files" layout: "clip_XXXXXX/0000123.jpg" and "clip_XXXXXX.json", whichever pack wrote it
    (pack "zip" keeps a clip's JPEGs in one member, clip_XXXXXX.zip). Every reader of clip shards
    should use this one function."""
    with tarfile.open(shard) as tar:
        for m in tar:
            if not m.isfile():
                continue
            data = tar.extractfile(m).read()
            if m.name.endswith(".zip"):
                clip = m.name[:-4]
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    for zi in z.infolist():
                        yield f"{clip}/{zi.filename}", z.read(zi)
            else:
                yield m.name, data


def load_profile(path=PROFILE):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_dot_profile(path=DOT_PROFILE):
    """the calibrated aim-dot profile the dot finder actually uses (akayuki_watch.load_dot_profile:
    one loader, so meta.json can't record a profile the finder ignores), or None"""
    import akayuki_watch as W
    return W.load_dot_profile(path)


def model_versions():
    """name -> {bytes, modified, sha1} for every model file the coach / bot may use"""
    out = {}
    files = sorted(P.MODELS.glob("*.pt")) + sorted(P.MODELS.glob("*_v*/*"))
    for f in files:
        if not f.is_file() or f.stat().st_size > 400 << 20:
            continue
        h = hashlib.sha1()
        with open(f, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        st = f.stat()
        out[str(f.relative_to(P.MODELS)).replace("\\", "/")] = {
            "bytes": st.st_size, "modified": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "sha1": h.hexdigest()[:12]}
    return out


def new_folder(base=P.SESSIONS, day=None):
    """data/sessions/<YYYYMMDD>_<n>/ with the next free n (CLAUDE.md data layout)"""
    day = day or f"{datetime.datetime.now():%Y%m%d}"
    base = pathlib.Path(base)
    n = 1
    while (base / f"{day}_{n}").exists():
        n += 1
    return base / f"{day}_{n}"


class Recorder:
    """Recorder v2. VisionTrack calls on_reading() once per reading (from its own thread); the
    coach adds events / marks; close() writes states.npz and meta.json.

    meta: dict with game_version, control_mode, settings, sensitivity, ... (from the profile and
    the coach's flags). keys / mouse / clips / hard: switch parts off (the bench and tests).
    clip_crop / clip_rate: CLIP_CROPS / CLIP_RATES (defaults = the measured v2 clips). With
    clip_rate="capture" call attach_source(screen_source) (live) or on_frame() per grabbed frame (bench)."""

    def __init__(self, folder, meta, vis_hz=30, keys=True, mouse=True, clips=True, hard=True, vis_cols=None,
                 clip_crop="main", clip_rate="reading", clip_pack="zip"):
        import akayuki_vision as V
        self.V = V
        self.dir = pathlib.Path(folder)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = dict(meta)
        self.vis_hz = vis_hz
        self.vis_cols = list(vis_cols or V.VIS_COLS)
        self.log = StateLog(len(self.vis_cols), len(KEY_NAMES))
        self.keys = _key_reader() if keys else None
        self.mouse = None
        self.mouse_error = None
        if mouse:
            import akayuki_mouse_raw as MR
            self.mouse = MR.RawMouse().start()
            self.mouse_error = self.mouse.error
            if self.mouse.error:
                self.mouse = None
        self.writer = _Writer()
        self.writer.start()
        ok_cv = cv2 is not None
        self.clip_crop, self.clip_rate, self.clip_pack = clip_crop, clip_rate, clip_pack
        self.clips = ClipMaker(self.dir / "clips", self.writer, V.VI, crop=clip_crop, rate=clip_rate, pack=clip_pack,
                               lock_on=self.meta.get("control_mode") == "lock-on") if (clips and ok_cv) else None
        self._tap = None
        self._tap_halt = threading.Event()
        self.tap_skipped = 0              # grabbed frames the tap thread never saw (it fell behind)
        self.hard = HardFrames(self.dir / "hard_frames", self.writer) if (hard and ok_cv) else None
        self.events = []          # (perf_counter t, kind)
        self.intervention = 0     # the bot's override key sets this (Prompt 14); 0 in coach mode
        self.error = None
        self.closed = False
        self.started = time.time()
        self.game_area = None

    # ---- vision thread: one call per reading
    def on_reading(self, t, arr, res, row, latest):
        if self.error is not None:
            return
        try:
            dx, dy = self.mouse.take() if self.mouse is not None else (0, 0)
            keys = self.keys() if self.keys is not None else None
            i = self.log.add(t, row, keys, dx, dy, self.intervention)
            if self.game_area is None:
                self.game_area = [int(arr.shape[1]), int(arr.shape[0])]
            if self.clips is not None:
                self.clips.feed(i, t, arr, row, latest)
            if self.hard is not None:
                self.hard.feed(i, t, arr, res)
        except Exception as e:            # never take the vision down with it
            self.error = f"{type(e).__name__}: {e}"

    # ---- clip_rate "capture": every grabbed frame
    def on_frame(self, t, arr):
        """one call per grabbed frame (tap thread live, the bench loop on the bench)"""
        if self.clips is None or self.clips.rate != "capture" or self.error is not None:
            return
        try:
            self.clips.on_frame(t, arr)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def attach_source(self, source):
        """live: a thread that hands every frame the ScreenSource grabs to on_frame() (only with
        clip_rate="capture"; it reads frames, nothing else)"""
        if self.clips is None or self.clips.rate != "capture" or self._tap is not None:
            return

        def loop():
            seq = source.latest()[0]
            while not self._tap_halt.is_set():
                s2, t, arr, _ = source.wait_new(seq, 0.25)
                if arr is None or s2 == seq:
                    if getattr(source, "error", None) or getattr(source, "halt", threading.Event()).is_set():
                        return
                    continue
                self.tap_skipped += max(0, s2 - seq - 1)
                seq = s2
                self.on_frame(t, arr)
        self._tap = threading.Thread(target=loop, daemon=True, name="recorder-clip-tap")
        self._tap.start()

    # ---- coach thread
    def event(self, t, kind):
        self.events.append((float(t), str(kind)))

    def close(self, extra=None):
        """-> summary dict (sizes, counts). Writes states.npz and meta.json."""
        if self.closed:
            return self.summary
        self.closed = True
        if self._tap is not None:
            self._tap_halt.set()
            self._tap.join(2)
        if self.mouse is not None:
            self.mouse.stop()
        if self.clips is not None:
            self.clips.flush()
            self.writer.put(self.clips.close, must=True)
        self.writer.close()
        L = self.log
        n = L.n
        t0 = float(L.t[0]) if n else 0.0
        t_ms = np.round((L.t[:n] - t0) * 1000).astype(np.int32)
        ev = sorted(self.events)
        _atomic_npz(
            self.dir / "states.npz",
            t_ms=t_ms, t0_pc=np.float64(t0), vis=L.vis[:n],
            keys=np.packbits(L.keys[:n], axis=1), key_names=np.array(KEY_NAMES),
            mouse=L.mouse[:n], intervention=L.interv[:n], vis_cols=np.array(self.vis_cols),
            ev_t_ms=np.array([round((e[0] - t0) * 1000) for e in ev], np.int32),
            ev_kind=np.array([e[1] for e in ev], dtype="<U16"))
        dur = (float(L.t[n - 1]) - t0) if n > 1 else 0.0
        m = self.meta
        m.update({
            "recorder": RECORDER_VERSION, "folder": self.dir.name,
            "date": datetime.datetime.fromtimestamp(self.started).strftime("%Y-%m-%d %H:%M:%S"),
            "readings": int(n), "duration_s": round(dur, 2),
            "capture": dict(m.get("capture", {}), vision_hz_target=self.vis_hz,
                            vision_hz_measured=round((n - 1) / dur, 2) if dur > 0 else None,
                            game_area=self.game_area),
            "keys": KEY_NAMES,
            "mouse": {"source": "WM_INPUT raw counts" if self.mouse_error is None else None,
                      "error": self.mouse_error},
            "clips": {"n": self.clips.n_clips if self.clips else 0,
                      "frames": self.clips.n_frames if self.clips else 0,
                      "ring": CLIP_RING, "post": CLIP_POST, "no_contact_s": CLIP_NO_CONTACT_S,
                      "size": CLIP_SIZE, "window_of_height": CLIP_WIN, "jpeg_q": CLIP_JPEG_Q,
                      "jpeg_optimize": CLIP_JPEG_OPTIMIZE, "pack": self.clip_pack,
                      "crop": self.clip_crop, "rate": self.clip_rate,
                      **({"follow": {"gate": FOLLOW_GATE, "hold_s": FOLLOW_HOLD_S, "alpha": FOLLOW_ALPHA, "switch_n": FOLLOW_SWITCH_N,
                                     "lock_on": self.clips.follow.lock_on,
                                     "switches": self.clips.follow.switches,
                                     "held_readings": self.clips.follow.holds}}
                         if self.clips and self.clips.follow else {}),
                      **({"capture_frames": self.clips.cap_n, "tap_skipped": self.tap_skipped,
                          "margin": CLIP_CAP_MARGIN, "frames_also_readings": self.clips.cap_exact,
                          "frames_between_readings": self.clips.cap_between}
                         if self.clips and self.clips.rate == "capture" else {})},
            "hard_frames": {"n": self.hard.n if self.hard else 0, "band": list(HARD_BAND),
                            "every_s": HARD_EVERY, "max": HARD_MAX},
            "writer": {"dropped": self.writer.dropped, "error": self.writer.error},
            "recorder_error": self.error,
            "python": platform.python_version(),
        })
        m.setdefault("models", model_versions())
        if extra:
            extra = dict(extra)
            cap = extra.pop("capture", None)
            if isinstance(cap, dict):
                # the coach's capture info (backend, grab fps) is ADDED; the rate measured above and the
                # game-area size stay (the coach passes a copy made before close, which lacks them)
                m["capture"] = {**cap, **m["capture"]}
            m.update(extra)
        _atomic_text(self.dir / "meta.json", json.dumps(m, indent=1))
        size = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
        self.summary = {"folder": str(self.dir), "readings": n, "seconds": round(dur, 1),
                        "states_bytes": (self.dir / "states.npz").stat().st_size,
                        "clips_bytes": size(self.dir / "clips"),
                        "hard_bytes": size(self.dir / "hard_frames"),
                        "meta_bytes": (self.dir / "meta.json").stat().st_size,
                        "clips": m["clips"]["n"], "hard_frames": m["hard_frames"]["n"],
                        "error": self.error or self.writer.error}
        return self.summary


def _atomic_npz(path, **arrays):
    """np.savez_compressed through a temporary file, flushed to disk, then renamed over `path`: a crash or
    a full disk mid-write leaves no half states.npz (and never replaces a good one)"""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_text(path, text):
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def tag_legacy_session(name, control_mode=None, game_version=None, path=None, source="coach", extra=None):
    """Tag a session saved as data/sessions/<name>.npz (no recorder-v2 folder) in legacy_meta.json with the
    game version, control mode and fixed settings (CLAUDE.md: every recorded session is tagged). Values not
    given come from assets/recorder_profile.json; an unknown control mode is written as None with a note,
    never guessed. Atomic write; other sessions' tags are kept."""
    path = pathlib.Path(path or P.LEGACY_META)
    pr = load_profile()
    mode = control_mode or pr.get("control_mode")
    entry = {"game_version": game_version or pr.get("game_version"),
             "control_mode": mode,
             "settings": pr.get("settings", {}),
             "aim_dot_calibrated": load_dot_profile() is not None,
             "source": f"{source}, tagged when saved ({datetime.datetime.now():%Y-%m-%d %H:%M})"}
    if not mode:
        entry["control_mode_note"] = ("not given: pick it on the launcher's coach card (--control-mode) or set "
                                      "control_mode in assets/recorder_profile.json, then fix this entry")
    if extra:
        entry.update(extra)
    try:
        d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        d = None
    if not isinstance(d, dict):
        raise ValueError(f"{path.name} is unreadable: not tagging {name} (the file is left as it is)")
    d.setdefault("sessions", {})[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(path, json.dumps(d, indent=1))
    return entry


def session_meta(profile=None, control_mode=None, game_version=None, source=None, vision_hz=30, own_blade=None):
    """meta.json fields from assets/recorder_profile.json + the coach's flags (flags win).
    own_blade: the style you play this session (anticip/blades.py BLADES: katana, dual, iai, tachi,
    tachi_one_hand, tanto); None = not tagged. Tag a session later with blades.json if it changes mid-way."""
    pr = dict(profile if profile is not None else load_profile())
    meta = {
        "game_version": game_version or pr.get("game_version"),
        "control_mode": control_mode or pr.get("control_mode"),
        "own_blade": own_blade or pr.get("own_blade"),
        "settings": pr.get("settings", {}),
        # your outfit, head item, blade skins and body colours (assets/cosmetics.json names): the
        # own-blade colour rules depend on the skin, and the look tells you from enemies
        "cosmetics": {k: v for k, v in pr.get("cosmetics", {}).items() if k != "about"} or None,
        "sensitivity": pr.get("sensitivity", {}),
        "px_per_count": pr.get("px_per_count"),
        "ping_ms": pr.get("ping_ms"),
        "parry_offset_ms": pr.get("parry_offset_ms"),
        # CLAUDE.md: never assume the dot's colour. Without a profile the finder falls back to the
        # built-in cyan / red colours, and that is recorded as NOT calibrated, so the session can be
        # flagged (akayuki_reccheck) and re-read after calibrating.
        "aim_dot_profile": load_dot_profile() or None,
        "aim_dot_calibrated": load_dot_profile() is not None,
        "profile_file": str(PROFILE.relative_to(P.ROOT)).replace("\\", "/"),
        "capture": {"vision_hz_target": vision_hz},
    }
    if source is not None:
        meta["capture"].update(backend=getattr(source, "backend", None),
                               grab_fps=round(float(getattr(source, "fps", 0) or 0), 1))
    return meta
