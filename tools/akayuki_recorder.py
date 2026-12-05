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
      clips/index.json
      hard_frames/hard_<frame index>.jpg (+ .json)   full frames BladeNet was unsure about
      meta.json       game version, control mode, settings, sensitivity, px_per_count, aim-dot
                      profile, model versions, capture rate (assets/recorder_profile.json + flags)

Check a recording with:  python tools/akayuki_reccheck.py data/sessions/<folder>
"""
import datetime
import hashlib
import io
import json
import math
import pathlib
import platform
import queue
import sys
import tarfile
import threading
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
# Which opponent the crop window follows. "steady" (default since the 5 Dec audit): keep following
# the opponent it is on (nearest blade / name tag within FOLLOW_GATE crop sides), hold still up to
# FOLLOW_HOLD readings when they're unseen, then pick the main enemy again; the centre is smoothed.
# A swinging main enemy (turn rate > WINDUP_TURN) is switched to at once.
# "main": the old way, the main enemy's blade, else the nearest tag, every reading (on the bench run
# 14% of reading-to-reading steps moved the crop by more than half its width: enemy <-> enemy and
# blade <-> tag). bench/audit/sim_clip_follow.py compares the two.
CLIP_FOLLOW = "steady"
FOLLOW_GATE = 0.5
FOLLOW_HOLD = 15
FOLLOW_ALPHA = 0.6        # share of the new position taken each reading (1 = no smoothing)
TAG_BODY_DY = 0.12        # the name tag floats above the head: the body is this far below it
SHARD_BYTES = 64 << 20    # a new tar shard every 64 MB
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
            return
        self.q.put((fn, args))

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


class ClipMaker:
    """30-reading RAM ring of enemy crop windows -> attack clips in tar shards (design 8.1)."""

    def __init__(self, folder, writer, vi):
        self.dir = pathlib.Path(folder)
        self.writer = writer
        self.vi = vi
        self.ring = deque(maxlen=CLIP_RING)
        self.cur = None
        self.prev_hit = 0.0
        self.last_box = None
        self.follow = CLIP_FOLLOW
        self.tgt = None           # steady mode: centre (fractions) of the opponent being followed
        self.ctr = None           # ... and the smoothed crop centre
        self.misses = 0
        self.n_clips = self.n_frames = 0
        self.tar = None
        self.shard = -1
        self.shard_bytes = 0
        self.index = []
        self.bytes = 0

    # ---- vision thread
    def _box(self, h, w, row, latest):
        """crop window (x0, y0, side) in pixels around the followed opponent (CLIP_FOLLOW)"""
        side = max(16, min(h, w, int(round(CLIP_WIN * h))))
        if self.follow == "main":
            c = self._main_centre(row, latest)
        else:
            c = self._steady_centre(row, latest, side / h, w / h)
        if c is None:
            if self.last_box is not None:
                return self.last_box
            c = (0.5, 0.5)
        cx, cy = c
        x0 = int(min(max(cx * w - side / 2, 0), w - side))
        y0 = int(min(max(cy * h - side / 2, 0), h - side))
        self.last_box = (x0, y0, side)
        return self.last_box

    def _main_centre(self, row, latest):
        """the old rule: the main enemy's blade midpoint, else the nearest name tag, else None"""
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

    def _steady_centre(self, row, latest, side, aspect):
        """follow one opponent: nearest candidate within FOLLOW_GATE crop sides of the target,
        hold FOLLOW_HOLD readings when nobody is that close, then take the main enemy again"""
        cands = self._candidates(row, latest)
        # the main enemy (the blade nearest yours) swinging: that's the attack the clip is for,
        # so switch to it at once, even away from the opponent being followed
        if (latest or {}).get("enemy") and float((latest or {}).get("en_turn") or 0.0) > WINDUP_TURN:
            m = self._main_centre(row, latest)
            far = self.tgt is None or math.hypot((m[0] - self.tgt[0]) * aspect, m[1] - self.tgt[1]) > FOLLOW_GATE * side
            if far:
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
        if self.tgt is not None and self.misses <= FOLLOW_HOLD:
            return self.ctr                       # lost for a moment: hold still
        main = self._main_centre(row, latest) or (cands[0] if cands else None)
        if main is None:
            return self.ctr
        self.tgt = self.ctr = main                # (re)acquire: snap, no smoothing across people
        self.misses = 0
        return self.ctr

    def feed(self, i, t, arr, row, latest):
        h, w = arr.shape[:2]
        x0, y0, side = self._box(h, w, row, latest)
        # only COPY the window here (~0.05 ms; ~0.7 MB each, so the 30-ring holds ~22 MB): shrinking
        # it to 96x96 took 0.4-0.9 ms on the vision thread, so the writer thread does that
        win = arr[y0:y0 + side, x0:x0 + side].copy()
        item = (i, win, (x0, y0, side))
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
                self.cur = c = {"frames": list(self.ring), "trigger": i, "trigger_kind":
                                "contact" if contact and not windup else "windup",
                                "contacts": [], "last_windup_t": t, "end_i": None}
                self.ring.clear()
            else:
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

    def _finish(self, why):
        c, self.cur = self.cur, None
        if not c or not c["frames"]:
            return
        c["end"] = why
        c["id"] = self.n_clips
        self.n_clips += 1
        self.n_frames += len(c["frames"])
        self.writer.put(self._write, c)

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

    def _write(self, c):
        if self.tar is None or self.shard_bytes > SHARD_BYTES:
            self._open_shard()
        name = f"clip_{c['id']:06d}"
        for i, win, _ in c["frames"]:
            crop = cv2.resize(win, (CLIP_SIZE, CLIP_SIZE), interpolation=cv2.INTER_AREA)[..., :3]
            ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(crop), [cv2.IMWRITE_JPEG_QUALITY, CLIP_JPEG_Q])
            if ok:
                self._add(f"{name}/{i:07d}.jpg", buf.tobytes())
        info = {"clip": c["id"], "frames": [int(i) for i, _, _ in c["frames"]],
                "boxes": [list(map(int, b)) for _, _, b in c["frames"]],
                "trigger": int(c["trigger"]), "trigger_kind": c["trigger_kind"],
                "contacts": c["contacts"], "end": c["end"], "size": CLIP_SIZE}
        self._add(f"{name}.json", json.dumps(info).encode())
        self.index.append({"clip": c["id"], "shard": f"clips_{self.shard:03d}.tar",
                           "first": info["frames"][0], "last": info["frames"][-1],
                           "contacts": c["contacts"], "end": c["end"]})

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
        self.n += 1
        dets = [{"hilt": list(map(float, e["hilt"])), "tip": list(map(float, e["tip"])),
                 "conf": float(e.get("conf", 0))} for e in ens]
        self.writer.put(self._write, i, t, arr, dets)     # the grabber hands out a new array per frame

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
    the coach's flags). keys / mouse / clips / hard: switch parts off (the bench and tests)."""

    def __init__(self, folder, meta, vis_hz=30, keys=True, mouse=True, clips=True, hard=True, vis_cols=None):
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
        self.clips = ClipMaker(self.dir / "clips", self.writer, V.VI) if (clips and ok_cv) else None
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

    # ---- coach thread
    def event(self, t, kind):
        self.events.append((float(t), str(kind)))

    def close(self, extra=None):
        """-> summary dict (sizes, counts). Writes states.npz and meta.json."""
        if self.closed:
            return self.summary
        self.closed = True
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
        np.savez_compressed(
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
                      "follow": CLIP_FOLLOW, "follow_gate": FOLLOW_GATE, "follow_hold": FOLLOW_HOLD,
                      "follow_alpha": FOLLOW_ALPHA},
            "hard_frames": {"n": self.hard.n if self.hard else 0, "band": list(HARD_BAND),
                            "every_s": HARD_EVERY, "max": HARD_MAX},
            "writer": {"dropped": self.writer.dropped, "error": self.writer.error},
            "recorder_error": self.error,
            "python": platform.python_version(),
        })
        m.setdefault("models", model_versions())
        if extra:
            m.update(extra)
        (self.dir / "meta.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        size = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
        self.summary = {"folder": str(self.dir), "readings": n, "seconds": round(dur, 1),
                        "states_bytes": (self.dir / "states.npz").stat().st_size,
                        "clips_bytes": size(self.dir / "clips"),
                        "hard_bytes": size(self.dir / "hard_frames"),
                        "meta_bytes": (self.dir / "meta.json").stat().st_size,
                        "clips": m["clips"]["n"], "hard_frames": m["hard_frames"]["n"],
                        "error": self.error or self.writer.error}
        return self.summary


def session_meta(profile=None, control_mode=None, game_version=None, source=None, vision_hz=30):
    """meta.json fields from assets/recorder_profile.json + the coach's flags (flags win)"""
    pr = dict(profile if profile is not None else load_profile())
    meta = {
        "game_version": game_version or pr.get("game_version"),
        "control_mode": control_mode or pr.get("control_mode"),
        "settings": pr.get("settings", {}),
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
