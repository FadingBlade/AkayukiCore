#!/usr/bin/env python3
"""Debug view (F6 in the coach): what the models think they see, drawn over the game.

Off until you press F6 (or start the coach with --debug-view); F6 again hides it. Coach HUD v2
only (the default). It draws, over the fight:
  * SWORDS: your blade (cyan) and every enemy blade the vision is tracking (magenta): hilt
    square, tip dot, and a label with the track id, BladeNet's confidence, RangeNet's nearness
    (1 = close) and "coasting" when the blade wasn't seen this reading and the tracker is
    guessing where it went.
  * PLAYERS: the enemy name tags the vision found (a small marker + "tag"), and the red threat
    arrows (enemies locked on to you from off screen; "close" 0-1).
  * POSE: each fighter the pose model finds: its box, its 7 keypoints (head, chest, hips,
    both hands, hilt, tip) joined as a skeleton, the blade type it thinks they hold, its score,
    a player number that stays with the same fighter while they move, and their position
    (box centre at the feet, as fractions of the game area).
  * a small panel: vision readings / s, the pose model in use, its speed, and counts.

The pose model runs only while the view is on (PoseWatch, its own thread, POSE_HZ a second, on
the GPU through TensorRT, like the live design: pose/export.py). It uses the newest
models/fighter_v*/best_fp16.engine. No such engine exists until the fighter model is trained
(Prompt 3c) and exported; until then the panel says so and the rest of the view still works.
--debug-pose-model PATH picks another engine (e.g. the 20-frame trial's, to see the drawing
work; its guesses mean nothing).

Nothing here sends input to the game. Only the standard library and numpy are imported at the
top; cv2 / torch / TensorRT are loaded when the pose model is first needed.
"""
import glob
import math
import pathlib
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent

POSE_HZ = 10              # pose readings a second while the view is on
POSE_MIN_SCORE = 0.30     # keep fighters this sure (pose/export.py's live threshold)
POSE_SIZE = 640           # the engine's input (letterboxed)
ID_MAX_JUMP = 0.12        # a fighter moving less than this (fraction of the width) between readings keeps its number
ID_FORGET_S = 1.0         # a number is freed after this long unseen
KPTS = ("head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip")
SKELETON = ((0, 1), (1, 2), (1, 3), (1, 4), (5, 6))   # head-chest, chest-hips, chest-hands, hilt-tip
CLASS_TEXT = ("katana", "dual katana", "iai", "tachi", "tachi one hand", "tanto", "blade unknown",
              "thrown tanto", "landed tanto")
KP_MIN_VIS = 0.5          # keypoints less visible than this aren't drawn


def find_pose_model(explicit=None):
    """-> path of the pose engine to use, or None. explicit wins; else the newest fighter model's."""
    if explicit:
        p = pathlib.Path(explicit)
        return p if p.exists() else None
    hits = sorted(glob.glob(str(ROOT / "models" / "fighter_v*" / "best_fp16.engine")),
                  key=lambda p: pathlib.Path(p).stat().st_mtime)
    return pathlib.Path(hits[-1]) if hits else None


def letterbox_geom(w, h, size=POSE_SIZE):
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    return r, nw, nh, (size - nw) // 2, (size - nh) // 2


def decode(rows, w, h, size=POSE_SIZE, min_score=POSE_MIN_SCORE):
    """Engine output rows [N, 27] (x1 y1 x2 y2 score class + 7 x (x y vis), letterbox pixels)
    of a w x h frame -> fighters, every position a fraction of the frame:
    [{"box": (x1, y1, x2, y2), "score", "cls", "kps": [(x, y, vis) x 7], "pos": (x, y)}]"""
    rows = np.asarray(rows, np.float32).reshape(-1, 6 + 3 * len(KPTS))
    _, nw, nh, x0, y0 = letterbox_geom(w, h, size)

    def fx(v):
        return float(np.clip((v - x0) / nw, 0.0, 1.0))

    def fy(v):
        return float(np.clip((v - y0) / nh, 0.0, 1.0))
    out = []
    for r in rows[rows[:, 4] >= min_score]:
        box = (fx(r[0]), fy(r[1]), fx(r[2]), fy(r[3]))
        kps = [(fx(r[6 + 3 * k]), fy(r[7 + 3 * k]), float(r[8 + 3 * k])) for k in range(len(KPTS))]
        out.append({"box": box, "score": float(r[4]), "cls": int(round(r[5])), "kps": kps,
                    "pos": ((box[0] + box[2]) / 2, box[3])})
    out.sort(key=lambda d: -d["score"])
    return out


class PlayerIds:
    """Gives each fighter a number that stays while they move (nearest last position, greedy)."""

    def __init__(self):
        self.tracks = {}      # id -> (x, y, last seen)
        self.next = 1

    def assign(self, fighters, t):
        free = dict(self.tracks)
        for f in fighters:
            if f["cls"] >= 7:                 # thrown / landed tanto: not a player
                f["id"] = None
                continue
            x, y = (f["box"][0] + f["box"][2]) / 2, (f["box"][1] + f["box"][3]) / 2
            best = min(free.items(), key=lambda kv: math.hypot(kv[1][0] - x, kv[1][1] - y), default=None)
            if best is not None and math.hypot(best[1][0] - x, best[1][1] - y) <= ID_MAX_JUMP:
                f["id"] = best[0]
                del free[best[0]]
            else:
                f["id"] = self.next
                self.next += 1
            self.tracks[f["id"]] = (x, y, t)
        self.tracks = {k: v for k, v in self.tracks.items() if t - v[2] <= ID_FORGET_S}
        return fighters


def load_engine(path):
    """-> a callable rows = eng(x) (pose/export.py's Engine). Raises with a plain message."""
    import sys
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("the pose engine needs an NVIDIA GPU")
    try:
        import tensorrt as trt
    except ImportError:
        try:
            import tensorrt_bindings as trt
        except ImportError:
            raise RuntimeError("TensorRT isn't installed in this env (setup/requirements-tensorrt.txt)") from None
    sys.path.insert(0, str(ROOT / "pose"))
    from export import Engine
    log = trt.Logger(trt.Logger.WARNING)
    return Engine(trt, pathlib.Path(path).read_bytes(), log)


class PoseWatch(threading.Thread):
    """Runs the pose engine on the newest captured frame while enabled (POSE_HZ a second).
    source: akayuki_vision.ScreenSource (shared with the vision; wait_new / latest).
    engine_loader: path -> callable (tests pass a fake)."""

    def __init__(self, source, model=None, hz=POSE_HZ, engine_loader=load_engine, device="cuda"):
        super().__init__(daemon=True)
        self.device = device      # the engine's inputs live on the GPU; tests use "cpu" with a fake engine
        self.source, self.hz, self.engine_loader = source, hz, engine_loader
        self.model = find_pose_model(model)
        self.wanted = model
        self.on = threading.Event()
        self.halt = threading.Event()
        self.lock = threading.Lock()
        self.ids = PlayerIds()
        self.eng = None
        self.ms = []
        self.result = {"players": [], "t": None}
        if self.model is None:
            self.status = ("no pose model: " + (f"{model} not found" if model else
                           "train and export the fighter model (pose/train.py, pose/export.py)"))
        else:
            self.status = "starting"

    def set_enabled(self, on):
        (self.on.set if on else self.on.clear)()

    def latest(self):
        with self.lock:
            d = dict(self.result)
        ms = sorted(self.ms[-50:])
        d.update(status=self.status, model=self.model.parent.name + "/" + self.model.name if self.model else None,
                 ms=ms[len(ms) // 2] if ms else None)
        return d

    def stop(self):
        self.halt.set()
        self.on.set()

    def run(self):
        if self.model is None:
            return
        seq, period = 0, 1.0 / self.hz
        while not self.halt.is_set():
            if not self.on.wait(0.5):
                continue
            if self.halt.is_set():
                break
            if self.eng is None:
                try:
                    self.eng = self.engine_loader(self.model)
                    self.status = "running"
                except Exception as e:  # noqa: BLE001  (show why in the panel, keep the coach running)
                    self.status = f"pose model failed to load: {e}"
                    return
            t0 = time.perf_counter()
            seq, t, frame, _ = self.source.wait_new(seq)
            if frame is None:
                continue
            try:
                fighters = self.read(frame)
            except Exception as e:  # noqa: BLE001
                self.status = f"pose reading failed: {e}"
                return
            fighters = self.ids.assign(fighters, t if t is not None else time.perf_counter())
            dt = time.perf_counter() - t0
            with self.lock:
                self.result = {"players": fighters, "t": t}
            self.ms = (self.ms + [dt * 1e3])[-200:]
            time.sleep(max(0.0, period - dt))

    def read(self, frame_bgra):
        """BGRA game-area frame -> fighters (decode())"""
        import cv2
        import torch
        h, w = frame_bgra.shape[:2]
        r, nw, nh, x0, y0 = letterbox_geom(w, h)
        lb = np.full((POSE_SIZE, POSE_SIZE, 3), 114, np.uint8)
        lb[y0:y0 + nh, x0:x0 + nw] = cv2.resize(np.ascontiguousarray(frame_bgra[..., 2::-1]), (nw, nh),
                                                interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = torch.from_numpy(lb).to(self.device, non_blocking=True).permute(2, 0, 1)[None].float().div_(255)
        rows = self.eng(x)
        rows = rows.cpu().numpy() if hasattr(rows, "cpu") else np.asarray(rows)
        return decode(rows, w, h)


# ------------------------------------------------------------------ drawing (HUD v2's "debug" layer)
C_OWN = "#39d7e6"
C_EN = "#ff3fd2"
C_POSE = "#7cff6b"
C_TAG = "#ffd54a"
C_THREAT = "#ff4a3d"
C_PANEL = "#f4f1ea"
C_DIM = "#b3ada4"
C_SHADOW = "#08090b"
PANEL = (0.015, 0.625, 0.20, 0.76)  # fractions of the HUD: left side, under the coach panel (ends 0.58), above the chat (0.77)


def _blade(f, ox, oy, gw, gh, hilt, tip, col, label, dashed=False):
    p = f.p
    ax, ay = ox + hilt[0] * gw, oy + hilt[1] * gh
    bx, by = ox + tip[0] * gw, oy + tip[1] * gh
    f.line((ax, ay, bx, by), C_SHADOW, max(3, p(6)))
    if dashed:
        n = 6
        for i in range(0, n, 2):
            f.line((ax + (bx - ax) * i / n, ay + (by - ay) * i / n,
                    ax + (bx - ax) * (i + 1) / n, ay + (by - ay) * (i + 1) / n), col, max(2, p(3)))
    else:
        f.line((ax, ay, bx, by), col, max(2, p(3)))
    s = p(5)
    f.rect(ax - s, ay - s, ax + s, ay + s, "", col, max(1, p(2)))
    f.oval(bx - s, by - s, bx + s, by + s, col, C_SHADOW, 1)
    f.text(bx + p(8), by - p(8), label, p(14), col, "semibold", anchor="sw")


def draw(f, s):
    """Draw the debug view into Frame f from the HUD snapshot s (lv = the live reading)."""
    p, lv, W, H = f.p, s["lv"] or {}, s["W"], s["H"]
    ox, oy, gw, gh = lv.get("rect") or (0, 0, W, H)
    stale = s.get("lv_age") is not None and s["lv_age"] > 0.5
    own, ens = lv.get("own"), lv.get("enemies") or []
    if own and own.get("hilt") and own.get("tip"):
        _blade(f, ox, oy, gw, gh, own["hilt"], own["tip"], C_OWN, "YOU")
    for e in ens:
        if not (e.get("hilt") and e.get("tip")):
            continue
        bits = [f"#{e['id']}" if e.get("id") is not None else "blade", f"{100 * (e.get('conf') or 0):.0f}%"]
        if e.get("near") is not None:
            bits.append(f"near {e['near']:.2f}")
        if e.get("coasting"):
            bits.append("coasting")
        _blade(f, ox, oy, gw, gh, e["hilt"], e["tip"], C_EN, "  ".join(bits), dashed=bool(e.get("coasting")))
    for tag in lv.get("names") or []:
        x, y = ox + tag[0] * gw, oy + tag[1] * gh
        r = p(6)
        f.poly((x, y + r * 2, x - r, y + r * 0.5, x + r, y + r * 0.5), C_TAG, C_SHADOW, 1)
        f.text(x, y - p(2), "tag", p(12), C_TAG, "semibold", anchor="s")
    for th in lv.get("threats") or []:
        x, y = ox + th["x"] * gw, oy + th["y"] * gh
        r = p(14)
        f.oval(x - r, y - r, x + r, y + r, "", C_THREAT, max(2, p(3)))
        f.text(x, y + r + p(4), f"threat  close {th.get('close', 0):.2f}", p(12), C_THREAT, "semibold", anchor="n")
    pose = lv.get("pose") or {}
    players = pose.get("players") or []
    pose_age = (lv["t"] - pose["t"]) if (pose.get("t") is not None and isinstance(lv.get("t"), (int, float))) else None
    for d in players:
        x1, y1, x2, y2 = d["box"]
        X1, Y1, X2, Y2 = ox + x1 * gw, oy + y1 * gh, ox + x2 * gw, oy + y2 * gh
        f.rect(X1, Y1, X2, Y2, "", C_SHADOW, max(3, p(5)))
        f.rect(X1, Y1, X2, Y2, "", C_POSE, max(1, p(2)))
        pts = [(ox + kx * gw, oy + ky * gh, v) for kx, ky, v in d["kps"]]
        for a, b in SKELETON:
            if pts[a][2] >= KP_MIN_VIS and pts[b][2] >= KP_MIN_VIS:
                f.line((pts[a][0], pts[a][1], pts[b][0], pts[b][1]), C_EN if a == 5 else C_POSE, max(2, p(3)))
        r = p(4)
        for kx, ky, v in pts:
            if v >= KP_MIN_VIS:
                f.oval(kx - r, ky - r, kx + r, ky + r, C_POSE, C_SHADOW, 1)
        who = f"P{d['id']}  " if d.get("id") is not None else ""
        kind = CLASS_TEXT[d["cls"]] if 0 <= d["cls"] < len(CLASS_TEXT) else f"class {d['cls']}"
        f.text(X1, Y1 - p(4), f"{who}{kind}  {100 * d['score']:.0f}%", p(14), C_POSE, "semibold", anchor="sw")
        f.text(X1, Y2 + p(4), f"at {d['pos'][0]:.2f}, {d['pos'][1]:.2f}", p(12), C_POSE, anchor="nw")
    # the panel
    x, y = PANEL[0] * W, PANEL[1] * H
    lines = [("DEBUG VIEW  ·  F6 hide", C_PANEL)]
    fps = lv.get("fps")
    lines.append((f"vision {fps:.0f}/s" if fps else "vision: no reading", C_DIM if fps else C_THREAT))
    if stale:
        lines.append((f"reading {s['lv_age']:.1f} s old: positions may be off", C_THREAT))
    lines.append((f"swords: you {'seen' if own else '-'}, enemy {len(ens)}   tags {len(lv.get('names') or [])}"
                  f"   threats {len(lv.get('threats') or [])}", C_DIM))
    if pose:
        if pose.get("model"):
            lines.append((f"pose: {pose['model']}", C_DIM))
        st = pose.get("status") or ""
        if st == "running":
            ms = pose.get("ms")
            lines.append((f"pose: {len(players)} fighter(s)" + (f"   {ms:.0f} ms" if ms else "")
                          + (f"   {pose_age:.1f} s behind" if pose_age is not None and pose_age > 0.3 else ""), C_DIM))
        else:
            lines.append((st, C_THREAT if "fail" in st or "no pose" in st else C_DIM))
    else:
        lines.append(("pose: off (needs the vision and HUD v2)", C_DIM))
    for i, (t, col) in enumerate(lines):
        f.text(x, y + i * p(24), t, p(15), col, "semibold" if i == 0 else "regular")


def demo_live():
    """Fake readings for --demo / --preview --debug-view and the tests (no game, no models)."""
    kp = lambda cx, top, s: [(cx, top + 0.02 * s, 0.95), (cx, top + 0.07 * s, 0.95),           # noqa: E731
                             (cx, top + 0.14 * s, 0.9), (cx - 0.03 * s, top + 0.10 * s, 0.8),
                             (cx + 0.03 * s, top + 0.10 * s, 0.85), (cx + 0.035 * s, top + 0.09 * s, 0.8),
                             (cx + 0.09 * s, top + 0.02 * s, 0.75)]
    return {
        "own": {"tip": (0.30, 0.62), "hilt": (0.45, 0.70), "angle": 0, "len": 0.17},
        "enemies": [{"id": 3, "hilt": (0.535, 0.43), "tip": (0.59, 0.36), "conf": 0.87, "near": 0.71,
                     "coasting": False},
                    {"id": 5, "hilt": (0.765, 0.47), "tip": (0.79, 0.43), "conf": 0.52, "near": 0.24,
                     "coasting": True}],
        "names": [(0.53, 0.29), (0.77, 0.38)],
        "threats": [{"x": 0.3, "y": 0.8, "angle": -2.4, "close": 0.85}],
        "fps": 29.8,
        "pose": {"status": "running", "model": "fighter_v1/best_fp16.engine (demo)", "ms": 6.0, "t": None,
                 "players": [{"id": 1, "cls": 0, "score": 0.91, "box": (0.49, 0.31, 0.58, 0.62),
                              "kps": kp(0.535, 0.31, 2.0), "pos": (0.535, 0.62)},
                             {"id": 2, "cls": 3, "score": 0.64, "box": (0.75, 0.40, 0.79, 0.53),
                              "kps": kp(0.77, 0.40, 0.9), "pos": (0.77, 0.53)}]}}
