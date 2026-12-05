#!/usr/bin/env python3
"""Prompt 3c's hand-over to Prompt 6: run a pose model over a recorder-v2 session's video and write
<session>/pose.npz (layout in anticip/interfaces.py), so the labeller and the dataset get both
fighters' 7 keypoints at every states.npz row.

Env: .venv-lab (or .venv-live). Runs on Python 3.13 and 3.15. Sends nothing to the game.

Steps per session:
  1. line up rows and video frames: states row time = t0_pc + t_ms/1000, video frame time = the
     video's .times.npy (same perf_counter clock). Each row takes the nearest frame; a row with no
     frame within --max-gap is left NaN. The video is decoded once, front to back.
  2. run the detector on each needed frame (a frame shared by two rows runs once).
  3. split the fighters (pick_pair): YOUR fighter = the one holding your blade (vision row own_hilt),
     else the one followed so far, else the one the third-person camera keeps near the bottom centre;
     the OPPONENT = the one holding the vision row's main enemy blade (en_hilt), else under the name
     tag, else the one followed so far. Both are picked together as the cheapest pair of DIFFERENT
     fighters, so a blade reaching your body can't make one detection both. Bystanders are dropped.
  4. keypoints below --kpt-conf -> NaN. Where the model has no hilt/tip but the vision row saw that
     blade, the vision row's hilt/tip are used and marked in src_me / src_opp (2 = vision).

Detectors (--model):
  * models/fighter_v<k>/best.pt or best.onnx (Prompt 3c, 7 keypoints, classes = blade types).
    The default is the newest models/fighter_v*/best.pt.
  * --stand-in coco: weights/yolo26n-pose.pt (COCO people) mapped to head, chest, hips, hands; blades
    come from the vision row only. A STAND-IN for smoke tests: the COCO models find few Akayuki
    avatars (docs/pose_labelling.md), so most rows stay NaN. Never train the real net on it.

Extra arrays in pose.npz (the loaders ignore them): src_me / src_opp uint8 [N, 7] (0 none, 1 model,
2 vision row), frame int32 [N] (video frame per row, -1 = none), n_fighters uint8 [N], source (model
file + sha1), video (file name). An existing pose.npz is kept unless --force.

    python -m anticip.pose_pass data/sessions/20261206_1                       # newest fighter model
    python -m anticip.pose_pass data/sessions/20261206_1 --stand-in coco --limit 300
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from anticip import interfaces as I  # noqa: E402
from anticip.common import K, KPTS, MODELS, ROOT  # noqa: E402

KPT_CONF = 0.3            # keypoints below this -> NaN (the labeller's pose_conf is 0.3 too)
BOX_CONF = 0.25           # detections kept from this score
VISION_CONF = 0.5         # confidence given to a hilt/tip taken from the vision row
MAX_GAP_S = 0.05          # a row with no video frame this close stays NaN
ME_HOME = (0.5, 0.62)     # where the third-person camera keeps your fighter (fractions of the frame)
ME_MIN_H = 0.4            # your box >= this share of the frame height: 0.54-0.69 in your 12 labelled frames, others 0.05-0.54
ME_GATE = 1.0             # box heights: your fighter can't jump further than this between rows
OPP_GATE = 1.5            # box heights from the main-enemy anchor to the opponent's box
FOLLOW_S = 0.5            # a fighter followed this long ago still anchors the next pick
BLADE_GATE = 0.6         # box heights from a blade's hilt to the hand of the fighter holding it
MISSING = 1.0             # cost of "not on screen" when picking you and the opponent
TAG_BODY_DY = 0.12        # name tag -> body (akayuki_recorder.TAG_BODY_DY)


# ----------------------------------------------------------------------------- detectors
class Det:
    """one fighter in one frame, frame pixels: box (x0, y0, x1, y1), score, class id, kpts [7, 3]"""
    __slots__ = ("box", "score", "cls", "kpts")

    def __init__(self, box, score, cls, kpts):
        self.box = np.asarray(box, np.float64)
        self.score, self.cls = float(score), int(cls)
        self.kpts = np.asarray(kpts, np.float64)

    @property
    def height(self):
        return max(self.box[3] - self.box[1], 1.0)


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def _device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class FighterModel:
    """Prompt 3c's fighter model (.pt or .onnx through Ultralytics). Fighter classes only, class-agnostic NMS."""

    def __init__(self, path, imgsz=1280, conf=BOX_CONF):
        sys.path.insert(0, str(ROOT / "pose"))
        import common as PC  # pose/common.py: sets YOLO_AUTOINSTALL off before ultralytics loads
        from ultralytics import YOLO
        PC.quiet_ultralytics()
        self.fighter_ids = set(PC.FIGHTER_IDS)
        self.m = YOLO(str(path), task="pose")
        self.imgsz, self.conf, self.dev = imgsz, conf, _device()
        self.source = f"{pathlib.Path(path).relative_to(ROOT) if pathlib.Path(path).is_relative_to(ROOT) else path} sha1 {_sha1(path)}"

    def __call__(self, bgr):
        r = self.m.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.dev,
                           agnostic_nms=True)[0]
        if r.boxes is None or not len(r.boxes) or r.keypoints is None:
            return []
        kp = r.keypoints.data.cpu().numpy()                 # [n, 7, 3] x, y, conf
        out = []
        for b, s, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(), kp):
            if int(c) in self.fighter_ids and k.shape == (len(KPTS), 3):
                out.append(Det(b, s, c, k))
        return out


class CocoStandIn:
    """COCO person pose (17 points) -> head, chest, hips, hands; hilt/tip left empty (the vision row fills them)."""

    def __init__(self, weights=None, imgsz=1280, conf=BOX_CONF):
        sys.path.insert(0, str(ROOT / "pose"))
        import common as PC
        from ultralytics import YOLO
        PC.quiet_ultralytics()
        w = pathlib.Path(weights) if weights else PC.weight("yolo26n-pose.pt")
        self.m = YOLO(str(w))
        self.imgsz, self.conf, self.dev = imgsz, conf, _device()
        self.source = f"STAND-IN COCO {w.name} sha1 {_sha1(w)}"

    @staticmethod
    def map_coco(k17):
        """[17, 3] COCO -> [7, 3] ours (a mean point takes the lower confidence of its parts)"""
        out = np.zeros((len(KPTS), 3))

        def put(name, ids):
            p = k17[ids]
            out[K[name], :2] = p[:, :2].mean(0)
            out[K[name], 2] = p[:, 2].min()
        put("head", [0])
        put("chest", [5, 6])
        put("hips", [11, 12])
        put("left_hand", [9])
        put("right_hand", [10])
        return out

    def __call__(self, bgr):
        r = self.m.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.dev, classes=[0])[0]
        if r.boxes is None or not len(r.boxes) or r.keypoints is None:
            return []
        kp = r.keypoints.data.cpu().numpy()
        return [Det(b, s, 0, self.map_coco(k)) for b, s, k in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), kp)]


def newest_fighter_model():
    def version(p):
        v = p.parent.name.rsplit("_v", 1)[-1]
        return int(v) if v.isdigit() else -1
    cands = sorted(MODELS.glob("fighter_v*/best.pt"), key=version)
    return cands[-1] if cands else None


# ----------------------------------------------------------------------------- rows <-> frames
def rows_to_frames(st_abs, times, max_gap_s=MAX_GAP_S):
    """nearest video frame per states row (perf_counter seconds both); -1 where none is within max_gap_s"""
    times = np.asarray(times, np.float64)
    if not len(times):
        return np.full(len(st_abs), -1, np.int64)
    j = np.clip(np.searchsorted(times, st_abs), 1, max(len(times) - 1, 1))
    if len(times) > 1:
        j = np.where(np.abs(times[j - 1] - st_abs) <= np.abs(times[j] - st_abs), j - 1, j)
    else:
        j = np.zeros(len(st_abs), np.int64)
    return np.where(np.abs(times[j] - st_abs) <= max_gap_s, j, -1).astype(np.int64)


def iter_frames(video, wanted):
    """yield (frame index, BGR) for the sorted unique indices in `wanted`, decoding the video once"""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"can't open {video}")
    try:
        cur = -1
        for idx in wanted:
            while cur < idx - 1:                    # skip without converting the pixels
                if not cap.grab():
                    return
                cur += 1
            ok, bgr = cap.read()
            if not ok:
                return
            cur += 1
            yield idx, bgr
    finally:
        cap.release()


# ----------------------------------------------------------------------------- who is who
def _box_dist(det, pt):
    """distance from a point to the box (0 inside), in that fighter's box heights"""
    x0, y0, x1, y1 = det.box
    dx = max(x0 - pt[0], 0.0, pt[0] - x1)
    dy = max(y0 - pt[1], 0.0, pt[1] - y1)
    return float(np.hypot(dx, dy)) / det.height


def _grip_dist(det, pt, kpt_conf=KPT_CONF):
    """distance from a blade's hilt to the hand / hilt points of a fighter, in its box heights
    (the box distance when the model has none of them): the blade belongs to the fighter holding it"""
    k = det.kpts[[K["hilt"], K["left_hand"], K["right_hand"]]]
    k = k[k[:, 2] >= kpt_conf]
    if not len(k):
        return _box_dist(det, pt)
    return float(np.hypot(*(k[:, :2] - pt).T).min()) / det.height


def _centre(det, kpt_conf=KPT_CONF):
    c = det.kpts[K["chest"]]
    if c[2] >= kpt_conf:
        return c[:2]
    x0, y0, x1, y1 = det.box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2])


def _holds(det, pt):
    """how well `pt` (a blade's hilt) fits as this fighter's blade: near a hand / hilt point, or inside the body box"""
    return min(_grip_dist(det, pt), _box_dist(det, pt) + 0.15)


def _follow(det, prev):
    return float(np.hypot(*(_centre(det) - prev))) / det.height


def me_cost(det, own_hilt, prev, wh):
    """cost of `det` being YOUR fighter (None = can't be): your blade's hilt, else where you were, else the
    spot the third-person camera keeps you. The camera sits close behind you, so a small far-away
    fighter is never you (a blade on screen can overlap them)."""
    if det.height < ME_MIN_H * wh[1]:
        return None
    if own_hilt is not None:
        c = _holds(det, own_hilt)
        if c <= BLADE_GATE:
            return c
    if prev is not None:
        c = _follow(det, prev)
        return c if c <= ME_GATE else None
    if own_hilt is not None:
        return None
    c = _box_dist(det, np.array([ME_HOME[0] * wh[0], ME_HOME[1] * wh[1]]))
    return c + 0.5 if c <= 0.5 else None


def opp_cost(det, en_hilt, anchor, prev):
    """cost of `det` being the opponent (None = can't be): the main enemy's blade, else the name tag, else where it was"""
    if en_hilt is not None:
        c = _holds(det, en_hilt)
        if c <= BLADE_GATE:
            return c
    if anchor is not None:
        c = _box_dist(det, anchor)
        if c <= OPP_GATE:
            return c + 0.25
    if prev is not None:
        c = _follow(det, prev)
        return c + 0.5 if c <= ME_GATE else None
    return None


def pick_pair(dets, own_hilt, prev_me, en_hilt, anchor, prev_opp, wh):
    """(your index, opponent index), either None: the cheapest pair of different fighters, so one blade
    near both bodies (a swing reaching you) can't put both of you on the same detection"""
    cm = [me_cost(e, own_hilt, prev_me, wh) for e in dets]
    co = [opp_cost(e, en_hilt, anchor, prev_opp) for e in dets]
    best, pair = 2 * MISSING, (None, None)
    for i in [None] + list(range(len(dets))):
        ci = MISSING if i is None else cm[i]
        if ci is None:
            continue
        for j in [None] + list(range(len(dets))):
            cj = MISSING if j is None else co[j]
            if cj is None or (j is not None and j == i):
                continue
            if ci + cj < best:
                best, pair = ci + cj, (i, j)
    return pair


def _vis_point(row, vi, cols, scale):
    if all(c in vi for c in cols):
        x, y = float(row[vi[cols[0]]]), float(row[vi[cols[1]]])
        if np.isfinite(x) and np.isfinite(y) and (x != 0 or y != 0):
            return np.array([x * scale[0], y * scale[1]])
    return None


def vision_anchors(row, vi, wh):
    """(own hilt, own tip, enemy hilt, enemy tip, opponent anchor) in pixels from one vision row (fractions)"""
    seen = lambda c: c in vi and float(row[vi[c]]) > 0
    own_h = _vis_point(row, vi, ("own_hilt_x", "own_hilt_y"), wh) if seen("own_seen") else None
    own_t = _vis_point(row, vi, ("own_tip_x", "own_tip_y"), wh) if seen("own_seen") else None
    en_h = _vis_point(row, vi, ("en_hilt_x", "en_hilt_y"), wh) if seen("en_seen") else None
    en_t = _vis_point(row, vi, ("en_tip_x", "en_tip_y"), wh) if seen("en_seen") else None
    anchor = None
    if en_h is not None and en_t is not None:
        anchor = (en_h + en_t) / 2
    elif seen("tag_count"):
        tag = _vis_point(row, vi, ("tag_x", "tag_y"), wh)
        if tag is not None:
            anchor = tag + np.array([0.0, TAG_BODY_DY * wh[1]])
    return own_h, own_t, en_h, en_t, anchor


# ----------------------------------------------------------------------------- the pass
def assign(rows_frame, dets_by_frame, st, wh, frame_wh, kpt_conf=KPT_CONF, vision_blades=True):
    """-> me, opp float32 [N, 7, 3] (game-area pixels, NaN = not found), src_me, src_opp uint8 [N, 7], n_fighters"""
    n = len(rows_frame)
    me = np.full((n, len(KPTS), 3), np.nan, np.float32)
    opp = np.full_like(me, np.nan)
    src_me = np.zeros((n, len(KPTS)), np.uint8)
    src_opp = np.zeros_like(src_me)
    n_f = np.zeros(n, np.uint8)
    vi = {c: i for i, c in enumerate(st["vis_cols"] or [])}
    t = st["t_ms"] / 1000.0
    sx, sy = wh[0] / frame_wh[0], wh[1] / frame_wh[1]          # frame pixels -> game-area pixels
    prev_me = prev_opp = None                                    # (time, chest in frame pixels)
    for r in range(n):
        own_h, own_t, en_h, en_t, anchor = vision_anchors(st["vis"][r], vi, frame_wh)
        f = rows_frame[r]
        dets = dets_by_frame.get(int(f), []) if f >= 0 else []
        n_f[r] = min(len(dets), 255)
        pm = prev_me[1] if prev_me is not None and t[r] - prev_me[0] <= FOLLOW_S else None
        po = prev_opp[1] if prev_opp is not None and t[r] - prev_opp[0] <= FOLLOW_S else None
        km, ko = pick_pair(dets, own_h, pm, en_h, anchor, po, frame_wh) if f >= 0 else (None, None)
        for k, out, src, blades in ((km, me, src_me, (own_h, own_t)), (ko, opp, src_opp, (en_h, en_t))):
            if k is not None:
                kp = dets[k].kpts
                good = kp[:, 2] >= kpt_conf
                out[r, good, 0] = kp[good, 0] * sx
                out[r, good, 1] = kp[good, 1] * sy
                out[r, good, 2] = kp[good, 2]
                src[r, good] = 1
            if vision_blades and f >= 0 and (k is not None or out is opp):
                # your blade only goes on a found fighter; the enemy blade alone is still the opponent's
                for name, p in zip(("hilt", "tip"), blades):
                    j = K[name]
                    if p is not None and src[r, j] == 0:
                        out[r, j] = (p[0] * sx, p[1] * sy, VISION_CONF)
                        src[r, j] = 2
        if km is not None:
            prev_me = (t[r], _centre(dets[km]))
        if ko is not None:
            prev_opp = (t[r], _centre(dets[ko]))
    return me, opp, src_me, src_opp, n_f


def pose_session(session, detector=None, video=None, force=False, max_gap_s=MAX_GAP_S, limit=None,
                 kpt_conf=KPT_CONF, vision_blades=True, post=print, times=None):
    """run `detector` (a callable BGR -> [Det]) over the session video and write <session>/pose.npz"""
    session = pathlib.Path(session)
    out_p = session / "pose.npz"
    if out_p.exists() and not force:
        post(f"  {session.name}: pose.npz exists (keep it, or --force to replace it)")
        return out_p
    st = I.load_states(session)
    if st["t0_pc"] is None:
        raise ValueError(f"{session}: states.npz has no t0_pc, can't line it up with a video")
    video = pathlib.Path(video) if video else I.find_video(session, st["t0_pc"])
    if video is None:
        raise FileNotFoundError(f"{session}: no data/video/*.mp4|.mkv whose .times.npy covers this session "
                                f"(give it with --video)")
    if times is None:
        tp = video.with_name(video.stem + ".times.npy")
        if not tp.exists():
            raise FileNotFoundError(f"{tp.name}: the video's frame times are needed to line it up")
        times = np.load(tp)
    if detector is None:
        m = newest_fighter_model()
        if m is None:
            raise I.WaitingFor("Prompt 3c", "the fighter pose model (models/fighter_v<k>/best.pt)",
                               "Finish the pose labels and run pose/train.py, or use --stand-in coco for a smoke test.")
        detector = FighterModel(m)
    wh = st["meta"].get("capture", {}).get("game_area")
    import cv2
    cap = cv2.VideoCapture(str(video))
    frame_wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    if not frame_wh[0]:
        raise RuntimeError(f"can't open {video}")
    wh = tuple(int(v) for v in wh) if wh else frame_wh
    st_abs = st["t0_pc"] + st["t_ms"] / 1000.0
    rows_frame = rows_to_frames(st_abs, times, max_gap_s)
    if limit:
        rows_frame[limit:] = -1
    wanted = np.unique(rows_frame[rows_frame >= 0])
    post(f"  {session.name}: {len(wanted)} frames of {video.name} for {int((rows_frame >= 0).sum())}/"
         f"{len(rows_frame)} rows ({getattr(detector, 'source', type(detector).__name__)})")
    dets, ms = {}, []
    t_start = time.perf_counter()
    for i, (idx, bgr) in enumerate(iter_frames(video, wanted)):
        t0 = time.perf_counter()
        dets[int(idx)] = detector(bgr)
        ms.append((time.perf_counter() - t0) * 1000)
        if i and i % 500 == 0:
            post(f"    {i}/{len(wanted)} frames, {i / (time.perf_counter() - t_start):.1f}/s")
    rows_frame[~np.isin(rows_frame, list(dets))] = -1          # frames the decoder never reached
    me, opp, src_me, src_opp, n_f = assign(rows_frame, dets, st, wh, frame_wh, kpt_conf, vision_blades)
    I.save_npz(out_p, t_ms=st["t_ms"].astype(np.int32), wh=np.array(wh, np.int32), me=me, opp=opp,
               src_me=src_me, src_opp=src_opp, frame=rows_frame.astype(np.int32), n_fighters=n_f,
               source=np.array(getattr(detector, "source", type(detector).__name__)), video=np.array(video.name))
    rep = summary(me, opp, src_me, src_opp, ms)
    (session / "pose_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    post(f"  {session.name}: pose.npz, rows with your chest {rep['me_chest']:.0%}, opponent chest "
         f"{rep['opp_chest']:.0%}, opponent tip {rep['opp_tip']:.0%} (model {rep['opp_tip_model']:.0%}); "
         f"detector p50 {rep['det_ms_p50']:.0f} / p95 {rep['det_ms_p95']:.0f} ms")
    return out_p


def summary(me, opp, src_me, src_opp, ms):
    n = max(len(me), 1)
    has = lambda a, k: float(np.isfinite(a[:, K[k], 0]).sum()) / n
    return {"rows": len(me), "me_chest": has(me, "chest"), "opp_chest": has(opp, "chest"),
            "opp_head": has(opp, "head"), "opp_hips": has(opp, "hips"), "opp_tip": has(opp, "tip"),
            "opp_tip_model": float((src_opp[:, K["tip"]] == 1).sum()) / n,
            "opp_tip_vision": float((src_opp[:, K["tip"]] == 2).sum()) / n,
            "det_ms_p50": float(np.percentile(ms, 50)) if ms else 0.0,
            "det_ms_p95": float(np.percentile(ms, 95)) if ms else 0.0, "frames": len(ms)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="write pose.npz (Prompt 3c -> 6) for recorder-v2 sessions")
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--model", help="fighter model .pt/.onnx (default: newest models/fighter_v*/best.pt)")
    ap.add_argument("--stand-in", choices=["coco"], help="COCO person pose instead of the fighter model (smoke test only)")
    ap.add_argument("--video", help="the session video (default: found by its .times.npy)")
    ap.add_argument("--imgsz", type=int, default=1280, help="detector input size (default 1280: fighters are small at 640)")
    ap.add_argument("--max-gap", type=float, default=MAX_GAP_S, help="seconds between a row and its frame before it's NaN")
    ap.add_argument("--limit", type=int, help="only the first N rows (quick checks)")
    ap.add_argument("--no-vision-blades", action="store_true", help="don't fill missing hilt/tip from the vision row")
    ap.add_argument("--force", action="store_true", help="replace an existing pose.npz")
    a = ap.parse_args(argv)
    det = None
    if a.stand_in:
        det = CocoStandIn(imgsz=a.imgsz)
    elif a.model:
        det = FighterModel(a.model, imgsz=a.imgsz)
    for s in a.sessions:
        pose_session(s, det, a.video, force=a.force, max_gap_s=a.max_gap, limit=a.limit,
                     vision_blades=not a.no_vision_blades)


if __name__ == "__main__":
    main()
