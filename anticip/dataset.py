"""Labelled sessions + recorder-v2 attack clips -> frame arrays for training (design 5.3, 14.5).

Each session is decoded once into a cache folder (debug/anticip_cache/<session>_<key>/) of .npy
files: frames uint8 [F, 96, 96, 3] RGB (memory-mapped on later runs, so no JPEG decoding per epoch)
and per-frame targets. Only frames inside attack clips have crops; their targets come from the
session's labels.npz (anticip/labeller.py) at the clip frame's states row.
"""
import hashlib
import json
import pathlib

import numpy as np

from anticip import blades as BL
from anticip import interfaces as I
from anticip.common import AUX_DIM, CACHE, K, PATH_STEPS
import akayuki_recorder as REC  # noqa: E402  (common puts tools/ on the path; iter_clip_shard)

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None

FIELDS = ("clip", "row", "t_ms", "aux", "zone", "tti", "miss", "mask", "swing", "attack", "path", "swing_id", "cond")
CACHE_VERSION = 2               # 2: + cond (own style + opponent sword, anticip/blades.py)


def _fname(field):
    # "aux" is a reserved device name on Windows (AUX): aux.npy would hang the write
    return f"f_{field}.npy"


def _key(session):
    h = hashlib.sha1(f"cache{CACHE_VERSION}".encode())
    for name in ("labels.npz", "pose.npz", "hud.npz", "states.npz"):
        p = session / name
        if p.exists():
            h.update(f"{name}:{p.stat().st_size}:{p.stat().st_mtime_ns}".encode())
    for p in sorted((session / "clips").glob("*.tar")):
        h.update(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def read_clips(session):
    """-> list of (info dict, {frame index: jpeg bytes})"""
    out = []
    for shard in sorted((pathlib.Path(session) / "clips").glob("clips_*.tar")):
        infos, jpgs = {}, {}
        for name, data in REC.iter_clip_shard(shard):     # both packs ("files" and per-clip "zip")
            if name.endswith(".json"):
                infos[name[:-5]] = json.loads(data)
            elif name.endswith(".jpg"):
                clip, fr = name.split("/")
                jpgs.setdefault(clip, {})[int(fr[:-4])] = data
        for name, info in sorted(infos.items()):
            out.append((info, jpgs.get(name, {})))
    return out


def aux_features(pose, hud, rows, boxes):
    """[F, AUX_DIM] for clip frames (states rows + crop boxes (x0, y0, side) in pixels). See common.AUX_COLS."""
    F = len(rows)
    aux = np.zeros((F, AUX_DIM), np.float32)
    b = np.asarray(boxes, np.float64)
    side = np.maximum(b[:, 2], 1)
    centre = b[:, :2] + side[:, None] / 2
    if pose is not None:
        o = pose["opp"][rows].astype(np.float64)
        conf = np.nan_to_num(o[:, :, 2])
        ok = lambda k: np.isfinite(o[:, K[k], :2]).all(1) & (conf[:, K[k]] >= 0.3)
        ch = o[:, K["chest"], :2]
        okc = ok("chest")
        hgt = np.abs(o[:, K["hips"], 1] - o[:, K["head"], 1]) / side
        aux[:, 0] = np.where(ok("hips") & ok("head"), hgt, 0)
        aux[:, 1:3] = np.where(okc[:, None], (ch - centre) / side[:, None], 0)
        for col, k in ((3, "tip"), (5, "hilt")):
            good = (okc & ok(k))[:, None]
            aux[:, col:col + 2] = np.where(good, (o[:, K[k], :2] - ch) / side[:, None], 0)
        aux[:, 9] = (okc & ok("tip")).astype(np.float32)
        me = pose["me"][rows].astype(np.float64)
        mch = me[:, K["chest"], :2]
        okm = np.isfinite(mch).all(1) & (np.nan_to_num(me[:, K["chest"], 2]) >= 0.3) & okc
        aux[:, 11:13] = np.where(okm[:, None], (ch - mch) / side[:, None], 0)
    if hud is not None:
        p = np.asarray(hud.get("opp_poise", np.full(len(hud["t_ms"]), np.nan)), np.float32)[rows]
        aux[:, 7] = np.nan_to_num(p, nan=0)
        aux[:, 8] = np.asarray(hud.get("opp_stagger", np.zeros(len(hud["t_ms"]))))[rows]
        aux[:, 10] = np.isfinite(p).astype(np.float32)
    return np.nan_to_num(aux, nan=0, posinf=0, neginf=0)


def session_cond(lab, rows):
    """[F, COND_DIM]: your style one-hot + opponent sword probabilities at these rows. Labels from
    before labeller 3 have neither: both read as "unknown", which the --cond model is trained to handle."""
    n = len(lab["t_ms"])
    own = lab["own_blade"] if "own_blade" in lab else np.zeros(n, np.int8)
    opp = lab["opp_blade"] if "opp_blade" in lab else BL.one_hot(np.zeros(n, np.int64))
    return BL.cond_vector(own[rows], opp[rows])


def build_session(session, rebuild=False, post=print):
    """-> dict of arrays (frames memory-mapped). Needs labels.npz (run the labeller first)."""
    session = pathlib.Path(session)
    lab_p = session / "labels.npz"
    if not lab_p.exists():
        raise FileNotFoundError(f"{lab_p}: run python -m anticip.labeller {session} first")
    out_dir = CACHE / f"{session.name}_{_key(session)}"
    if (out_dir / "done").exists() and not rebuild:
        d = {f: np.load(out_dir / _fname(f)) for f in FIELDS}
        # frames.npy is sized for every clip frame; a JPEG missing from a clip leaves unused rows at the end.
        # Only the first len(row) belong to the labels (audit X-M2: they didn't line up in concat)
        d["frames"] = np.load(out_dir / "frames.npy", mmap_mode="r")[:len(d["row"])]
        d["session"] = session.name
        return d
    if cv2 is None:
        raise RuntimeError("OpenCV is needed to decode the clip JPEGs")
    lab = dict(np.load(lab_p))
    st = I.load_states(session)
    try:
        pose = I.load_pose(session, len(st["t_ms"]))
    except I.WaitingFor:
        pose = None
    try:
        hud = I.load_hud(session, st)
    except I.WaitingFor:
        hud = None
    swing_id = np.full(len(st["t_ms"]), -1, np.int32)
    e = np.flatnonzero(np.diff(np.r_[0, lab["swing"].astype(np.int8), 0]))
    for k, (s, t) in enumerate(zip(e[::2], e[1::2])):
        swing_id[s:t] = k
    clips = read_clips(session)
    n_fr = sum(len(info["frames"]) for info, _ in clips)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(out_dir / "frames.npy", "w+", np.uint8, (n_fr, 96, 96, 3))
    rows, boxes, clip_of, t_fr = [], [], [], []
    f = 0
    for ci, (info, jpgs) in enumerate(clips):
        # recorder --clip-rate capture: "frames" are grabbed-frame numbers (the JPEG names), "rows" their
        # states.npz row (the last reading at or before them) and "t_ms" their own time; the default
        # (reading) clips have one frame per states row, so frames = rows there
        c_rows = info.get("rows", info["frames"])
        c_t = info.get("t_ms") or [None] * len(c_rows)
        for fr, row, tf, box in zip(info["frames"], c_rows, c_t, info["boxes"]):
            data = jpgs.get(fr)
            if data is None:
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img.shape[:2] != (96, 96):
                img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            frames[f] = img[..., ::-1]                      # recorder writes cv2 BGR -> RGB
            rows.append(row)
            t_fr.append(st["t_ms"][row] if tf is None else tf)
            boxes.append(box)
            clip_of.append(ci)
            f += 1
    frames.flush()
    rows = np.asarray(rows, np.int64)
    t_fr = np.asarray(t_fr, np.int64)
    # a frame between readings is later than its row: shorten its time to contact by the difference; a
    # frame that falls after the contact reading (tti < 0) is no longer an attack frame. Labels, aux and
    # path stay those of the row (at most one reading, ~33 ms, old).
    tti = lab["tti_s"][rows].astype(np.float32) - (t_fr - st["t_ms"][rows]).astype(np.float32) / 1000
    late = np.isfinite(tti) & (tti < 0)
    tti[late] = np.nan
    attack = lab["attack"][rows] & ~late
    d = {"clip": np.asarray(clip_of, np.int32), "row": rows, "t_ms": t_fr,
         "aux": aux_features(pose, hud, rows, boxes),
         "zone": lab["zone"][rows].astype(np.int64), "tti": tti,
         "miss": lab["miss"][rows], "mask": lab["mask"][rows], "swing": lab["swing"][rows],
         "attack": attack, "swing_id": swing_id[rows],
         "path": lab["path"][rows].reshape(len(rows), PATH_STEPS * 2).astype(np.float32),
         "cond": session_cond(lab, rows)}
    for k, v in d.items():
        np.save(out_dir / _fname(k), v)
    (out_dir / "done").write_text(json.dumps({"frames": int(f), "clips": len(clips)}))
    post(f"  cached {session.name}: {f} frames in {len(clips)} clips -> {out_dir}")
    del frames
    return build_session(session, post=post)


def clip_ranges(d):
    """[(first, end)] frame ranges of each clip (frames are stored clip by clip)"""
    c = d["clip"]
    e = np.flatnonzero(np.diff(np.r_[-1, c, -2]))
    return [(int(a), int(b)) for a, b in zip(e[:-1], e[1:])]


def concat(parts):
    """several build_session dicts -> one (frames copied into RAM)"""
    out = {}
    off = 0
    clips = []
    for p in parts:
        clips.append(p["clip"] + off)
        off = int(clips[-1].max()) + 1 if len(p["clip"]) else off
    out["clip"] = np.concatenate(clips)
    for f in FIELDS[1:]:
        out[f] = np.concatenate([p[f] for p in parts])
    # swing ids restart at 0 in every session: offset them, or swing 3 of two sessions is judged as one swing
    # (miss_recall / false_miss_rate, audit X-M3). -1 (no swing) stays -1.
    ids, off = [], 0
    for p in parts:
        s = np.asarray(p["swing_id"])
        ids.append(np.where(s >= 0, s + off, -1).astype(s.dtype))
        off += int(s.max()) + 1 if len(s) and s.max() >= 0 else 0
    out["swing_id"] = np.concatenate(ids) if ids else out["swing_id"]
    out["frames"] = np.concatenate([np.asarray(p["frames"]) for p in parts])
    out["session"] = [p["session"] for p in parts]
    return out
