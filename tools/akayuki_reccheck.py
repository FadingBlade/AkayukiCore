#!/usr/bin/env python3
"""
AKAYUKI recorder v2 checker (Prompt 5): reloads everything a recorder-v2 session wrote and
compares the sizes with design 8.1, scaled to the session's real length and reading rate.

    python tools/akayuki_reccheck.py                       every data/sessions/<date>_<n>/ folder
    python tools/akayuki_reccheck.py data/sessions/20261202_1
    python tools/akayuki_reccheck.py <folder> --json out.json

Checks: states.npz arrays (dtypes, one row per reading, time only goes forward, keys unpack to
KEY_NAMES, events inside the session), meta.json (every field the recorder promises, game version
and control mode set), every tar shard opens and every clip JPEG decodes to 96x96 with frame
indices inside the session, every hard frame decodes with its .json. Exit code 1 if anything fails.

Design 8.1 sizes are per 30 minutes: states.npz ~2.7 MB (test 6: 60 readings/s, 14 float16
columns + 1 byte of action bits), clips 300-500 MB for real crops (170 MB synthetic), hard frames
20-60 MB, meta under 1 KB. Here the vision row has VIS_DIM columns at the real reading rate, so
the states budget is scaled by (rows x bytes per row) against test 6's.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import akayuki_paths as P  # noqa: E402
import akayuki_recorder as REC  # noqa: E402  (unpack_keys: one bit order for states.npz keys)

META_KEYS = ("recorder", "game_version", "control_mode", "settings", "sensitivity", "px_per_count",
             "aim_dot_profile", "models", "capture", "keys", "readings", "duration_s", "date")
# the fixed settings CLAUDE.md wants recorded (assets/recorder_profile.json "settings")
REQUIRED_SETTINGS = ("text_size", "aim_dot", "tanto_outline", "chat_bubbles", "invert_look", "invert_swing")
T6_ROWS = 30 * 60 * 60            # test 6: 30 min at 60/s
T6_BYTES_ROW = 14 * 2 + 1         # 14 float16 + 1 byte of action bits
T6_MB = 2.7


def check(folder, verbose=True):
    import cv2
    folder = pathlib.Path(folder)
    out = {"folder": str(folder), "fail": [], "warn": []}
    fail, warn = out["fail"].append, out["warn"].append

    # ---- meta.json
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except Exception as e:
        meta = {}
        fail(f"meta.json: {e}")
    for k in META_KEYS:
        if k not in meta:
            fail(f"meta.json: no '{k}'")
    for k in ("game_version", "control_mode"):
        if meta and not meta.get(k):
            fail(f"meta.json: {k} not set (CLAUDE.md: tag every session)")
    if meta:
        miss = [k for k in REQUIRED_SETTINGS if k not in (meta.get("settings") or {})]
        if miss:
            fail(f"meta.json: settings without {', '.join(miss)} (CLAUDE.md fixed settings; add them to "
                 "assets/recorder_profile.json)")
    prof = meta.get("aim_dot_profile")
    if meta and (meta.get("aim_dot_calibrated") is False or not isinstance(prof, dict) or not prof.get("colors")):
        warn("aim dot not calibrated for this session (the dot finder used its built-in colours): "
             "run tools/akayuki_dot_calib.py with your current dot (CLAUDE.md: never assume its colour)")

    # ---- states.npz
    n = 0
    st_arr = {}
    try:
        d = np.load(folder / "states.npz")
        t, vis, keys, mouse, iv = d["t_ms"], d["vis"], d["keys"], d["mouse"], d["intervention"]
        names = list(d["key_names"])
        n = len(t)
        st_arr["t_ms"] = t
        if vis.dtype != np.float16 or vis.ndim != 2:
            fail(f"vis: {vis.dtype} {vis.shape}, want float16 [N, cols]")
        if len(d["vis_cols"]) != vis.shape[1]:
            fail("vis_cols doesn't match vis width")
        if keys.dtype != np.uint8 or keys.shape != (n, (len(names) + 7) // 8):
            fail(f"keys: {keys.dtype} {keys.shape}, want uint8 [{n}, {(len(names) + 7) // 8}]")
        if not (len(vis) == len(keys) == len(mouse) == len(iv) == n):
            fail(f"row counts differ: t {n}, vis {len(vis)}, keys {len(keys)}, mouse {len(mouse)}, intervention {len(iv)}")
        if n > 1 and (np.diff(t) < 0).any():
            fail("t_ms goes backwards")
        if not np.isfinite(vis.astype(np.float32)).all():
            fail("vis has inf/nan")
        held = REC.unpack_keys(keys, len(names))
        if meta and names != meta.get("keys"):
            fail("key_names differ from meta.json keys")
        ev_t = d["ev_t_ms"]
        if len(ev_t) and n and ((ev_t < -5000) | (ev_t > int(t[-1]) + 5000)).any():
            warn("some events lie more than 5 s outside the readings")
        dt = np.diff(t) if n > 1 else np.zeros(0)
        out["states"] = {
            "rows": n, "cols": int(vis.shape[1]), "seconds": round(float(t[-1]) / 1000, 1) if n else 0,
            "rate_hz": round((n - 1) / (t[-1] / 1000), 2) if n > 1 and t[-1] > 0 else None,
            "gap_ms_p50_p95_max": [float(np.percentile(dt, 50)), float(np.percentile(dt, 95)), int(dt.max())] if len(dt) else None,
            "key_share": {k: round(float(held[:, j].mean()), 3) for j, k in enumerate(names)} if n else {},
            "mouse_abs_counts": [int(np.abs(mouse[:, 0]).sum()), int(np.abs(mouse[:, 1]).sum())],
            "intervention_rows": int(iv.sum()), "events": int(len(ev_t)),
            "bytes": (folder / "states.npz").stat().st_size}
        if meta.get("readings") not in (None, n):
            fail(f"meta readings {meta.get('readings')} != states rows {n}")
    except Exception as e:
        fail(f"states.npz: {type(e).__name__}: {e}")

    # ---- clips
    cdir = folder / "clips"
    clips, cframes, cbytes, bad = 0, 0, 0, 0
    for shard in sorted(cdir.glob("clips_*.tar")) if cdir.exists() else []:
        cbytes += shard.stat().st_size
        try:
            members = list(REC.iter_clip_shard(shard))     # both packs: "files" and per-clip "zip"
            jpgs = {}
            for mname, data in members:
                if mname.endswith(".jpg"):
                    jpgs.setdefault(mname.split("/")[0], []).append(data)
            for mname, data in members:
                if not mname.endswith(".json"):
                    continue
                info = json.loads(data)
                name = mname[:-5]
                clips += 1
                fr = info["frames"]
                # rate "capture": frames = grabbed-frame numbers (JPEG names), rows = states rows
                rows = info.get("rows", fr)
                if "rows" in info:
                    if not (len(rows) == len(fr) == len(info.get("t_ms", [])) == len(info["boxes"])):
                        fail(f"{shard.name}/{name}: frames / rows / t_ms / boxes differ in length")
                    if any(b <= a for a, b in zip(fr, fr[1:])) or any(b < a for a, b in zip(rows, rows[1:])):
                        fail(f"{shard.name}/{name}: frame numbers or rows out of order")
                    if n and "t_ms" in st_arr and any(
                            abs(int(st_arr["t_ms"][r]) - tm) > 200 for r, tm in zip(rows, info["t_ms"])):
                        fail(f"{shard.name}/{name}: a frame's t_ms is over 200 ms from its states row")
                if n and (min(rows) < 0 or max(rows) >= n):
                    fail(f"{shard.name}/{name}: frame index outside 0..{n - 1}")
                if any(not (rows[0] <= c[0] <= rows[-1]) for c in info["contacts"]):
                    fail(f"{shard.name}/{name}: contact outside the clip")
                got = jpgs.get(name, [])
                if len(got) != len(fr):
                    fail(f"{shard.name}/{name}: {len(got)} JPEGs for {len(fr)} frames")
                for jb in got:
                    img = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
                    cframes += 1
                    if img is None or img.shape[:2] != (info["size"], info["size"]):
                        bad += 1
        except Exception as e:
            fail(f"{shard.name}: {type(e).__name__}: {e}")
    if bad:
        fail(f"clips: {bad} JPEGs don't decode to the clip size")
    if meta and clips != meta.get("clips", {}).get("n", clips):
        fail(f"clips: {clips} in the shards, meta.json says {meta['clips']['n']}")
    out["clips"] = {"clips": clips, "frames": cframes, "bytes": cbytes,
                    "frames_per_clip": round(cframes / clips, 1) if clips else 0}

    # ---- hard frames
    hdir = folder / "hard_frames"
    hn, hbytes = 0, 0
    for jp in sorted(hdir.glob("hard_*.jpg")) if hdir.exists() else []:
        hbytes += jp.stat().st_size
        img = cv2.imread(str(jp))
        side = jp.with_suffix(".json")
        if img is None or not side.exists():
            fail(f"{jp.name}: doesn't decode or has no .json")
            continue
        try:
            info = json.loads(side.read_text())
            size = info["size"]
        except (ValueError, KeyError, TypeError) as e:
            fail(f"{side.name}: unreadable ({type(e).__name__})")
            continue
        if [img.shape[1], img.shape[0]] != size:
            fail(f"{jp.name}: size {img.shape[1]}x{img.shape[0]} != {info['size']}")
        hn += 1
    out["hard_frames"] = {"n": hn, "bytes": hbytes}
    out["meta_bytes"] = (folder / "meta.json").stat().st_size if (folder / "meta.json").exists() else 0

    # ---- sizes against 8.1, per 30 minutes of this session
    secs = out.get("states", {}).get("seconds") or 0
    if secs > 0:
        k30 = 1800.0 / secs
        st = out["states"]
        rows30 = st["rows"] * k30
        budget = T6_MB * rows30 * (st["cols"] * 2 + 2) / (T6_ROWS * T6_BYTES_ROW)
        out["per_30_min"] = {
            "states_MB": round(st["bytes"] * k30 / 1e6, 2),
            "states_budget_MB": round(budget, 2),
            "clips_MB": round(cbytes * k30 / 1e6, 1), "clips_budget_MB": [300, 500],
            "hard_frames_MB": round(hbytes * k30 / 1e6, 1), "hard_budget_MB": [20, 60],
            "meta_bytes": out["meta_bytes"]}
        p = out["per_30_min"]
        if p["states_MB"] > 2 * p["states_budget_MB"]:
            warn(f"states.npz {p['states_MB']} MB / 30 min, over twice the scaled 8.1 figure {p['states_budget_MB']} MB")
        if p["clips_MB"] > 500:
            warn(f"clips {p['clips_MB']} MB / 30 min, over the 300-500 MB budget")
        if p["hard_frames_MB"] > 60:
            warn(f"hard frames {p['hard_frames_MB']} MB / 30 min, over 20-60 MB")
    if verbose:
        report(out)
    return out


def report(o):
    print(f"\n{o['folder']}")
    st = o.get("states")
    if st:
        print(f"  states.npz  {st['rows']} rows x {st['cols']} cols, {st['seconds']} s at {st['rate_hz']}/s, "
              f"{st['bytes'] / 1e6:.2f} MB; gap ms p50/p95/max {st['gap_ms_p50_p95_max']}; "
              f"{st['events']} events; mouse |counts| {st['mouse_abs_counts']}")
    c = o["clips"]
    print(f"  clips       {c['clips']} clips, {c['frames']} JPEGs ({c['frames_per_clip']}/clip), {c['bytes'] / 1e6:.1f} MB")
    print(f"  hard frames {o['hard_frames']['n']}, {o['hard_frames']['bytes'] / 1e6:.1f} MB;  meta.json {o['meta_bytes']} bytes")
    p = o.get("per_30_min")
    if p:
        print(f"  per 30 min: states {p['states_MB']} MB (8.1 scaled: {p['states_budget_MB']} MB) | "
              f"clips {p['clips_MB']} MB (300-500) | hard frames {p['hard_frames_MB']} MB (20-60) | "
              f"meta {p['meta_bytes']} B (8.1: < 1 KB; this one also lists columns, keys and model hashes)")
    for w in o["warn"]:
        print(f"  WARN {w}")
    for f in o["fail"]:
        print(f"  FAIL {f}")
    print(f"  -> {'OK, everything reloads' if not o['fail'] else 'FAILED'}")


HELDOUT_STAMPS = ("20261126_011156",)
# every glob a training / labelling script uses to find sessions or session videos (task 5d)
TRAIN_GLOBS = [
    ("akayuki_coach.py (load_frames, key_usage, all_session_events, labels)", "SESSIONS", "session_*.npz"),
    ("akayuki_duel.py train", "SESSIONS", "session_*.npz"),
    ("akayuki_agent.py train", "SESSIONS", "session_*.npz"),
    ("akayuki_night.py (sessions)", "SESSIONS", "session_*.npz"),
    ("akayuki_reread.py", "SESSIONS", "session_*.npz"),
    ("akayuki_night.py (videos)", "VIDEO", "session_*.mp4"),
    ("akayuki_bladenet.py (self frames from session videos)", "VIDEO", "session_*.mp4"),
    ("akayuki_bladenet.py (video list default)", "VIDEO", "*.mp4"),
    ("pose/sample_frames.py (raw clips)", "VIDEO", "raw_*.mk*"),
    ("pose/sample_frames.py (recorder-v2 folders)", "SESSIONS", "*/*.mp4"),
    ("pose/sample_frames.py (legacy videos)", "VIDEO", "session_*.mp4"),
]


def heldout_listing():
    """-> True if no training glob reaches a held-out session and data/heldout/ has its files"""
    ok = True
    print(f"held-out sessions {HELDOUT_STAMPS} in {P.HELDOUT}:")
    for s in HELDOUT_STAMPS:
        for ext in (".npz", ".mp4", ".times.npy"):
            f = P.HELDOUT / f"session_{s}{ext}"
            print(f"  {'ok ' if f.exists() else 'MISSING'} {f.name}")
            ok &= f.exists()
    for name, base, pat in TRAIN_GLOBS:
        hits = sorted(getattr(P, base).glob(pat))
        bad = [h.name for h in hits if any(s in h.name for s in HELDOUT_STAMPS)]
        print(f"  {'LEAK' if bad else 'ok  '} {name}: data/{base.lower()}/{pat} -> {len(hits)} files"
              + (f" incl. {bad}" if bad else ""))
        ok &= not bad
    print("-> held-out session excluded from every training glob" if ok else "-> FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--json", help="also write the results here")
    ap.add_argument("--heldout", action="store_true", help="task 5d: list every training glob, check none reaches data/heldout")
    a = ap.parse_args()
    if a.heldout:
        sys.exit(0 if heldout_listing() else 1)
    folders = [pathlib.Path(f) for f in a.folders] or \
        sorted(f for f in P.SESSIONS.glob("*_*") if f.is_dir() and (f / "states.npz").exists())
    if not folders:
        sys.exit("no recorder-v2 sessions found (data/sessions/<date>_<n>/states.npz)")
    res = [check(f) for f in folders]
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    sys.exit(1 if any(r["fail"] for r in res) else 0)


if __name__ == "__main__":
    main()
