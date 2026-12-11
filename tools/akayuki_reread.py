#!/usr/bin/env python3
"""
AKAYUKI re-reader - redo the blade readings of recorded sessions with the CURRENT vision.

While the coach records, it saves the game footage (data/video/session_<time>.mp4 plus
the exact time of every frame) next to the session data (data/sessions/session_<time>.npz). When
BladeNet gets better (more labels, self-training), run this and your old sessions get the
better readings too, so all your history trains the sword model, not just new sessions.

    python tools/akayuki_reread.py            every session whose video was read with an older BladeNet
    python tools/akayuki_reread.py --all      every session that has a video
    python tools/akayuki_reread.py --session 20261125_133353

Only the blade columns are replaced (your blade, enemy blades, tracking, gap, clashes). The
kill feed, death screen, red flash and threat arrows were read at full resolution live and
are kept. The first re-read keeps the original readings as "vision_live" in the same file.
"""
import argparse
import hashlib
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_vision as V  # noqa: E402
import akayuki_paths as P  # noqa: E402
import akayuki_videoread as VR  # noqa: E402

DATA_DIR = P.SESSIONS
VIDEO_DIR = P.VIDEO
BLADE_COLS = [c for c in V.VIS_COLS if c.startswith(("own_", "en_", "en2_", "tag"))] + \
    ["blade_gap", "clash", "staggered", "weakened", "safe_zone"]


def net_tag():
    """what the readings were made with: BladeNet + RangeNet versions and the record's width
    (a session is read again when any of them changes, so new columns get filled too)"""
    parts = []
    for name, p in (("bladenet", P.BLADE_NET), ("range", P.RANGE_NET)):
        parts.append(f"{name}-{hashlib.sha1(p.read_bytes()).hexdigest()[:10]}" if p.exists() else f"no-{name}")
    return "_".join(parts) + f"_vis{V.VIS_DIM}"


def reread_rows(video, times, tick_pc, post=print):
    """Feed the video through FrameReader + Tracker in its original timing and take one row
    per coach tick (everything the vision saw since the previous tick).
    -> ([n, VIS_DIM], how many ticks the readable video covers). A video that was cut off is read
    only up to the cut (VR.open_video); the ticks after it are not covered."""
    cap = VR.open_video(video, post)
    reader, tr = V.FrameReader(), V.Tracker()
    rows = np.zeros((len(tick_pc), V.VIS_DIM), np.float32)
    k, i, t0 = 0, 0, time.perf_counter()
    last_t = None
    while k < len(tick_pc):
        ok, f = cap.read()
        t = times[i] if (ok and i < len(times)) else None
        while k < len(tick_pc) and (t is None or t > tick_pc[k]):
            rows[k] = tr.snapshot()          # this tick's readings are all in
            k += 1
        if t is None:
            break
        tr.feed(t, reader.read(np.ascontiguousarray(f[..., ::-1]), t=t))
        last_t = t
        i += 1
        if i % 600 == 0:
            post(f"    {i}/{len(times)} frames ({i / (time.perf_counter() - t0):.0f}/s)")
    # ticks after the last frame read (a cut-off video): only stale snapshots, not readings
    # (also when the index calls the video complete: it can hold fewer frames than its times file, and ticks
    # after the last frame keep their live readings either way)
    covered = int(np.searchsorted(tick_pc, last_t, side="right")) if last_t is not None else 0
    return rows, covered


def reread(npz, force=False, post=print):
    stamp = npz.stem.replace("session_", "")
    video = VIDEO_DIR / f"session_{stamp}.mp4"
    tfile = video.with_suffix(".times.npy")
    if not video.exists() or not tfile.exists():
        return "no video"
    d = dict(np.load(npz))
    if "tick_pc" not in d or "vision" not in d:
        return "no tick times (recorded before videos were saved)"
    tag = net_tag()
    if not force and str(d.get("reread_tag", "")) == tag:
        return "already read with this BladeNet"
    post(f"  {npz.name}: reading {video.name} ...")
    new, covered = reread_rows(video, np.load(tfile), d["tick_pc"], post)
    live = V.upgrade_rows(d.get("vision_live", d["vision"]))
    if live is None or len(live) != len(new):
        return "vision rows don't line up"
    out = live.copy()
    for c in BLADE_COLS:          # past a cut-off end of the video: the live readings stay
        out[:covered, V.VI[c]] = new[:covered, V.VI[c]]
    d.setdefault("vision_live", d["vision"])
    d["vision"] = out
    d["reread_tag"] = np.array(tag)
    tmp = npz.with_name(f".reread_tmp_{npz.name}")   # not session_*.npz: a leftover is never read as a session
    np.savez_compressed(tmp, **d)
    tmp.replace(npz)
    own = (out[:, V.VI["own_seen"]] > 0.3).mean() * 100
    en = (out[:, V.VI["en_seen"]] > 0.3).mean() * 100
    return f"updated ({len(out)} ticks; your blade seen {own:.0f}%, enemy blades {en:.0f}%)"


def main():
    ap = argparse.ArgumentParser(description="redo old sessions' blade readings from their video")
    ap.add_argument("--all", action="store_true", help="also sessions already read with this BladeNet")
    ap.add_argument("--session", help="just this one (its time stamp, e.g. 20261125_133353)")
    a = ap.parse_args()
    files = sorted(DATA_DIR.glob("session_*.npz"))
    if a.session:
        files = [f for f in files if a.session in f.name]
    if not files:
        print("No sessions found in data/.")
        return
    n = 0
    for f in files:
        r = reread(f, force=a.all)
        print(f"{f.name}: {r}")
        n += r.startswith("updated")
    print(f"\n{n} session(s) updated." + ("  Retrain to use them:  python tools/akayuki_coach.py --train-only"
                                         if n else ""))


if __name__ == "__main__":
    main()
