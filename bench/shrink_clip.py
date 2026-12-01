#!/usr/bin/env python3
"""
AKAYUKI clip shrinker: re-encode a raw bench clip (bench/record_raw.py) smaller, then prove on the
replay bench whether the smaller copy can replace it. It never deletes the original.

    python bench/shrink_clip.py "data/video/raw_20261201_193435.mkv"                       default settings, whole clip
    python bench/shrink_clip.py "<clip>" --settings ffv1,crf8 --limit 600                    try on the first 600 frames
    python bench/shrink_clip.py "<clip>" --limit 600 --drop-copies                           try, then remove the trial copies

Settings (all CPU encoders; NVENC is left out on purpose while the NVIDIA driver freezes stand):
    x264-slow   libx264rgb CRF 0, preset slow     lossless: the same pixels, smaller file
    ffv1        FFV1 level 3, RGB                  lossless: the same pixels, decodes in slices
    crf<N>      libx264rgb CRF N, preset medium    near-lossless (N = 4..18 makes sense): much smaller,
                                                   pixels may move by a few levels
For each copy: file size, encode time, pixel difference (every --stride-th frame), and the bench run
on it next to the bench run on the original: same events? same 0.25 s rows? decode and read p50/p95.
A copy is "can replace the original" only if events and rows are identical (CLAUDE.md: outputs match).
Copies go next to the clip as <clip>__<setting>.mkv (+ .times.npy, .meta.json); results go to
bench/shrink_<clip>.json.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))   # the akayuki_*.py programs
sys.path.insert(0, str(ROOT / "bench"))
import replay_bench as RB  # noqa: E402

FIXED = {
    "x264-slow": ["-c:v", "libx264rgb", "-preset", "slow", "-crf", "0", "-pix_fmt", "bgr24"],
    "ffv1": ["-c:v", "ffv1", "-level", "3", "-slices", "24", "-slicecrc", "0", "-g", "30", "-pix_fmt", "bgr0"],
}
DEFAULT = "x264-slow,ffv1,crf6,crf10,crf14"


def codec_args(name):
    if name in FIXED:
        return FIXED[name]
    if name.startswith("crf") and name[3:].isdigit():
        return ["-c:v", "libx264rgb", "-preset", "medium", "-crf", name[3:], "-pix_fmt", "bgr24"]
    raise SystemExit(f"unknown setting {name!r} (x264-slow, ffv1 or crf<N>)")


def encode(src, dst, name, limit):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if limit:
        cmd += ["-frames:v", str(limit)]
    cmd += ["-an", *codec_args(name), str(dst)]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return time.perf_counter() - t0


def pixel_diff(a, b, limit, stride):
    """max / mean absolute difference (0-255 levels) and share of changed values, every stride-th frame"""
    import cv2
    ca, cb = cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))
    mx, means, changed, n, i = 0, [], [], 0, 0
    try:
        while not limit or i < limit:
            if i % stride:
                if not (ca.grab() and cb.grab()):
                    break
            else:
                oa, fa = ca.read()
                ob, fb = cb.read()
                if not (oa and ob):
                    break
                d = cv2.absdiff(fa, fb)
                mx = max(mx, int(d.max()))
                means.append(float(d.mean()))
                changed.append(float(np.count_nonzero(d)) / d.size)
                n += 1
            i += 1
    finally:
        ca.release()
        cb.release()
    return {"frames_checked": n, "max_levels": mx, "mean_levels": round(float(np.mean(means)), 4) if n else None,
            "share_changed": round(float(np.mean(changed)), 5) if n else None}


def bench_summary(res):
    s = res["stages_ms"]
    return {k: {"p50": s[k]["p50"], "p95": s[k]["p95"]} for k in ("decode (bench only)", "read", "track", "read+track")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="+", help="raw clip (quotes optional)")
    ap.add_argument("--settings", default=DEFAULT)
    ap.add_argument("--limit", type=int, help="only the first N frames (a quick trial)")
    ap.add_argument("--stride", type=int, default=10, help="pixel check on every Nth frame")
    ap.add_argument("--drop-copies", action="store_true", help="remove the copies afterwards (trials)")
    a = ap.parse_args()
    clip = pathlib.Path(" ".join(a.clip))
    times = clip.with_suffix(".times.npy")
    if not clip.exists() or not times.exists():
        sys.exit(f"need {clip} and {times}")
    meta_p = clip.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    names = [s.strip() for s in a.settings.split(",") if s.strip()]
    for n in names:
        codec_args(n)

    print(f"original: {clip.name}  {clip.stat().st_size / 1e9:.2f} GB" + (f"  (first {a.limit} frames)" if a.limit else ""))
    print("bench on the original ...")
    base, base_ev, base_rows = RB.run(clip, a.limit, post=lambda *_: None)
    n_frames = base["frames"]
    orig_bytes = clip.stat().st_size * (n_frames / meta["frames"] if a.limit and meta.get("frames") else 1)
    report = {"clip": clip.name, "frames": n_frames, "limit": a.limit,
              "original": {"gb": round(orig_bytes / 1e9, 3), "estimated_for_limit": bool(a.limit),
                           "bench": bench_summary(base), "outputs": base["outputs"]},
              "copies": {}, "env": base["env"], "date": time.strftime("%Y-%m-%d %H:%M")}

    for name in names:
        dst = clip.with_name(f"{clip.stem}__{name}.mkv")
        print(f"\n[{name}] encoding -> {dst.name} ...")
        enc_s = encode(clip, dst, name, a.limit)
        shutil.copyfile(times, dst.with_suffix(".times.npy"))
        if meta:
            m = dict(meta, video=dst.name, codec=name, shrunk_from=clip.name,
                     frames=n_frames if a.limit else meta.get("frames"))
            dst.with_suffix(".meta.json").write_text(json.dumps(m, indent=1))
        size = dst.stat().st_size
        print(f"[{name}] {size / 1e9:.3f} GB ({orig_bytes / size:.1f}x smaller) in {enc_s:.0f} s; pixel check ...")
        px = pixel_diff(clip, dst, n_frames, a.stride)
        print(f"[{name}] pixels: max {px['max_levels']} levels, mean {px['mean_levels']}, "
              f"{100 * px['share_changed']:.2f}% of values changed; bench ...")
        res, ev, rows = RB.run(dst, a.limit, post=lambda *_: None)
        same_ev = ev == base_ev
        same_rows = rows.shape == base_rows.shape and bool(np.array_equal(np.round(rows, 3), np.round(base_rows, 3)))
        rd = float(np.abs(rows - base_rows).max()) if rows.shape == base_rows.shape else None
        ev_diff = None
        if not same_ev:
            sa, sb = {tuple(e) for e in base_ev}, {tuple(e) for e in ev}
            ev_diff = {"only_original": sorted(sa - sb)[:20], "only_copy": sorted(sb - sa)[:20],
                       "n_only_original": len(sa - sb), "n_only_copy": len(sb - sa)}
        ok = same_ev and same_rows
        report["copies"][name] = {
            "file": dst.name, "gb": round(size / 1e9, 3), "times_smaller": round(orig_bytes / size, 2),
            "encode_seconds": round(enc_s, 1), "pixels": px, "bench": bench_summary(res),
            "outputs": res["outputs"], "events_identical": same_ev, "rows_identical_3dp": same_rows,
            "rows_max_abs_diff": rd, "event_diff": ev_diff, "can_replace_original": ok}
        b = report["copies"][name]["bench"]
        print(f"[{name}] events identical: {same_ev}, rows identical: {same_rows} (max diff {rd}); "
              f"decode p50 {b['decode (bench only)']['p50']} ms, read p50/p95 {b['read']['p50']}/{b['read']['p95']} ms"
              f" -> {'CAN replace the original' if ok else 'can NOT replace the original'}")
        if a.drop_copies:
            for p in (dst, dst.with_suffix(".times.npy"), dst.with_suffix(".meta.json")):
                p.unlink(missing_ok=True)

    out = ROOT / "bench" / (f"shrink_{clip.stem}" + (f"_limit{a.limit}" if a.limit else "") + ".json")
    out.write_text(json.dumps(report, indent=1))
    o = report["original"]["bench"]
    print(f"\noriginal: {report['original']['gb']} GB, decode p50 {o['decode (bench only)']['p50']} ms, "
          f"read p50/p95 {o['read']['p50']}/{o['read']['p95']} ms")
    print(f"{'setting':<11}{'GB':>8}{'smaller':>9}{'encode s':>10}{'px max':>8}{'events':>8}{'rows':>6}{'decode p50':>12}  verdict")
    for n, c in report["copies"].items():
        print(f"{n:<11}{c['gb']:>8.3f}{c['times_smaller']:>8.1f}x{c['encode_seconds']:>10.0f}{c['pixels']['max_levels']:>8}"
              f"{'same' if c['events_identical'] else 'DIFF':>8}{'same' if c['rows_identical_3dp'] else 'DIFF':>6}"
              f"{c['bench']['decode (bench only)']['p50']:>12.2f}  {'can replace' if c['can_replace_original'] else 'keep original'}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
