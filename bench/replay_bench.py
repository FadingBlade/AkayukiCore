#!/usr/bin/env python3
"""
AKAYUKI replay bench (design 12.1): runs the current vision pipeline (FrameReader.read +
Tracker.feed, see bench/stages.py) over a recorded session video, as fast as it goes, and
reports p50 / p95 per stage. Also saves what the pipeline produced (events + one row per 0.25 s
coach tick) so a speed change can be checked for "outputs match".

    python replay_bench.py data/heldout/session_20261126_011156.mp4      (held-out session, moved there in task 5d)
    python replay_bench.py <video> --split            also time the parts of read (prep, rules, BladeNet, RangeNet)
    python replay_bench.py <video> --limit 600        first 600 frames only (quick try)
    python replay_bench.py <video> --out bench/after.json

Results are merged into the --out file (default bench/baseline.json) under
videos/<video name>/<py3.13|py3.15>[+split]; full event lists go to bench/runs/.

NOTE: session videos are 960 wide, so FrameReader._prep takes its PyTorch area-resize path. Live
frames (2552-2560 wide) take the OpenCV INTER_AREA path instead, so these numbers are not live
timings. bench/record_raw.py records a native-resolution clip for that (task 1c).
"""
import argparse
import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))   # the akayuki_*.py programs
sys.path.insert(0, str(ROOT / "bench"))
import akayuki_timing as T  # noqa: E402
import stages as S  # noqa: E402

TICK = 0.25          # s: the coach's state-row period (4 rows/s)


def env_info():
    import torch
    import cv2
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "opencv": cv2.__version__, "numpy": np.__version__,
            "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    info["cpu"] = platform.processor()
    return info


def run(video, limit=None, split=False, post=print, record_dir=None, hud=True, clip_crop="main", clip_rate="reading",
        clip_pack="zip"):
    video = pathlib.Path(video)
    times = np.load(video.with_suffix(".times.npy"))
    if limit:
        times = times[:limit]
    rec = None
    if record_dir is not None:
        import akayuki_recorder as R
        meta = R.session_meta(control_mode="bench", game_version="bench")
        meta["bench_video"] = video.name
        rec = R.Recorder(record_dir, meta, vis_hz=30, clip_crop=clip_crop, clip_rate=clip_rate,
                         clip_pack=clip_pack)
    pipe = S.Pipeline(split=split, recorder=rec, hud=hud)
    timer = T.StageTimer(keep_all=True)
    events, rows = [], []
    t_first = float(times[0])
    next_tick = t_first + TICK
    n, w0 = 0, time.perf_counter()
    for i, t, rgb, bgr, dec_ms in S.frames(video, times):
        while t >= next_tick:                       # coach ticks that ended before this frame
            rows.append(pipe.snapshot())
            next_tick += TICK
        _, ms = pipe.step(rgb, t, bgr)
        timer.add("decode (bench only)", dec_ms)
        for k, v in ms.items():
            timer.add(k, v)
        timer.add("read+track", ms["read"] + ms["track"])
        if rec is not None:
            timer.add("read+track+record", ms["read"] + ms["track"] + ms["record"])
            if "clip tap" in ms:
                timer.add("record+tap", ms["record"] + ms["clip tap"])
        for et, kind in pipe.take_all_events():
            events.append([round(et - t_first, 3), kind])
            if rec is not None and kind != "clash":      # the coach hands the recorder the same events
                rec.event(et, kind)
        n = i + 1
        if n % 1000 == 0:
            post(f"  {n}/{len(times)} frames, {n / (time.perf_counter() - w0):.0f} frames/s")
    rows.append(pipe.snapshot())
    wall = time.perf_counter() - w0
    rec_sum = None
    if rec is not None:
        c0 = time.perf_counter()
        rec_sum = rec.close()
        rec_sum["close_s"] = round(time.perf_counter() - c0, 2)
    rows = np.asarray(rows, np.float32)
    rows_q = np.round(rows, 3)
    out = {
        "video": video.name,
        "frames": n,
        "frame_size": list(rgb.shape[1::-1]) if n else None,
        "video_seconds": round(float(times[n - 1] - t_first), 2) if n else 0,
        "wall_seconds": round(wall, 1),
        "split": split,
        "pipeline": pipe.info(),
        "env": env_info(),
        "stages_ms": timer.summary(),
        "outputs": {
            "events": len(events),
            "event_counts": {k: sum(1 for e in events if e[1] == k) for k in sorted({e[1] for e in events})},
            "events_sha1": hashlib.sha1(json.dumps(events).encode()).hexdigest()[:12],
            "rows": int(len(rows)),
            "rows_sha1_3dp": hashlib.sha1(rows_q.tobytes()).hexdigest()[:12],
        },
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    if rec_sum is not None:
        out["recorder"] = rec_sum
    return out, events, rows


def table(res):
    lines = [f"{'stage':<22}{'p50 ms':>9}{'p95 ms':>9}{'mean':>9}{'max':>9}{'n':>8}"]
    for name, s in res["stages_ms"].items():
        if s.get("n"):
            lines.append(f"{name:<22}{s['p50']:>9.2f}{s['p95']:>9.2f}{s['mean']:>9.2f}{s['max']:>9.1f}{s['n']:>8}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="+", help="video path (quotes optional: a path with spaces is joined back)")
    ap.add_argument("--split", action="store_true", help="also time the parts of FrameReader.read")
    ap.add_argument("--limit", type=int, help="only the first N frames")
    ap.add_argument("--out", default=str(ROOT / "bench" / "baseline.json"))
    ap.add_argument("--record", action="store_true", help="also run recorder v2 (tasks 5a-5c) per frame")
    ap.add_argument("--no-hud", action="store_true", help="HUD readers (tools/hud.py, Prompt 4) off: the 'before' run")
    ap.add_argument("--clip-crop", choices=("main", "steady", "hold"), default="main", help="with --record: clip crop mode")
    ap.add_argument("--clip-rate", choices=("reading", "capture"), default="reading", help="with --record: clip frame rate")
    ap.add_argument("--clip-pack", choices=("zip", "files"), default="zip", help="with --record: clip JPEGs per clip zip / per tar member")
    ap.add_argument("--rec-tag", default="", help="with --record: extra name for the run folder / result key")
    a = ap.parse_args(argv)
    a.video = " ".join(a.video)
    key = f"py{'.'.join(platform.python_version().split('.')[:2])}" + ("+split" if a.split else "") +         (f"+limit{a.limit}" if a.limit else "") + ("+nohud" if a.no_hud else "")
    rsuf = ""
    if a.record:
        rsuf = "".join(f"+{x}" for x in (a.clip_crop if a.clip_crop != "main" else "",
                                         "cap" if a.clip_rate == "capture" else "",
                                         "files" if a.clip_pack == "files" else "", a.rec_tag) if x)
    rec_dir = None
    if a.record:
        rec_dir = pathlib.Path(a.out).parent / "runs" / f"rec_{pathlib.Path(a.video).stem}_{key}{rsuf}"
        if rec_dir.exists():
            import shutil
            shutil.rmtree(rec_dir)
        rec_dir.parent.mkdir(parents=True, exist_ok=True)

    res, events, rows = run(a.video, a.limit, a.split, record_dir=rec_dir, hud=not a.no_hud,
                            clip_crop=a.clip_crop, clip_rate=a.clip_rate, clip_pack=a.clip_pack)
    print(f"\n{res['video']}: {res['frames']} frames {res['frame_size']}, "
          f"{res['video_seconds']} s of video in {res['wall_seconds']} s  (Python {res['env']['python']})")
    print(f"pipeline: {res['pipeline']}")
    print(table(res))
    o = res["outputs"]
    print(f"outputs: {o['events']} events {o['event_counts']}  events_sha1 {o['events_sha1']}  "
          f"{o['rows']} rows  rows_sha1 {o['rows_sha1_3dp']}")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() else {}
    data.setdefault("about", "p50/p95 ms per stage from bench/replay_bench.py; 960-wide session "
                             "video (PyTorch resize path), not live 2560-wide frames")
    slot = data.setdefault("videos", {}).setdefault(pathlib.Path(a.video).stem, {})
    prev = slot.get(key)                # without --record: the same run last time
    if a.record:
        print(f"recorder: {res['recorder']}")
        key += "+rec"                   # stored apart; compared with the run WITHOUT the recorder
    key += rsuf                        # clip modes / --rec-tag: stored apart too
    if prev:
        same = prev["outputs"]["events_sha1"] == o["events_sha1"] and \
            prev["outputs"]["rows_sha1_3dp"] == o["rows_sha1_3dp"]
        print(f"outputs vs previous run in {out.name} [{key}]: {'MATCH' if same else 'DIFFERENT'}")
    slot[key] = res
    out.write_text(json.dumps(data, indent=1))
    runs = out.parent / "runs"
    runs.mkdir(exist_ok=True)
    stem = f"{pathlib.Path(a.video).stem}_{key}"
    (runs / f"{stem}_events.json").write_text(json.dumps(events))
    print(f"saved {out}  (events: {runs / (stem + '_events.json')})")


if __name__ == "__main__":
    main()
