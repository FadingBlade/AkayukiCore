#!/usr/bin/env python3
"""
AKAYUKI raw clip recorder (task 1c): a short clip of the game area at NATIVE resolution
(2552x1377-ish inside borderless 2560x1440), lossless, for the replay bench. The coach's session
videos are shrunk to 960 wide, which sends them down a different resize path in
FrameReader._prep than live frames; a raw clip lets the bench time the live path.

Sends no input to the game (it only grabs the screen, like coach mode).

    .venv-live\\Scripts\\python bench\\record_raw.py                       2 minutes, 30 frames/s
    .venv-live\\Scripts\\python bench\\record_raw.py --seconds 60 --lock-on
    then:  python replay_bench.py "data/video/raw_<time>.mkv"

Before recording: Roblox borderless 2560x1440 at 180 fps, TEXT SIZE 100%, your own aim dot,
TANTO OUTLINE on, invert look/swing off. Play ~2 minutes in the PvE arena. Ctrl+C stops early.

Output in data/video/: raw_<time>.mkv (libx264rgb, CRF 0 = lossless RGB, so the colour rules
see exact pixels), raw_<time>.times.npy (perf_counter time per frame, like the coach's
recorder) and raw_<time>.meta.json (settings, game version, control mode, drops).
Lossless 1440p is large (measured: 10.5 GB for 2 minutes, ~5 GB per minute) and needs CPU; if frames drop
(printed at the end), try --codec nvenc (NVENC lossless, 4:4:4) or --hz 20.
--codec ffv1 is also lossless and ~1.3x smaller. Near-lossless (CRF 14) was 5.4x smaller but changed
the bench's events, so it is not offered here; bench/shrink_clip.py tests that for a clip.

Shrink right after recording (footage for labelling, Prompt 3; NOT for bench clips):
    .venv-live\\Scripts\\python bench\\record_raw.py --shrink crf14               keep both files
    .venv-live\\Scripts\\python bench\\record_raw.py --shrink crf14 --drop-raw    keep only the copy
--shrink encodes raw_<time>__<setting>.mkv with bench/shrink_clip.py's settings (crf14: measured
1.95 GB instead of 10.5 GB for 2 minutes, ~100 s to encode on the CPU) plus its own .times.npy and
.meta.json. --drop-raw then deletes the lossless original, but only after checking the copy has
the same frame count and its first and last frames decode. The bench needs lossless clips
(crf14 changed its events), so don't use --drop-raw on a clip meant for the bench.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))   # the akayuki_*.py programs
sys.path.insert(0, str(ROOT / "bench"))

CODECS = {
    "x264rgb": ["-c:v", "libx264rgb", "-preset", "ultrafast", "-crf", "0", "-pix_fmt", "bgr24"],
    # lossless too, 1.3x smaller than x264rgb ultrafast on the 2-minute clip (8.0 vs 10.5 GB) and
    # encoded 80 frames/s on 24 threads offline (bench/shrink_clip.py); not yet tried while playing
    "ffv1": ["-c:v", "ffv1", "-level", "3", "-slices", "24", "-slicecrc", "0", "-g", "30", "-pix_fmt", "bgr0"],
    "nvenc": ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "lossless", "-pix_fmt", "yuv444p"],
}


def _frames(path):
    """(frame count, first and last frame decode) of a video, read with OpenCV"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok_first = cap.read()[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(n - 1, 0))
        ok_last = cap.read()[0]
        return n, bool(ok_first and ok_last)
    finally:
        cap.release()


def shrink(video, meta, setting, drop_raw):
    """encode <video>__<setting>.mkv (+ .times.npy, .meta.json); with drop_raw, delete the
    original only if the copy has the same number of frames and decodes. -> the copy's path"""
    import shrink_clip
    dst = video.with_name(f"{video.stem}__{setting}.mkv")
    print(f"shrinking ({setting}) -> {dst.name} ...")
    enc_s = shrink_clip.encode(video, dst, setting, None)
    shutil.copyfile(video.with_suffix(".times.npy"), dst.with_suffix(".times.npy"))
    dst.with_suffix(".meta.json").write_text(json.dumps(
        dict(meta, video=dst.name, codec=setting, shrunk_from=video.name), indent=1))
    raw_gb, copy_gb = video.stat().st_size / 1e9, dst.stat().st_size / 1e9
    print(f"copy: {copy_gb:.2f} GB instead of {raw_gb:.2f} GB ({raw_gb / max(copy_gb, 1e-9):.1f}x smaller) in {enc_s:.0f} s")
    if not drop_raw:
        return dst
    n_raw, ok_raw = _frames(video)
    n_copy, ok_copy = _frames(dst)
    if n_copy != n_raw or not ok_copy:
        print(f"NOT deleting the original: the copy has {n_copy} frames (original {n_raw}), "
              f"decodes: {ok_copy}. Both files are kept.")
        return dst
    video.unlink()
    for p in (video.with_suffix(".times.npy"), video.with_suffix(".meta.json")):
        p.unlink(missing_ok=True)              # the copy has its own
    note = dict(meta, video=dst.name, codec=setting, shrunk_from=video.name,
                raw_deleted=f"{time.strftime('%Y-%m-%d %H:%M')} after a {n_copy}-frame check")
    dst.with_suffix(".meta.json").write_text(json.dumps(note, indent=1))
    print(f"deleted the lossless original ({raw_gb:.2f} GB freed); kept {dst.name}")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--hz", type=float, default=30, help="frames per second to keep (the vision reads 30/s)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--codec", choices=sorted(CODECS), default="x264rgb")
    ap.add_argument("--game-version", default="1.4.6")
    ap.add_argument("--lock-on", action="store_true", help="you play with lock-on (Q) for this clip")
    ap.add_argument("--note", default="PvE arena")
    ap.add_argument("--tags", nargs="*", default=[], help='meta.json tags, e.g. christmas "main arena" night')
    ap.add_argument("--shrink", metavar="SETTING", help="after recording, encode a smaller copy (crf14, ffv1, x264-slow)")
    ap.add_argument("--drop-raw", action="store_true", help="with --shrink: delete the lossless original once the copy checks out")
    a = ap.parse_args()
    if a.drop_raw and not a.shrink:
        sys.exit("--drop-raw needs --shrink")
    if a.shrink:
        import shrink_clip
        shrink_clip.codec_args(a.shrink)           # unknown setting: stop before recording

    import akayuki_vision as V
    import akayuki_paths as P
    import imageio_ffmpeg

    out_dir = P.VIDEO
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("raw_%Y%m%d_%H%M%S")
    video = out_dir / f"{stem}.mkv"

    src = V.ScreenSource(a.monitor, hz=max(60, int(a.hz)))
    src.start()
    print("waiting for the first frame ...")
    seq, t, arr, rect = src.wait_new(0, timeout=5)
    if arr is None:
        src.stop()
        sys.exit(f"no frame from the screen grabber ({src.error})")
    h, w = arr.shape[:2]
    print(f"game area {w}x{h} via {src.backend}; recording {a.seconds:.0f} s at {a.hz:g}/s -> {video}")

    proc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(a.hz), "-i", "-",
         *CODECS[a.codec], str(video)],
        stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    q, wake, done = deque(), threading.Event(), threading.Event()
    stats = {"written": 0, "dropped_queue": 0, "size_changed": 0}

    def writer():
        while not (done.is_set() and not q):
            if not q:
                wake.wait(0.1)
                wake.clear()
                continue
            proc.stdin.write(np.ascontiguousarray(q.popleft()[..., :3]).tobytes())
            stats["written"] += 1
    th = threading.Thread(target=writer, daemon=True)
    th.start()

    times = []
    period = 1.0 / a.hz
    t_end = time.perf_counter() + a.seconds
    nxt = time.perf_counter()
    try:
        while time.perf_counter() < t_end:
            nxt += period
            seq, t, arr, _ = src.wait_new(seq)
            if arr is None:
                continue
            if arr.shape[:2] != (h, w):
                stats["size_changed"] += 1           # window resized: frame skipped
            elif len(q) >= 16:
                stats["dropped_queue"] += 1          # encoder too slow
            else:
                q.append(arr)
                times.append(t)
                wake.set()
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            elif d < -period:
                nxt = time.perf_counter()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        src.stop()
        done.set()
        wake.set()
        th.join()
        proc.stdin.close()
        proc.wait()

    np.save(out_dir / f"{stem}.times.npy", np.asarray(times, np.float64))
    meta = {"video": video.name, "width": w, "height": h, "hz": a.hz, "frames": len(times),
            "codec": a.codec, "backend": src.backend, "game_version": a.game_version,
            "control_mode": "lock-on" if a.lock_on else "free", "note": a.note, "tags": a.tags,
            "settings": {"text_size": "100%", "aim_dot": "custom (own)", "tanto_outline": True,
                         "invert_look_swing": False, "display": "borderless 2560x1440", "fps_cap": 180},
            **stats, "date": time.strftime("%Y-%m-%d %H:%M")}
    (out_dir / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {video} ({len(times)} frames; dropped {stats['dropped_queue']}, "
          f"size changes {stats['size_changed']})")
    if a.shrink:
        copy = shrink(video, meta, a.shrink, a.drop_raw)
        if a.drop_raw and not video.exists():
            video = copy
    try:
        shown = video.relative_to(pathlib.Path.cwd())
    except ValueError:
        shown = video
    print(f'bench it:  python replay_bench.py "{shown}"')


if __name__ == "__main__":
    main()
