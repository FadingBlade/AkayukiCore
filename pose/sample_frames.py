#!/usr/bin/env python3
"""Pick varied frames for labelling the 'fighter' pose model (Prompt 3, task 3a). Env: .venv-lab.

Raw native-resolution recordings come first (data/video/raw_*.mkv and any video in
data/sessions/<date>_<n>/). The 960-wide legacy session MP4s and your already-labelled BladeNet
frames (data/blade_frames, hilt/tip from labels.json) can be mixed in. The held-out session
20261126_011156 is never used.

How "varied" is chosen:
  1. candidates every --every seconds of each video (at most --per-video per video, spread evenly);
     menus, the desktop and death screens are dropped (bottom-bar check);
  2. each candidate gets a small look descriptor: colour (hue weighted by saturation),
     brightness and saturation histograms of the scene (HUD rows cut off), which separates
     maps and times of day, plus how many fighters it shows (name tags + BladeNet blades);
  3. greedy farthest-point selection on those descriptors, so each new frame is the one least
     like everything picked so far, with: at most --max-share of the set from one video,
     at least --min-gap seconds between two frames of one video, at most --empty-share of frames
     with no fighter found, and --want TAG=N to force at least N frames with a tag.
Outfits and Christmas skins can't be told apart by colour statistics. Tag those clips in their
meta.json ("tags": ["christmas"]) and ask for them with --want christmas=80.

    python pose/sample_frames.py                           # 600 frames -> data/pose/
    python pose/sample_frames.py --n 20 --out data/pose_trial --per-video 60 --blade-frames 4
    python pose/sample_frames.py --want christmas=80 --blade-frames 100
    python pose/sample_frames.py --videos "data/video/raw_*.mkv" "data/video/ext_*.mp4"   # * works in PowerShell too
    python pose/sample_frames.py --no-external             # leave other people's clips out

Other people's footage (data/video/ext_*.mp4 / .mkv, shared with permission) is part of the default
set when the clip has a .meta.json (game version, permission note). Its frames are Lanczos-upscaled
to --upscale-external wide (default 2560) so fighters have the size they have in your live frames;
your own footage is only upscaled with --upscale-to.

Output: <out>/frames/*.jpg (native resolution, JPEG q95; a 2552x1432 frame is ~0.5-1 MB, so 600
frames are well under 1 GB) and <out>/sample.json (where each frame came from, its tags,
the game version, control mode and recording settings from the clip's meta.json).
"""
import argparse
import glob
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

import numpy as np

# FFmpeg's own messages (e.g. "Invalid NAL unit size ... partial file" on a video whose end is cut
# off) go straight to the console. OpenCV's prebuilt FFmpeg plugin only reads its log level from
# the environment the process started with (setting it here, before import cv2, had no effect on
# Windows, tested 2 Dec), so start once more with it set. Unreadable frames are counted and
# reported by scan_video instead.
if __name__ == "__main__" and "OPENCV_FFMPEG_LOGLEVEL" not in os.environ:
    import subprocess
    child = subprocess.Popen([sys.executable, *sys.argv], env=dict(os.environ, OPENCV_FFMPEG_LOGLEVEL="-8"))
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:      # Ctrl+C reaches the child too; wait for it to stop
            pass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402

import cv2  # noqa: E402


def is_external(path):
    """someone else's clip (data/video/ext_*), shared with permission"""
    return pathlib.Path(path).name.startswith("ext_")


def expand(patterns):
    """--videos entries: paths or * patterns (PowerShell passes * to Python unexpanded)"""
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p)) if glob.has_magic(p) else [p]
        if not hits:
            print(f"no video matches {p}")
        out += [h for h in hits if not h.endswith((".json", ".npy"))]
    return out


def default_videos(external=True):
    vids = sorted(glob.glob(str(C.P.VIDEO / "raw_*.mkv")) + glob.glob(str(C.P.VIDEO / "raw_*.mp4")))
    for ext in ("mkv", "mp4"):
        vids += sorted(glob.glob(str(C.P.SESSIONS / "*" / f"*.{ext}")))
    vids += sorted(glob.glob(str(C.P.VIDEO / "session_*.mp4")))
    if external:
        for ext in ("mp4", "mkv"):
            for v in sorted(glob.glob(str(C.P.VIDEO / f"ext_*.{ext}"))):
                if pathlib.Path(v).with_suffix(".meta.json").exists():
                    vids.append(v)
                else:
                    print(f"{pathlib.Path(v).name}: no .meta.json (permission, game version), skipped")
    # a clip and its shrunk copy (raw_<time>__crf14.mkv, bench/record_raw.py --shrink) are the
    # same footage: keep one of them, the original while it exists
    out, seen = [], set()
    for v in sorted((pathlib.Path(v) for v in vids), key=lambda p: ("__" in p.stem, str(p))):
        key = (v.parent, v.stem.split("__")[0])
        if key in seen or C.is_heldout(v):
            continue
        seen.add(key)
        out.append(v)
    return out


def describe(rgb):
    """look descriptor of the scene (no HUD): 12 hue bins weighted by saturation, 6 brightness
    bins, 4 saturation bins -> 22 numbers that sum to ~3"""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb[int(0.06 * h):int(0.86 * h)], (160, 72), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    s = hsv[:, 1] / 255.0
    hue = np.histogram(hsv[:, 0], 12, (0, 180), weights=s)[0]
    hue = hue / max(float(s.sum()), 1e-6)
    val = np.histogram(hsv[:, 2], 6, (0, 256))[0] / len(hsv)
    sat = np.histogram(hsv[:, 1], 4, (0, 256))[0] / len(hsv)
    return np.concatenate([hue, val, sat]).astype(np.float32)


class Counter:
    """fighters visible in a frame, from the coach's own reader: name tags + BladeNet blades"""

    def __init__(self):
        import akayuki_vision as V
        self.reader = V.FrameReader()

    def __call__(self, rgb):
        try:
            r = self.reader.read(np.ascontiguousarray(rgb))
        except Exception:
            return 0
        return max(len(r.get("names") or []), len(r.get("enemies") or []))


def scan_video(path, every, per_video, count, post):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if n <= 0:
        post(f"  {path.name}: can't read, skipped")
        return []
    tpath = path.with_suffix(".times.npy")
    times = np.load(tpath) if tpath.exists() else None
    step = max(1, round(every * fps))
    idx = list(range(0, n, step))
    if len(idx) > per_video:
        idx = [idx[round(i)] for i in np.linspace(0, len(idx) - 1, per_video)]
    meta = C.video_meta(path)
    tags = C.video_tags(meta)
    out, dropped, unreadable = [], 0, []
    t0 = time.perf_counter()
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            unreadable.append(i)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not C.is_gameplay(rgb):
            dropped += 1
            continue
        t_rel = i / fps
        if times is not None and i < len(times):
            t_rel = float(times[i] - times[0])
        out.append({"kind": "video", "source": path.name, "frame": i, "t": round(t_rel, 3),
                    "tags": tags, "width": bgr.shape[1], "height": bgr.shape[0],
                    "busy": count(rgb), "feat": describe(rgb)})
    post(f"  {path.name}: {len(out)} gameplay candidates, {dropped} menu/death/desktop frames "
         f"dropped ({time.perf_counter() - t0:.0f} s)")
    if unreadable:
        post(f"    {len(unreadable)} of {len(idx)} sampled frames could not be read (from frame "
             f"{unreadable[0]} of {n}): the file is probably cut off there; the frames before it are used")
    cap.release()
    return out


def scan_blade_frames(limit, count, post, rng):
    """your hand-labelled BladeNet frames (labels.json 'done' and labelled by you)"""
    lab = json.loads((C.P.FRAMES / "labels.json").read_text(encoding="utf-8"))["frames"]
    names = [k for k, v in lab.items() if v.get("done") and v.get("source", "you") == "you"
             and not C.is_heldout(k) and (C.P.FRAMES / k).exists()]
    rng.shuffle(names)
    names = names[:max(limit * 6, limit)]
    out = []
    for k in names:
        bgr = cv2.imread(str(C.P.FRAMES / k))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not C.is_gameplay(rgb):
            continue
        stem = k.split("_")[0]
        out.append({"kind": "blade_frame", "source": k, "frame": None, "t": None,
                    "tags": ["blade_frames", stem, "v1.4.2"], "width": bgr.shape[1],
                    "height": bgr.shape[0], "busy": count(rgb), "feat": describe(rgb)})
    post(f"  data/blade_frames: {len(out)} labelled candidates (of {len(lab)} in labels.json)")
    return out


def select(cands, n, max_share, min_gap, empty_share, want, blade_limit, rng):
    """greedy farthest-point selection with the caps described at the top"""
    if not cands:
        return []
    F = np.stack([c["feat"] for c in cands])
    F = (F - F.mean(0)) / (F.std(0) + 1e-3)
    busy = np.array([min(c["busy"], 4) for c in cands], np.float32)
    F = np.concatenate([F, busy[:, None] * 0.75], 1)       # more fighters = a bit further apart
    cap_src = max(1, math.ceil(n * max_share))
    cap_empty = math.floor(n * empty_share)
    chosen, per_src, n_empty, n_blade = [], {}, 0, 0
    dist = np.full(len(cands), np.inf, np.float32)
    taken = np.zeros(len(cands), bool)

    def allowed(i):
        c = cands[i]
        if taken[i]:
            return False
        if per_src.get(c["source"] if c["kind"] == "video" else "blade_frames", 0) >= \
                (blade_limit if c["kind"] == "blade_frame" else cap_src):
            return False
        if c["busy"] == 0 and n_empty >= cap_empty:
            return False
        if c["kind"] == "video":
            for j in chosen:
                d = cands[j]
                if d["source"] == c["source"] and abs(d["t"] - c["t"]) < min_gap:
                    return False
        return True

    def take(i):
        nonlocal n_empty, n_blade
        c = cands[i]
        taken[i] = True
        chosen.append(i)
        key = c["source"] if c["kind"] == "video" else "blade_frames"
        per_src[key] = per_src.get(key, 0) + 1
        n_empty += c["busy"] == 0
        np.minimum(dist, ((F - F[i]) ** 2).sum(1), out=dist)

    def pick(pool):
        best, best_d = None, -1.0
        for i in pool:
            if allowed(i):
                d = dist[i] if np.isfinite(dist[i]) else 1e9 + rng.random()
                if d > best_d:
                    best, best_d = i, d
        return best

    # 1. forced tags first
    for tag, k in want.items():
        pool = [i for i, c in enumerate(cands) if tag in c["tags"]]
        for _ in range(k):
            if len(chosen) >= n:
                break
            i = pick(pool)
            if i is None:
                break
            take(i)
    # 2. the rest: most different from everything picked so far, busiest frame first
    pool = list(range(len(cands)))
    if not chosen:
        take(int(np.argmax(busy + np.array([rng.random() * 0.01 for _ in cands]))))
    while len(chosen) < n:
        i = pick(pool)
        if i is None:
            break
        take(i)
    return [cands[i] for i in chosen]


def upscale(bgr, width):
    """Lanczos up to `width` (only if smaller): fighters then appear at the size they have in your
    2560-wide live frames, so the native 640 crops of build_dataset.py match the live detector.
    No AI super-resolution: it would invent blade edges that you'd then label and train on."""
    h, w = bgr.shape[:2]
    if not width or w >= width:
        return bgr, None
    return cv2.resize(bgr, (width, round(h * width / w)), interpolation=cv2.INTER_LANCZOS4), [w, h]


def save(sel, out, paths, post, upscale_to=0, upscale_external=0):
    fdir = out / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    caps, total = {}, 0
    items = []
    for c in sel:
        if c["kind"] == "video":
            name = f"{pathlib.Path(c['source']).stem}_{c['frame']:06d}.jpg"
            vp = paths[c["source"]]
            cap = caps.get(vp) or caps.setdefault(vp, cv2.VideoCapture(str(vp)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
            ok, bgr = cap.read()
            if not ok:
                post(f"  could not re-read {c['source']} frame {c['frame']}, skipped")
                continue
            bgr, small = upscale(bgr, max(upscale_to, upscale_external if is_external(vp) else 0))
            cv2.imwrite(str(fdir / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            meta = C.video_meta(vp)
        else:
            name = "bf_" + c["source"]
            bgr, small = upscale(cv2.imread(str(C.P.FRAMES / c["source"])), upscale_to)
            if small:
                cv2.imwrite(str(fdir / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                shutil.copy2(C.P.FRAMES / c["source"], fdir / name)
            meta = {"game_version": "1.4.2", "note": "BladeNet labelled frame (960 wide)"}
        total += (fdir / name).stat().st_size
        items.append({"name": name, "kind": c["kind"], "source": c["source"], "frame": c["frame"],
                      "t": c["t"], "tags": c["tags"], "width": bgr.shape[1], "height": bgr.shape[0],
                      "upscaled_from": small,
                      "fighters_seen": c["busy"], "game_version": meta.get("game_version"),
                      "control_mode": meta.get("control_mode"), "settings": meta.get("settings")})
    return items, total


def set_aside_old(out, keep, post):
    """--force over an earlier sample: frames of the old sample that aren't in the new one move to
    <out>/frames_old_sample/ (with their .json), unless you already worked on them (saved or
    marked Passed since pre-labelling): those stay and are still labelled and trained on."""
    fdir, dst = out / "frames", out / "frames_old_sample"
    state = {}
    if (out / "prelabel.json").exists():
        state = json.loads((out / "prelabel.json").read_text(encoding="utf-8"))["frames"]
    moved, kept = 0, []
    for img in sorted(fdir.glob("*.jpg")):
        if img.name in keep:
            continue
        jp = img.with_suffix(".json")
        if jp.exists() and C.reviewed(jp, state.get(img.name)):
            kept.append(img.name)
            continue
        dst.mkdir(exist_ok=True)
        for p in (img, jp):
            if p.exists():
                shutil.move(str(p), str(dst / p.name))
        moved += 1
    if moved:
        post(f"{moved} frames of the earlier sample moved to {dst}")
    if kept:
        post(f"{len(kept)} frames of the earlier sample kept because you worked on them: "
             + ", ".join(kept[:5]) + (" ..." if len(kept) > 5 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", default=str(C.DATA))
    ap.add_argument("--videos", nargs="*", help="default: raw clips, data/sessions/*/ videos, legacy MP4s")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between candidates")
    ap.add_argument("--per-video", type=int, default=600, help="most candidates read per video")
    ap.add_argument("--blade-frames", type=int, default=0, help="most labelled BladeNet frames to include")
    ap.add_argument("--max-share", type=float, default=0.35, help="most of the set from one video")
    ap.add_argument("--min-gap", type=float, default=2.0, help="seconds between frames of one video")
    ap.add_argument("--empty-share", type=float, default=0.1, help="most frames with no fighter found")
    ap.add_argument("--want", nargs="*", default=[], help="TAG=N, e.g. christmas=80")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upscale-to", type=int, default=0, metavar="WIDTH",
                    help="Lanczos-upscale saved frames narrower than this (e.g. 2560); 0 = off")
    ap.add_argument("--upscale-external", type=int, default=2560, metavar="WIDTH",
                    help="Lanczos-upscale frames of other people's clips (ext_*) narrower than this; 0 = off")
    ap.add_argument("--no-external", action="store_true", help="leave other people's clips (ext_*) out")
    ap.add_argument("--force", action="store_true", help="replace an existing sample.json")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    if (out / "sample.json").exists() and not a.force:
        sys.exit(f"{out / 'sample.json'} exists (frames may already be labelled). Use --force to "
                 f"replace the list, or another --out.")
    rng = random.Random(a.seed)
    want = {}
    for w in a.want:
        k, _, v = w.partition("=")
        want[k] = int(v or 0)
    vids = [pathlib.Path(v) for v in (expand(a.videos) if a.videos else default_videos(not a.no_external))]
    if a.videos and a.no_external:
        vids = [v for v in vids if not is_external(v)]
    if not vids and not a.blade_frames:
        sys.exit("no videos to scan")
    held = [v for v in vids if C.is_heldout(v)]
    vids = [v for v in vids if not C.is_heldout(v)]
    if held:
        print(f"held-out, skipped: {', '.join(v.name for v in held)}")
    print(f"scanning {len(vids)} video(s) every {a.every} s (at most {a.per_video} per video)")
    count = Counter()
    cands = []
    for v in vids:
        cands += scan_video(v, a.every, a.per_video, count, print)
    if a.blade_frames:
        cands += scan_blade_frames(a.blade_frames, count, print, rng)
    sel = select(cands, a.n, a.max_share, a.min_gap, a.empty_share, want, a.blade_frames, rng)
    if len(sel) < a.n:
        print(f"only {len(sel)} frames fit the caps (asked for {a.n}): record more varied footage, "
              f"or loosen --max-share / --min-gap")
    items, total = save(sel, out, {v.name: v for v in vids}, print, a.upscale_to, a.upscale_external)
    set_aside_old(out, {it["name"] for it in items}, print)
    tag_count = {}
    for it in items:
        for t in it["tags"]:
            tag_count[t] = tag_count.get(t, 0) + 1
    src_count = {}
    for it in items:
        k = it["source"] if it["kind"] == "video" else "blade_frames"
        src_count[k] = src_count.get(k, 0) + 1
    C.save_json(out / "sample.json", {
        "about": "frames picked by pose/sample_frames.py for labelling the fighter pose model",
        "made": time.strftime("%Y-%m-%d %H:%M"), "args": vars(a), "n": len(items),
        "per_source": src_count, "tags": tag_count, "frames": items})
    print(f"{len(items)} frames -> {out / 'frames'} ({total / 1e6:.1f} MB)")
    print("per source: " + ", ".join(f"{k} {v}" for k, v in src_count.items()))
    print("tags: " + ", ".join(f"{k} {v}" for k, v in sorted(tag_count.items())))
    print(f"no fighter found by the coach's reader: {sum(it['fighters_seen'] == 0 for it in items)}")
    if "christmas" not in tag_count:
        print("note: no frame is tagged 'christmas'. Record Christmas-skin fights before 25 Dec, add "
              "\"tags\": [\"christmas\"] to that clip's meta.json and re-run with --want christmas=80.")


if __name__ == "__main__":
    main()
