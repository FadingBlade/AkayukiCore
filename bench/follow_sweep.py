#!/usr/bin/env python3
"""
Tune the steady clip crop (akayuki_recorder.Follower) without re-running the vision each time.

    python bench/follow_sweep.py <raw video> --cache <file.pkl>     run the vision once, keep what the
                                                                   recorder sees per reading (no images)
    python bench/follow_sweep.py --cache <file.pkl>                replay ClipMaker over the cache for
                                                                   each setting in SWEEP and print
                                                                   jump rate / main blade in crop

The replay uses the real ClipMaker (clip start / end, crop boxes) with a blank frame of the right
size, so its numbers equal a full recorder run's for the same settings (checked against
clip_steadiness.py on the bench folders).
"""
import argparse
import itertools
import pathlib
import pickle
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))

SWEEP = {"FOLLOW_SWITCH_N": [1, 2, 3, 4], "FOLLOW_GATE": [0.5], "FOLLOW_HOLD_S": [0.25, 0.5],
         "FOLLOW_ALPHA": [0.6, 1.0]}


def build(video, cache):
    import stages as S
    times = np.load(pathlib.Path(video).with_suffix(".times.npy"))
    pipe = S.Pipeline()
    pipe.track.per_frame = True
    keep = []
    shape = None
    for i, t, rgb, bgr, _ in S.frames(pathlib.Path(video), times):
        pipe.step(rgb, t, bgr)
        L = pipe.track.latest or {}
        en = L.get("enemy")
        keep.append((t, None if pipe.track.frame_row is None else np.array(pipe.track.frame_row, np.float32), {
            "enemy": {"id": en.get("id"), "hilt": en["hilt"], "tip": en["tip"]} if en else None,
            "enemies": [{"id": e.get("id"), "hilt": e["hilt"], "tip": e["tip"]} for e in L.get("enemies") or []],
            "names": list(L.get("names") or []), "dead": L.get("dead")}))
        shape = rgb.shape[:2]
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(times)}")
    pathlib.Path(cache).write_bytes(pickle.dumps({"shape": shape, "readings": keep}))


class _W:
    def __init__(self):
        self.clips = []

    def put(self, fn, c):
        self.clips.append(c)


def replay(data, crop="steady", **consts):
    import akayuki_recorder as R
    import akayuki_vision as V
    for k, v in consts.items():
        setattr(R, k, v)
    w = _W()
    cm = R.ClipMaker("unused", w, V.VI, crop=crop)
    h, wd = data["shape"]
    arr = np.zeros((h, wd, 1), np.uint8)
    for i, (t, row, latest) in enumerate(data["readings"]):
        cm.feed(i, t, arr, row, latest)
    cm.flush()
    steps = jumps = c_in = c_n = inside = seen = 0
    rows = data["readings"]
    VI = V.VI
    for c in w.clips:
        boxes = {f[0]: f[2] for f in c["frames"]}
        seq = [f[2] for f in c["frames"]]
        for a, b in zip(seq, seq[1:]):
            steps += 1
            jumps += np.hypot(b[0] - a[0], b[1] - a[1]) > b[2] / 2
        cons = {ci for ci, _ in c["contacts"]}
        near = {r for ci in cons for r in range(ci - 5, ci + 1)}
        for r, b in boxes.items():
            row = rows[r][1]
            if row is None or row[VI["en_seen"]] <= 0:
                continue
            mx = (row[VI["en_tip_x"]] + row[VI["en_hilt_x"]]) / 2 * wd
            my = (row[VI["en_tip_y"]] + row[VI["en_hilt_y"]]) / 2 * h
            ok = b[0] <= mx < b[0] + b[2] and b[1] <= my < b[1] + b[2]
            seen += 1
            inside += ok
            if r in near:
                c_n += 1
                c_in += ok
    return {"clips": len(w.clips), "jump_rate": round(jumps / max(1, steps), 4),
            "main_in_crop": round(inside / max(1, seen), 3), "main_in_crop_before_contacts": round(c_in / max(1, c_n), 3),
            "switches": cm.follow.switches if cm.follow else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="*")
    ap.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    if a.video:
        build(" ".join(a.video), a.cache)
    data = pickle.loads(pathlib.Path(a.cache).read_bytes())
    print("main  ", replay(data, crop="main"))
    keys = list(SWEEP)
    for vals in itertools.product(*(SWEEP[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        print(cfg, replay(data, **cfg))


if __name__ == "__main__":
    main()
