#!/usr/bin/env python3
"""Turn synthetic capture runs into the fighter pose dataset layout of pose/ (Prompt 9).
Runs on Python 3.13 and 3.15.

Same format as pose/build_dataset.py writes for your real labels, so the same training code reads
both: <out>/images/{train,val}, <out>/labels/{train,val}, <out>/dataset.yaml (a copy of
pose/dataset.yaml with 'path' set), build.json. One label line per fighter:
    class cx cy w h  then 7 x (x y v), fractions; class = blade type (0 katana ... 5 tanto),
    v 2 visible, 1 hidden, 0 off screen; keypoints head, chest, hips, left_hand, right_hand, hilt, tip.
Like the real set: the whole frame plus up to --crops native-resolution 640x640 crops around the
fighters (the live detector runs on a 640 crop that follows the opponent, design 4.3).
Split: whole clips go to val (1 in --val-every), so neighbouring frames never sit on both sides.

    python studio/synth_dataset.py data/synth/20261202_1                 # -> data/synth/20261202_1/yolo
    python studio/synth_dataset.py data/synth/run_a data/synth/run_b --out data/synth/all_v1
    python studio/synth_dataset.py data/synth/20261202_1 --shift-hands 1 # if the overlay showed a 1-frame hand lag
"""
import argparse
import json
import pathlib
import random
import shutil
import sys
import zlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pose"))
import framecode as F  # noqa: E402
import common as C  # noqa: E402
import build_dataset as B  # noqa: E402

assert tuple(F.KP) == tuple(C.KPTS), "barcode keypoint order must equal pose/common.py KPTS"
assert tuple(F.BLADES) == tuple(C.BLADE_TYPES), "barcode blade ids must equal the pose class ids"
MIN_BOX = 4
HANDS = ("left_hand", "right_hand")


def objects(rec, prev=None, shift_hands=0):
    """label record -> [(class_id, x1, y1, x2, y2, kpts[7,3])] as pose/build_dataset.parse returns"""
    out = []
    for who in ("opp", "me"):
        d = rec[who]
        x1, y1, x2, y2 = d["box"]
        if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
            continue
        k = np.array([d["kp"][n] for n in F.KP], np.float32)
        if shift_hands and prev is not None:
            for n in HANDS:              # take the hands from the frame shift_hands earlier
                k[F.KP.index(n)] = prev[who]["kp"][n]
        k[k[:, 2] == 0, :2] = 0
        out.append((int(d["blade"]), x1, y1, x2, y2, k))
    return out


def build(runs, out, crops=2, val_every=5, every=1, max_frames=0, shift_hands=0, seed=0, post=print):
    out = pathlib.Path(out)
    if out.exists():
        shutil.rmtree(out)                      # always rebuilt from the runs (raw/ stays untouched)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    rng = random.Random(seed)
    n = {"frames": 0, "images": {"train": 0, "val": 0}, "objects": {c: 0 for c in C.CLASSES},
         "kpts_visible": {k: 0 for k in C.KPTS}, "kpts_hidden": {k: 0 for k in C.KPTS}, "runs": [],
         "shift_hands": shift_hands, "skipped_no_fighter": 0}
    for run in map(pathlib.Path, runs):
        recs = [json.loads(ln) for ln in (run / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_key = {(r["clip"], r["frame"]): r for r in recs}
        recs = recs[::every]
        if max_frames:
            recs = recs[:max_frames]
        n["runs"].append({"run": str(run), "frames": len(recs)})
        for r in recs:
            prev = by_key.get((r["clip"], r["frame"] - shift_hands)) if shift_hands else None
            if shift_hands and prev is None:
                continue                         # first frame of a clip: no earlier hands
            objs = objects(r, prev, shift_hands)
            if not objs:
                n["skipped_no_fighter"] += 1
                continue
            blk = f"{run.name}:{r['clip']}"
            sp = "val" if zlib.crc32(blk.encode()) % val_every == 0 else "train"
            W, H = r["wh"]
            stem = f"synth_{run.name}_{r['img'].rsplit('.', 1)[0]}"
            src = run / "raw" / r["img"]
            n["frames"] += 1
            for cls, *_, k in objs:
                n["objects"][C.CLASSES[cls]] += 1
                for j, kn in enumerate(C.KPTS):
                    n["kpts_visible"][kn] += int(k[j, 2] == 2)
                    n["kpts_hidden"][kn] += int(k[j, 2] == 1)
            B.place(src, out / "images" / sp / f"{stem}.jpg")
            (out / "labels" / sp / f"{stem}.txt").write_text("\n".join(B.yolo_lines(objs, 0, 0, W, H)) + "\n")
            n["images"][sp] += 1
            if crops and (W > B.CROP or H > B.CROP):
                import cv2
                bgr = cv2.imread(str(src))
                cw, ch = min(B.CROP, W), min(B.CROP, H)
                for c in range(min(crops, len(objs))):
                    cls, a, b, cc, d, _ = objs[rng.randrange(len(objs))] if c else objs[0]   # objs[0] = opponent
                    cx = (a + cc) / 2 + rng.uniform(-0.25, 0.25) * cw
                    cy = (b + d) / 2 + rng.uniform(-0.25, 0.25) * ch
                    x0 = int(min(max(cx - cw / 2, 0), W - cw))
                    y0 = int(min(max(cy - ch / 2, 0), H - ch))
                    cv2.imwrite(str(out / "images" / sp / f"{stem}_c{c}.jpg"), bgr[y0:y0 + ch, x0:x0 + cw],
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    (out / "labels" / sp / f"{stem}_c{c}.txt").write_text(
                        "\n".join(B.yolo_lines(objs, x0, y0, cw, ch)) + "\n")
                    n["images"][sp] += 1
    yaml_p = B.write_yaml(out)
    C.save_json(out / "build.json", {"source": "synthetic Studio runs (design 13)", "counts": n})
    post(f"synthetic dataset: {n['frames']} frames -> {n['images']['train']} train / {n['images']['val']} val "
         f"images in {out}")
    post("  boxes: " + ", ".join(f"{k} {v}" for k, v in n["objects"].items() if v))
    return yaml_p, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders under data/synth")
    ap.add_argument("--out", help="default: <first run>/yolo")
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--shift-hands", type=int, default=0, choices=(0, 1, 2),
                    help="use the hands of the frame this many frames earlier (overlay lag check)")
    a = ap.parse_args()
    out = a.out or str(pathlib.Path(a.runs[0]) / "yolo")
    build(a.runs, out, a.crops, a.val_every, a.every, a.max_frames, a.shift_hands)


if __name__ == "__main__":
    main()
