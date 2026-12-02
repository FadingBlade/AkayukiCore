#!/usr/bin/env python3
"""Turn your corrected labels (LabelMe JSON from X-AnyLabeling) into an Ultralytics pose
dataset (Prompt 3, task 3b). Env: .venv-lab (also runs on 3.13). train.py calls it for you.

Reads <dir>/frames/*.json. A frame counts as labelled once a labelling tool has saved its
.json after prelabel.py wrote it (see docs/pose_labelling.md); --include-unreviewed takes the
raw pre-labels too (only for the dry run). Frames you moved to <dir>/frames_skipped/ are ignored.

Per frame it writes:
  * the whole frame (the detector's fallback when the opponent is lost: letterboxed to 640);
  * up to --crops native-resolution 640x640 crops around fighters (design 4.3: the live detector
    runs on a 640 crop that follows the opponent), boxes clipped, cut-off keypoints set to 0.
Split: whole 20-second blocks of a recording go to val (1 in 5), so near-identical neighbouring
frames never sit on both sides. The held-out session is refused.

Label line: class cx cy w h  then 7 x (x y v), all as fractions; v 2 = visible,
1 = hidden but you placed it (tick 'difficult' on the point), 0 = not labelled.

    python pose/build_dataset.py data/pose_trial --include-unreviewed
"""
import argparse
import json
import os
import pathlib
import random
import shutil
import sys
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402

import cv2  # noqa: E402

CROP = 640
MIN_VISIBLE = 0.4         # a box cut by a crop is kept if this share of it is still inside


def parse(doc, name, warn):
    """LabelMe shapes -> [(class_id, x0, y0, x1, y1, kpts[7,3])] in pixels"""
    groups = {}
    for i, s in enumerate(doc.get("shapes", [])):
        g = s.get("group_id")
        key = ("g", g) if g is not None else ("solo", i)
        groups.setdefault(key, []).append(s)
    out = []
    for key, ss in groups.items():
        rects = [s for s in ss if s.get("shape_type") == "rectangle"]
        pts = [s for s in ss if s.get("shape_type") == "point"]
        if not rects:
            if pts:
                warn(f"{name}: points {[p['label'] for p in pts]} (group {key[1]}) have no box: skipped")
            continue
        if len(rects) > 1:
            warn(f"{name}: group {key[1]} has {len(rects)} boxes: give each fighter its own group id")
            continue
        r = rects[0]
        if r["label"] not in C.CLASSES:
            warn(f"{name}: unknown box label '{r['label']}': skipped")
            continue
        # 2 points (LabelMe, prelabel.py) or 4 corners (X-AnyLabeling saves rectangles that way)
        xs, ys = [q[0] for q in r["points"]], [q[1] for q in r["points"]]
        ax, ay, bx, by = min(xs), min(ys), max(xs), max(ys)
        k = np.zeros((len(C.KPTS), 3), np.float32)
        for p in pts:
            if p["label"] not in C.KPTS:
                warn(f"{name}: unknown point label '{p['label']}': skipped")
                continue
            j = C.KPTS.index(p["label"])
            hidden = bool(p.get("difficult")) or bool((p.get("flags") or {}).get("occluded"))
            k[j] = (p["points"][0][0], p["points"][0][1], 1 if hidden else 2)
        cls = C.CLASSES.index(r["label"])
        if cls in C.TANTO_IDS and k[:5, 2].any():
            warn(f"{name}: a {r['label']} has body points: only hilt and tip are used")
            k[:5] = 0
        out.append((cls, min(ax, bx), min(ay, by), max(ax, bx), max(ay, by), k))
    return out


def yolo_lines(objs, x0, y0, w, h):
    """objects in a window (x0, y0, w, h) of the frame -> label lines (or [] if none fit)"""
    lines = []
    for cls, a, b, c, d, k in objs:
        ca, cb, cc, cd = max(a, x0), max(b, y0), min(c, x0 + w), min(d, y0 + h)
        if cc <= ca or cd <= cb:
            continue
        if (cc - ca) * (cd - cb) < MIN_VISIBLE * (c - a) * (d - b):
            continue
        vals = [cls, (ca + cc) / 2 - x0, (cb + cd) / 2 - y0, cc - ca, cd - cb]
        vals = [vals[0], vals[1] / w, vals[2] / h, vals[3] / w, vals[4] / h]
        for x, y, v in k:
            inside = v > 0 and x0 <= x < x0 + w and y0 <= y < y0 + h
            vals += [(x - x0) / w, (y - y0) / h, int(v)] if inside else [0.0, 0.0, 0]
        lines.append(" ".join(str(vals[0]) if i == 0 else (str(v) if isinstance(v, int) else f"{v:.6f}")
                              for i, v in enumerate(vals)))
    return lines


def block_of(item, name):
    if item and item.get("kind") == "video" and item.get("t") is not None:
        return f"{item['source']}:{int(item['t'] // 20)}"
    return name.rsplit("_", 1)[0] if name.startswith("bf_") else name


def place(src, dst):
    try:
        os.link(src, dst)                         # hard link: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def build(root, out=None, crops=2, include_unreviewed=False, val_every=5, seed=0, post=print):
    root = pathlib.Path(root)
    out = pathlib.Path(out or root / "yolo")
    fdir = root / "frames"
    state = {}
    if (root / "prelabel.json").exists():
        state = json.loads((root / "prelabel.json").read_text(encoding="utf-8"))["frames"]
    sample = {}
    if (root / "sample.json").exists():
        sample = {f["name"]: f for f in json.loads((root / "sample.json").read_text(encoding="utf-8"))["frames"]}
    if out.exists():
        shutil.rmtree(out)                        # always rebuilt from the .json files
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    rng = random.Random(seed)
    warns = []
    n = {"frames": 0, "unreviewed_skipped": 0, "images": {"train": 0, "val": 0},
         "objects": {c: 0 for c in C.CLASSES}, "kpts_labelled": {k: 0 for k in C.KPTS}}
    todo = []
    for jp in sorted(fdir.glob("*.json")):
        name = jp.stem + ".jpg"
        if not (fdir / name).exists() or C.is_heldout(name):
            continue
        if not include_unreviewed and not C.reviewed(jp, state.get(name)):
            n["unreviewed_skipped"] += 1
            continue
        todo.append((jp, name, block_of(sample.get(name), name)))
    blocks = sorted({b for *_, b in todo}, key=lambda b: zlib.crc32(b.encode()))
    val_blocks = {b for b in blocks if zlib.crc32(b.encode()) % val_every == 0}
    if not val_blocks and len(blocks) > 1:
        val_blocks = {blocks[0]}                  # small sets: at least one block for val
    for jp, name, blk in todo:
        img_p = fdir / name
        doc = json.loads(jp.read_text(encoding="utf-8"))
        objs = parse(doc, name, warns.append)
        W, H = doc.get("imageWidth"), doc.get("imageHeight")
        if not W or not H:
            H, W = cv2.imread(str(img_p)).shape[:2]
        sp = "val" if blk in val_blocks else "train"
        n["frames"] += 1
        for cls, *_, k in objs:
            n["objects"][C.CLASSES[cls]] += 1
            for j in range(len(C.KPTS)):
                n["kpts_labelled"][C.KPTS[j]] += int(k[j, 2] > 0)
        # whole frame
        place(img_p, out / "images" / sp / name)
        (out / "labels" / sp / (jp.stem + ".txt")).write_text("\n".join(yolo_lines(objs, 0, 0, W, H)) + "\n")
        n["images"][sp] += 1
        # native-resolution crops around fighters
        fighters = [o for o in objs if o[0] in C.FIGHTER_IDS] or objs
        if crops and fighters and (W > CROP or H > CROP):
            bgr = cv2.imread(str(img_p))
            cw, ch = min(CROP, W), min(CROP, H)
            for c in range(min(crops, len(fighters))):
                cls, a, b, cc, d, _ = fighters[rng.randrange(len(fighters))] if c else fighters[0]
                cx = (a + cc) / 2 + rng.uniform(-0.25, 0.25) * cw
                cy = (b + d) / 2 + rng.uniform(-0.25, 0.25) * ch
                x0 = int(min(max(cx - cw / 2, 0), W - cw))
                y0 = int(min(max(cy - ch / 2, 0), H - ch))
                lines = yolo_lines(objs, x0, y0, cw, ch)
                stem = f"{jp.stem}_c{c}"
                cv2.imwrite(str(out / "images" / sp / f"{stem}.jpg"), bgr[y0:y0 + ch, x0:x0 + cw],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                n["images"][sp] += 1
    yaml_p = write_yaml(out)
    C.save_json(out / "build.json", {"source": str(root), "counts": n, "warnings": warns})
    for w in warns[:20]:
        post("  warning: " + w)
    if len(warns) > 20:
        post(f"  ... {len(warns) - 20} more warnings in {out / 'build.json'}")
    post(f"dataset: {n['frames']} labelled frames -> {n['images']['train']} train / "
         f"{n['images']['val']} val images in {out}"
         + (f" ({n['unreviewed_skipped']} frames not reviewed yet, left out)" if n["unreviewed_skipped"] else ""))
    post("  boxes: " + ", ".join(f"{k} {v}" for k, v in n["objects"].items() if v))
    return yaml_p, n


def write_yaml(out):
    """pose/dataset.yaml with 'path' set to this build (Ultralytics would otherwise look for a
    relative path under its own datasets folder)"""
    text = (C.POSE_DIR / "dataset.yaml").read_text(encoding="utf-8")
    lines = [f"path: {out.resolve().as_posix()}" if ln.startswith("path:") else ln for ln in text.splitlines()]
    p = out / "dataset.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(C.DATA))
    ap.add_argument("--out", help="default: <dir>/yolo")
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--include-unreviewed", action="store_true")
    a = ap.parse_args()
    build(a.dir, a.out, a.crops, a.include_unreviewed)


if __name__ == "__main__":
    main()
