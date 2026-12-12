#!/usr/bin/env python3
"""
AKAYUKI distance teacher - how near each labelled enemy sword is, from a monocular depth model.

BladeNet only sees a flat picture. A sword's length / shape / screen position say little about
how far away it is (it depends mostly on the angle), but a general depth network does see it:
Depth Anything V2 Small (models/depth_anything/, Apache-2.0) agreed with near / mid / far
judged by eye 80% of the time (sword length alone: 57%). It is far too slow to run live
(~63 ms a frame), so it runs here, offline, once per labelled frame, and BladeNet learns a
"nearness" output from it (python tools/akayuki_bladenet.py train): free live.

    python tools/akayuki_depth.py label          nearness of every labelled enemy sword -> depth_teacher.json
    python tools/akayuki_depth.py label --redo   all frames again
    python tools/akayuki_depth.py check          how the teacher agrees with the N / M / F you labelled

Nearness: 0 = as far as the farthest part of that frame, 1 = as near as the nearest part
(the depth at the sword, scaled to the frame's own depth range: the model's depth is only
relative within one picture).
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

# near / mid / far from nearness (cut points fitted to 40 swords judged by eye, 25/11: 85% agree
# there, 80% leave-one-out). Your own N / M / F labels refine this:  python tools/akayuki_depth.py check
NEAR_CUTS = (0.10, 0.45)
_MODEL = None


def load_model(device=None):
    """Depth Anything V2 Small, or None (with a message) if its files aren't there"""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    w = P.DEPTH_MODEL / "depth_anything_v2_vits.pth"
    if not w.exists():
        print(f"Depth model missing: {w}")
        return None
    sys.path.insert(0, str(P.DEPTH_MODEL))
    from depth_anything_v2.dpt import DepthAnythingV2
    net = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    dev = device or P.torch_device()
    _MODEL = net.to(dev).eval()
    return _MODEL


def depth_map(bgr):
    """uint8 BGR frame -> float32 relative inverse depth [h, w] (bigger = nearer)"""
    import torch
    with torch.no_grad():
        return load_model().infer_image(bgr, 518).astype(np.float32)


def depth_range(d):
    """the frame's own near / far ends (2nd and 98th percentile): nearness is relative to them"""
    return float(np.percentile(d, 2)), float(np.percentile(d, 98))


def nearness(d, seg, rng=None):
    """d: depth map; seg: [hx, hy, tx, ty] fractions -> 0 (far) .. 1 (near). A sword is thin,
    so along it each point takes the nearest value in a small window (blade or the hand).
    rng: depth_range(d), when several swords of one frame are measured (it's the slow part)."""
    H, W = d.shape
    hx, hy, tx, ty = seg[:4]
    r = max(1, round(3 * W / 960))          # the same patch of the scene at any image width
    vals = []
    for a in np.linspace(0, 1, 15):
        x = min(W - 1, max(0, int((hx + (tx - hx) * a) * W)))
        y = min(H - 1, max(0, int((hy + (ty - hy) * a) * H)))
        vals.append(d[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].max())
    lo, hi = rng if rng is not None else depth_range(d)
    return float(np.clip((np.median(vals) - lo) / max(hi - lo, 1e-6), 0, 1))


def near_class(v):
    return "far" if v < NEAR_CUTS[0] else ("near" if v >= NEAR_CUTS[1] else "mid")


def load_teacher():
    if P.DEPTH_TEACHER.exists():
        try:
            return json.loads(P.DEPTH_TEACHER.read_text(encoding="utf-8")).get("frames", {})
        except Exception:
            pass
    return {}


def label(redo=False, post=print):
    """nearness of every enemy sword in frames you labelled -> data/range/depth_teacher.json.
    Stored with the swords it was made for, so a frame whose swords you change is redone."""
    import cv2
    import akayuki_bladenet as B
    if load_model() is None:
        return 0
    labels = B.load_labels()
    out = {} if redo else load_teacher()
    todo = [n for n, v in sorted(labels.items())
            if v.get("done") and v.get("source") != "auto" and v.get("blades")
            and (redo or out.get(n, {}).get("blades") != v["blades"])]
    post(f"Depth teacher: {len(todo)} frames to read ({len(out)} already done) ...")
    for k, n in enumerate(todo):
        bgr = cv2.imread(str(P.FRAMES / n))
        if bgr is None:
            continue
        d = depth_map(bgr)
        bl = labels[n]["blades"]
        rng = depth_range(d)
        out[n] = {"blades": bl, "near": [round(nearness(d, s, rng), 4) for s in bl]}
        if (k + 1) % 50 == 0:
            post(f"  {k + 1}/{len(todo)}")
    tmp = P.DEPTH_TEACHER.with_name(P.DEPTH_TEACHER.name + ".tmp")     # atomic: a kill mid-write keeps the old file
    tmp.write_text(json.dumps({"about": "nearness 0 (far) .. 1 (near) of each labelled "
                                        "enemy sword, from Depth Anything V2 Small",
                               "frames": out}, indent=0), encoding="utf-8")
    os.replace(tmp, P.DEPTH_TEACHER)
    n_sw = sum(len(v["near"]) for v in out.values())
    post(f"Saved nearness for {n_sw} enemy swords in {len(out)} frames to "
         f"{P.DEPTH_TEACHER.relative_to(P.ROOT).as_posix()}.")
    return len(todo)


def check(post=print):
    """agreement of the teacher with the near / mid / far you labelled (N / M / F keys)"""
    import akayuki_bladenet as B
    labels, T = B.load_labels(), load_teacher()
    pairs = []
    for n, v in labels.items():
        t = T.get(n)
        if not t or t.get("blades") != v.get("blades"):
            continue
        for d, x in zip(v.get("dist") or [], t["near"]):
            if d in ("near", "mid", "far"):
                pairs.append((d, x))
    if not pairs:
        post("No enemy swords with a distance from you yet:  python tools/akayuki_label.py --distance")
        return None
    agree = np.mean([near_class(x) == d for d, x in pairs])
    post(f"{len(pairs)} swords you gave a distance: the depth teacher agrees on {agree * 100:.0f}% "
         f"(always '{max(('near', 'mid', 'far'), key=lambda c: sum(d == c for d, _ in pairs))}': "
         f"{max(sum(d == c for d, _ in pairs) for c in ('near', 'mid', 'far')) / len(pairs) * 100:.0f}%)")
    for c in ("near", "mid", "far"):
        xs = [x for d, x in pairs if d == c]
        if xs:
            post(f"  you said {c:4s}: teacher nearness median {np.median(xs):.2f} ({len(xs)} swords)")
    return agree


def main():
    ap = argparse.ArgumentParser(description="distance teacher for BladeNet (Depth Anything V2 Small)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--redo", action="store_true")
    sub.add_parser("check")
    a = ap.parse_args()
    if a.cmd == "label":
        label(a.redo)
    else:
        check()


if __name__ == "__main__":
    main()
