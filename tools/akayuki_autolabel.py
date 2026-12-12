#!/usr/bin/env python3
"""
AKAYUKI auto-labeller - labels ENEMY blades in data/blade_frames/ without clicking.

Enemy katanas glow red exactly like yours. So every long, thin, glowing-red line in a frame
is a blade, and the one that is YOURS is the one touching your aim dot (calibrated colours,
assets/dot_profile.json; it sits on your sword's guard) or reaching in from the bottom of the screen near your hands.
Everything else is an enemy blade. The hilt is the end with the dark handle next to it.

    python tools/akayuki_autolabel.py              label every frame not checked by you yet
    python tools/akayuki_autolabel.py --sheet      also save autolabel_sheet.png to eyeball them
    python tools/akayuki_autolabel.py --train      label, then train BladeNet straight away

Frames you labelled by hand (done: true, source not "auto") are never overwritten. Auto
labels are marked source: "auto"; open akayuki_label.py to check or fix them (frames you
press Enter on become yours).
"""
import argparse
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import akayuki_vision as V  # noqa: E402
import akayuki_bladenet as B  # noqa: E402

# a red blade line (looser than the own-blade test: far-away blades are thin and dim)
RED = (95, 50, 45)                 # R >=, R-G >=, R-B >=
MIN_LEN, MAX_LEN = 0.025, 0.45     # fraction of width
MIN_ELONG = 4.5
MAX_WIDTH = 0.02
OWN_DOT_DIST = 0.045               # a blade end this close to the cursor dot is yours


_DOT = None


def find_dot(rgb):
    """Your aim dot -> (x, y) fraction, or None. Uses the calibrated profile
    (assets/dot_profile.json, tools/akayuki_dot_calib.py) through akayuki_watch.DotFinder, like the
    coach. CLAUDE.md: never assume the dot's colour, so with no profile there is no dot (the other
    "this blade is yours" rules still work) and a one-time warning says to calibrate."""
    global _DOT
    import akayuki_watch as W
    if _DOT is None:
        prof = W.load_dot_profile()
        if prof is None:
            print("note: no aim-dot profile (assets/dot_profile.json): the dot isn't used to tell your "
                  "blade apart. Run tools/akayuki_dot_calib.py with your current dot.")
        _DOT = W.DotFinder(profile=prof) if prof is not None else False
    if _DOT is False:
        return None
    _DOT.last = None                        # frames aren't consecutive: no "near the last one" search
    hit = _DOT.find(np.ascontiguousarray(rgb[..., ::-1]))      # DotFinder takes B, G, R
    if hit is None:
        return None
    return hit[0] / rgb.shape[1], hit[1] / rgb.shape[0]


def label_frame(rgb, reader, res=None):
    """-> (enemy blades [[hx,hy,tx,ty]], own blade or None, dot) for one RGB uint8 frame.
    res: reader.read(rgb) if the caller already has it (saves a second full read)."""
    if res is None:
        res = reader.read(rgb)
    img, h, w = reader._prep(rgb)
    _, hud = reader.masks(h, w)                     # includes the kill feed
    r, g, b = img[0], img[1], img[2]
    # pure red only: name tags / kill-feed names are pink (B clearly above G)
    red = (r >= RED[0]) & (r - g >= RED[1]) & (r - b >= RED[2]) & ((b - g) <= 18) & ~hud
    # mask out enemy name tags (and the text line around them)
    for nx, ny in res["names"]:
        red[int(max(0, ny - 0.02) * h):int(min(1, ny + 0.035) * h),
            int(max(0, nx - 0.12) * w):int(min(1, nx + 0.12) * w)] = False
    red = (F.max_pool2d(red[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~hud
    bl = V.blobs(red, img, min_px=5)
    dot = find_dot(rgb)
    own_v = res["own"]                              # the vision's pick for YOUR blade
    gray = img.mean(0)
    out, own = [], None
    if bl is None:
        return out, own, dot
    for k in np.nonzero(bl["keep"])[0]:
        L, W_, el = bl["length"][k] / w, bl["width"][k] / w, bl["elong"][k]
        if not (MIN_LEN <= L <= MAX_LEN and el >= MIN_ELONG and W_ <= MAX_WIDTH):
            continue
        # a blade GLOWS; the scabbards are a flat dark red (R ~130-150)
        if bl["r"][k] < 150 and bl["hot"][k] < 2:
            continue
        cx, cy, dx, dy = bl["cx"][k], bl["cy"][k], bl["dx"][k], bl["dy"][k]
        e1 = (cx + dx * bl["pmin"][k], cy + dy * bl["pmin"][k])
        e2 = (cx + dx * bl["pmax"][k], cy + dy * bl["pmax"][k])

        def dark(e, sgn):
            px = int(np.clip(e[0] + sgn * dx * 5, 0, w - 1))
            py = int(np.clip(e[1] + sgn * dy * 5, 0, h - 1))
            return float(gray[max(0, py - 1):py + 2, max(0, px - 1):px + 2].mean())
        hilt, tip = (e1, e2) if dark(e1, -1) <= dark(e2, +1) else (e2, e1)
        seg = [hilt[0] / w, hilt[1] / h, tip[0] / w, tip[1] / h]
        mine = False
        if dot is not None:
            d = min(math.hypot(seg[0] - dot[0], seg[1] - dot[1]),
                    math.hypot(seg[2] - dot[0], seg[3] - dot[1]))
            mine = d < OWN_DOT_DIST
        # long glowing blade reaching off the bottom / lower half near the camera = yours
        if not mine and L > 0.18 and max(seg[1], seg[3]) > 0.62:
            mine = True
        # the vision already picked a blade as yours: same line = yours
        if not mine and own_v is not None and V.seg_dist(
                (seg[0], seg[1]), (seg[2], seg[3]), own_v["hilt"], own_v["tip"]) < 0.02:
            mine = True
        # your hands are bottom-centre: a blade whose hilt sits there (camera close) is yours
        if not mine and seg[1] > 0.55 and 0.2 < seg[0] < 0.8 and L > 0.08:
            mine = True
        if mine:
            if own is None or L > own[1]:
                own = (seg, L)
            continue
        out.append([round(float(v), 4) for v in seg])
    return out, (own[0] if own else None), dot


def run(sheet=False, train=False):
    labels = B.load_labels()
    import akayuki_labels as L
    pseudo = L.read_pseudo(B.LABELS.parent)["frames"]     # self-labelling's frames (label store)
    reader = V.FrameReader()
    files = sorted(B.FRAMES.glob("*.jpg"))
    n_new = n_bl = kept = 0
    tiles = []
    for p in files:
        cur = labels.get(p.name)
        if (cur and (cur.get("done") or cur.get("source") != "auto")) or p.name in pseudo:
            kept += 1
            continue    # never overwrite: yours, self-training ("pseudo") guesses, Claude's pre-labels, ...
        rgb = np.asarray(Image.open(p).convert("RGB"))
        res = reader.read(rgb)
        if res["death"] >= V.DEATH_NCC:
            continue
        blades, own, dot = label_frame(rgb, reader, res)
        # NOT done: these are suggestions for akayuki_label.py, not training data. Checked on
        # real footage (25 Nov) they were too unreliable to train on directly.
        labels[p.name] = {**(cur or {}), "blades": blades, "done": False, "source": "auto"}   # other keys kept
        n_new += 1
        n_bl += len(blades)
        if sheet and (blades or own) and len(tiles) < 24:
            im = Image.fromarray(rgb)
            d = ImageDraw.Draw(im)
            W, H = im.size
            for hx, hy, tx, ty in blades:
                d.line([hx * W, hy * H, tx * W, ty * H], fill=(255, 0, 255), width=4)
                d.ellipse([tx * W - 6, ty * H - 6, tx * W + 6, ty * H + 6], fill=(255, 230, 0))
            if own:
                hx, hy, tx, ty = own
                d.line([hx * W, hy * H, tx * W, ty * H], fill=(0, 255, 0), width=3)
            if dot:
                d.ellipse([dot[0] * W - 9, dot[1] * H - 9, dot[0] * W + 9, dot[1] * H + 9], outline=(0, 255, 255), width=3)
            tiles.append(im.resize((640, 344)))
    B.save_labels(labels)
    print(f"Auto-labelled {n_new} frames: {n_bl} enemy blades "
          f"({sum(1 for v in labels.values() if v.get('source') == 'auto' and v['blades'])} frames "
          f"with at least one). Kept {kept} frames labelled another way (by you, self-training or Claude).")
    if tiles:
        cols = 3
        s = Image.new("RGB", (cols * 640, ((len(tiles) + cols - 1) // cols) * 344))
        for i, t in enumerate(tiles):
            s.paste(t, ((i % cols) * 640, (i // cols) * 344))
        import akayuki_paths as P
        out = P.debug_file("autolabel_sheet.png")
        s.save(out)
        print(f"Saved {out} (magenta = enemy, green = yours, cyan ring = aim dot)")
    if train:
        print("Auto labels are only suggestions (too unreliable to train on): open "
              "akayuki_label.py, fix them, press Enter on each, then train.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="auto-label enemy blades in data/blade_frames/")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    run(a.sheet, a.train)
