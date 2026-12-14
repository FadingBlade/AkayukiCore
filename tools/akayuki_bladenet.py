#!/usr/bin/env python3
"""
AKAYUKI BladeNet - a small trained network (PyTorch, CUDA) that finds ENEMY blades.

Hand-written colour/line rules can't tell dark enemy steel from dark scenery, so this learns
it from examples you label with akayuki_label.py (click the hilt end, then the tip end of
each enemy blade in saved frames).

For every frame it predicts six maps at half its input resolution:
    line / hilt / tip            for ENEMY blades
    own line / own hilt / tip    for YOUR blade (from the green "my sword" labels)
and turns them into blade segments (hilt -> tip, confidence). Learning your own blade as a
separate thing is what teaches it NOT to call your (also red) blade an enemy one.

    python tools/akayuki_bladenet.py train            train on data/blade_frames/labels.json -> models/blade_net.pt
    python tools/akayuki_bladenet.py train --epochs 160
    python tools/akayuki_bladenet.py check            how well the saved model does on held-out frames
    python tools/akayuki_bladenet.py show FRAME.jpg   draw what it finds (saves debug/bladenet_check.png)
    python tools/akayuki_bladenet.py selftrain        label frames from the coach's session videos
                                                automatically (sure + steady finds only; menus,
                                                death screens and other games are skipped)
    python tools/akayuki_bladenet.py train --no-pseudo   train on your own labels only
    python tools/akayuki_bladenet.py train --motion   with the motion channel (see TRAIN_MOTION)
    python tools/akayuki_bladenet.py motion           motion maps for collected frames from session videos
    python tools/akayuki_bladenet.py clip             cut a 10 s tracking-test clip for labelling
    python tools/akayuki_bladenet.py trackcheck       score the tracking on the labelled clip

Motion: besides the picture, the network gets how much each pixel changed since the previous
reading (camera turn and flashes taken out), so a swinging blade stands out from still poles
and roof edges. Frames saved while you play get their motion map automatically.

Live, the vision also runs it on full-resolution close-ups around far-away enemies (their name
tags), in the same batch: a far blade is ~1 pixel thick at the normal size.

The coach / vision use models/blade_net.pt automatically once it exists (falling back to the old
line finder otherwise).
"""
import argparse
import copy
import json
import math
import pathlib
import random
import sys
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageEnhance
except ImportError as e:
    print(f"Missing package ({e}). Run: pip install -r setup/requirements.txt")
    sys.exit(1)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402  (every file location; see akayuki_paths.py)
import akayuki_videoread as VR  # noqa: E402  (session videos read up to a cut-off end, not into it)

FRAMES = P.FRAMES
LABELS = FRAMES / "labels.json"
NET_PATH = P.BLADE_NET
DEV = P.torch_device()
IN_W, IN_H = 384, 208            # network input (game area is ~1.86:1); set_format() changes it
OUT_W, OUT_H = IN_W // 2, IN_H // 2
N_IN = 3                         # input channels: RGB, or RGB + motion (4)
# what `train` builds. 640x352 was tried (25/11, 472 frames): held-out whole-frame F1 0.42 vs
# 0.53 at 384x208 (it memorised: training loss half as low) and 3x slower. Try again with
# many more labels:  python tools/akayuki_bladenet.py train --size 640x352
TRAIN_SIZE = (384, 208)
# ...with the motion channel? Tried 25/11 (628 frames, 167 with a motion map): held-out F1 with
# close-ups 0.50 with motion vs 0.49 without vs 0.52 for the model in use: no gain yet. The coach
# keeps saving a motion map with every collected frame; try again when most labels have one:
#   python tools/akayuki_bladenet.py train            (add --no-motion for RGB only)
TRAIN_MOTION = False
# Motion channel: how much each pixel changed since the previous reading (grey levels),
# m = clip((|now - before| - FLOOR) * GAIN / 255, 0, 1). A swinging blade lights up; still
# scenery (fences, poles, roof edges: most false finds) doesn't, unless the camera turns.
MOTION_FLOOR, MOTION_GAIN = 3.0, 4.0
MOTION_DIR = P.FRAMES / "motion"   # motion map (PNG) for a labelled frame, same name
MOTION_DROP = 0.3                # training: hide the motion map this often (must work without)


# Enemy distance classes (labelled per enemy sword in the labeller: N / M / F keys)
DIST_CLASSES = ("near", "mid", "far")
DIST_LEN = (0.025, 0.06)         # suggestion only: sword shorter than this = far, from that = near
                                 # (agrees with distance judged by eye ~2/3 of the time, 25/11)


def suggest_distance(seg):
    """a first guess of near / mid / far from the sword's length on screen"""
    L = math.hypot(seg[2] - seg[0], seg[3] - seg[1])
    return "far" if L < DIST_LEN[0] else ("near" if L >= DIST_LEN[1] else "mid")


def set_format(in_w, in_h, n_in=3):
    """Every size in this module follows the network's input (one BladeNet per process)."""
    global IN_W, IN_H, OUT_W, OUT_H, N_IN
    IN_W, IN_H, N_IN = int(in_w), int(in_h), int(n_in)
    OUT_W, OUT_H = IN_W // 2, IN_H // 2


def motion_gray(a, b):
    """float32 grey [h, w] now / before (0..255) -> float32 motion map 0..1.
    The camera turning moves the whole picture: that shift is measured (phase correlation on
    a small copy) and taken out first, so mostly things that move by themselves are left."""
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        h, w = a.shape
        s = 160.0 / w
        sa = cv2.resize(a, (160, max(8, round(h * s))), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(b, (160, max(8, round(h * s))), interpolation=cv2.INTER_AREA)
        (dx, dy), resp = cv2.phaseCorrelate(sb, sa)
        if resp >= 0.05 and abs(dx) < 40 and abs(dy) < 25 and (dx * dx + dy * dy) > 0.04:
            M = np.float32([[1, 0, dx / s], [0, 1, dy / s]])
            b = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b = b + (float(a.mean()) - float(b.mean()))     # a flash / fade brightens everything: not motion
    return np.clip((np.abs(a - b) - MOTION_FLOOR) * (MOTION_GAIN / 255.0), 0, 1)


def motion_np(now, before):
    """uint8 RGB [h, w, 3] x2 (same size) -> uint8 motion map [h, w] (0..255)"""
    a = now.astype(np.float32).mean(2)
    b = before.astype(np.float32).mean(2)
    return (motion_gray(a, b) * 255).astype(np.uint8)


MOTION_SAVE_W = 480              # maps are saved this wide (training reads them at 384: 4x less disk)


def save_motion(name, m):
    """uint8 motion map [h, w] -> data/blade_frames/motion/<name>.png, MOTION_SAVE_W wide"""
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(m)
    if im.width > MOTION_SAVE_W:
        im = im.resize((MOTION_SAVE_W, max(1, round(MOTION_SAVE_W * im.height / im.width))), Image.BILINEAR)
    im.save(MOTION_DIR / (pathlib.Path(name).stem + ".png"), optimize=True)


def load_motion(name):
    """the saved motion map of a labelled frame (PIL 'L'), or None"""
    p = MOTION_DIR / (pathlib.Path(name).stem + ".png")
    if p.exists():
        with Image.open(p) as im:
            return im.convert("L").copy()
    return None
LINE_W = 2.0                     # labelled blade drawn this thick (output pixels)
SIGMA = 2.0                      # hilt / tip heat-spot size (output pixels)
MIN_LEN = 0.025                  # shortest blade reported (fraction of width)
N_OUT = 6                        # enemy line/hilt/tip + own line/hilt/tip
MIN_F1 = 0.45                    # below this held-out score the vision keeps the old line finder
MIN_OWN = 0.75                   # held-out own-blade accuracy needed to replace the colour rules
CROP_SCALE = 0.26                # close-up around a far enemy: this share of the frame width
CACHE_W = 768                    # training frames kept in memory at this width
PSEUDO_RADIUS = 6.0              # self-training labels teach only this close to their blades (output px)
PSEUDO_WEIGHT = 0.5              # ...at this weight (your own labels count 1.0)
PSEUDO_MAX = 1500                # at most this many self-trained frames per training


# ------------------------------------------------------------------------ labels
def load_labels():
    """-> {frame name: {"blades": [[hx, hy, tx, ty], ...] (fractions), "done": bool}}"""
    if LABELS.exists():
        try:
            return json.loads(LABELS.read_text(encoding="utf-8")).get("frames", {})
        except Exception:
            pass
    return {}


def save_labels(frames):
    """labels.json through the label store (akayuki_labels.py): under its lock, atomic, and entries
    another program added since `frames` was read are kept"""
    import akayuki_labels as L
    L.save_hand(frames, LABELS)


# ------------------------------------------------------------------------- model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BladeNet(nn.Module):
    """Small U-Net: RGB (+ motion) at IN_W x IN_H -> 6 maps (enemy line/hilt/tip, own
    line/hilt/tip) at half that size."""

    def __init__(self, n_out=N_OUT, n_in=3):
        super().__init__()
        self.n_in = n_in
        self.e1, self.e2, self.e3, self.e4 = block(n_in, 24), block(24, 48), block(48, 96), block(96, 160)
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(160, 96, 2, 2), block(192, 96)
        self.u2, self.d2 = nn.ConvTranspose2d(96, 48, 2, 2), block(96, 48)
        self.out = nn.Conv2d(48, n_out, 1)

    def forward(self, x):
        x = self.pool(self.e1(x))                 # /2
        s2 = self.e2(x)                           # /2
        s3 = self.e3(self.pool(s2))               # /4
        b = self.e4(self.pool(s3))                # /8
        d3 = self.d3(torch.cat([self.u3(b), s3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), s2], 1))
        return self.out(d2)                       # logits at /2 = OUT_H x OUT_W


def to_input(img, motion=None):
    """PIL RGB (any size) [+ PIL 'L' motion map] -> float tensor [N_IN, IN_H, IN_W]
    (with a motion channel but no map: zeros, "nothing known to move")"""
    a = np.asarray(img.convert("RGB").resize((IN_W, IN_H), Image.BILINEAR), np.float32) / 255.0
    t = torch.from_numpy(a).permute(2, 0, 1)
    if N_IN == 4:
        if motion is None:
            m = torch.zeros(1, IN_H, IN_W)
        else:
            m = torch.from_numpy(np.asarray(motion.resize((IN_W, IN_H), Image.BILINEAR), np.float32) / 255.0)[None]
        t = torch.cat([t, m])
    return t


def _seg_maps(blades, xs, ys):
    line = np.zeros((OUT_H, OUT_W), np.float32)
    hilt = np.zeros_like(line)
    tip = np.zeros_like(line)
    for s in blades:
        hx, hy, tx, ty = s[:4]
        x1, y1, x2, y2 = hx * OUT_W, hy * OUT_H, tx * OUT_W, ty * OUT_H
        vx, vy = x2 - x1, y2 - y1
        L2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((xs - x1) * vx + (ys - y1) * vy) / L2, 0, 1)
        d = np.hypot(xs - (x1 + t * vx), ys - (y1 + t * vy))
        line = np.maximum(line, np.clip(LINE_W + 0.5 - d, 0, 1))
        hilt = np.maximum(hilt, np.exp(-((xs - x1) ** 2 + (ys - y1) ** 2) / (2 * SIGMA ** 2)))
        tip = np.maximum(tip, np.exp(-((xs - x2) ** 2 + (ys - y2) ** 2) / (2 * SIGMA ** 2)))
    return [line, hilt, tip]


def _near_map(blades, xs, ys):
    """the nearness target: each enemy sword's nearness (its 5th number, from the depth
    teacher) along its line; -> (map, mask of the pixels that teach it)"""
    val = np.zeros((OUT_H, OUT_W), np.float32)
    msk = np.zeros_like(val)
    for s in blades:
        if len(s) < 5 or s[4] is None:
            continue
        line = _seg_maps([s], xs, ys)[0] > 0.5
        val[line] = s[4]
        msk[line] = 1.0
    return val, msk


def targets(blades, own=None, n_out=N_OUT):
    """blades [[hx,hy,tx,ty(,nearness)]] fractions, own [hx,hy,tx,ty] or None -> [n_out, OUT_H, OUT_W]
    (n_out 7: the 7th map is the enemy swords' nearness)"""
    ys, xs = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    maps = _seg_maps(blades, xs, ys) + _seg_maps([own] if own else [], xs, ys)
    if n_out >= 7:
        maps.append(_near_map(blades, xs, ys)[0])
    return torch.from_numpy(np.stack(maps))


def _crop_seg(s, fx, fy, fs, fh):
    hx, hy, tx, ty = (s[0] - fx) / fs, (s[1] - fy) / fh, (s[2] - fx) / fs, (s[3] - fy) / fh
    return [hx, hy, tx, ty] + list(s[4:]) if all(-0.05 <= v <= 1.05 for v in (hx, hy, tx, ty)) else None


def crop_box(cx, cy, scale, aspect):
    """A window of the network's shape (IN_W:IN_H) around (cx, cy), `scale` of the frame
    width, kept inside the frame. aspect = frame width / height. -> (x0, y0, x1, y1) fractions"""
    cw = scale
    ch = min(1.0, scale * aspect * IN_H / IN_W)
    x0 = min(max(cx - cw / 2, 0.0), 1.0 - cw)
    y0 = min(max(cy - ch / 2, 0.0), 1.0 - ch)
    return x0, y0, x0 + cw, y0 + ch


def enemy_crop(name_x, name_y, aspect):
    """Where to look closely for an enemy's blade, from their name tag: the body hangs below
    the tag and the blade reaches ~a body length around it."""
    return crop_box(name_x, name_y + 0.13, CROP_SCALE, aspect)


def augment(img, blades, own=None, mot=None, out_size=None, blur_p=0.0, hue_p=0.0):
    """Random lighting / colour / flip / zoom so it copes with day, night, fog, sunset, and
    close-up crops around one enemy (what the vision does with far-away enemies). The motion
    map (if any) gets the same flip / zoom, never the lighting changes. out_size: shrink to
    this (the network's input) BEFORE the lighting changes, which then touch 4x fewer pixels.
    hue_p: share of frames whose colours are turned round the colour wheel (blade skins come in red,
    green, purple, orange, dark blue, silver: assets/cosmetics.json); your blade isn't taught on those.
    -> img, blades, own, own_known (False when your blade was cut off by the zoom), mot"""
    own_known = True
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if mot is not None:
            mot = mot.transpose(Image.FLIP_LEFT_RIGHT)
        blades = [[1 - s[0], s[1], 1 - s[2], s[3]] + list(s[4:]) for s in blades]
        if own:
            own = [1 - own[0], own[1], 1 - own[2], own[3]]
    W, H = img.size
    u = random.random()
    box = None
    if u < 0.25:                                  # close-up around an enemy, like the live crops
        if blades and random.random() < 0.8:
            b = random.choice(blades)
            cx = (b[0] + b[2]) / 2 + random.uniform(-0.06, 0.06)
            cy = (b[1] + b[3]) / 2 + random.uniform(-0.06, 0.06)
        else:
            cx, cy = random.uniform(0.25, 0.75), random.uniform(0.3, 0.7)
        box = crop_box(cx, cy, random.uniform(CROP_SCALE * 0.8, CROP_SCALE * 1.5), W / H)
    elif u < 0.65:                                # mild zoom into a random part
        s = random.uniform(0.7, 1.0)
        x0, y0 = random.uniform(0, 1 - s), random.uniform(0, 1 - s)
        box = (x0, y0, x0 + s, y0 + s)
    if box is not None:
        x0, y0, x1, y1 = box
        img = img.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        if mot is not None:
            mw, mh = mot.size
            mot = mot.crop((int(x0 * mw), int(y0 * mh), int(x1 * mw), int(y1 * mh)))
        f = (x0, y0, x1 - x0, y1 - y0)
        blades = [b for b in (_crop_seg(b, *f) for b in blades) if b]
        if own:
            o = _crop_seg(own, *f)
            own_known, own = o is not None, o          # half-visible: don't teach either way
    if out_size is not None:
        img = img.resize(out_size, Image.BILINEAR)
        if mot is not None:
            mot = mot.resize(out_size, Image.BILINEAR)
        if blur_p > 0 and random.random() < blur_p:
            img = motion_blur(img, random.randint(*BLUR_LEN), random.uniform(0, math.pi))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.6, 1.4))
    if hue_p > 0 and random.random() < hue_p:
        img = hue_shift(img, random.uniform(0.08, 0.92))
        own_known = False          # your blade's look is your skin's: don't teach it in other colours
    return img, blades, own, own_known, mot


def hue_shift(img, turn):
    """PIL RGB image with every colour turned `turn` of the way round the colour wheel (0-1):
    a red enemy blade becomes green / blue / purple, like the other blade skins"""
    h, s_, v = img.convert("HSV").split()
    k = int(round(turn * 256)) % 256
    h = h.point(lambda x: (x + k) % 256)
    return Image.merge("HSV", (h, s_, v)).convert("RGB")


def motion_blur(img, length, angle):
    """PIL image smeared along a line `length` px long at `angle` (a fast swing / quick draw /
    camera turn looks like this at 30 readings a second)"""
    import cv2
    k = np.zeros((length, length), np.float32)
    c = (length - 1) / 2
    dx, dy = math.cos(angle) * c, math.sin(angle) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    k /= max(k.sum(), 1e-6)
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT))


def loss_mask(kind, blades, own, own_known, n_out=N_OUT):
    """Which pixels of the maps the loss looks at.
    Your labels ('you'): every enemy pixel (an unmarked spot really has no enemy blade); the own
    maps only if you marked your blade. Self-training labels ('pseudo'): only the area around
    each blade the network was sure about (it may have missed others, so the rest of the frame
    teaches nothing), at half weight. Nearness (7th map): only along enemy swords that have one."""
    m = np.zeros((n_out, OUT_H, OUT_W), np.float32)
    ys, xs = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    if n_out >= 7:
        m[6] = _near_map(blades, xs, ys)[1]
    if kind == "you":
        m[0:3] = 1.0
        if own is not None and own_known:
            m[3:6] = 1.0
        return torch.from_numpy(m)

    def near(segs):
        out = np.zeros((OUT_H, OUT_W), np.float32)
        for s in segs:
            hx, hy, tx, ty = s[:4]
            x1, y1, x2, y2 = hx * OUT_W, hy * OUT_H, tx * OUT_W, ty * OUT_H
            vx, vy = x2 - x1, y2 - y1
            t = np.clip(((xs - x1) * vx + (ys - y1) * vy) / (vx * vx + vy * vy + 1e-6), 0, 1)
            d = np.hypot(xs - (x1 + t * vx), ys - (y1 + t * vy))
            out = np.maximum(out, (d <= PSEUDO_RADIUS).astype(np.float32))
        return out * PSEUDO_WEIGHT
    m[0:3] = near(blades)
    if own is not None and own_known:
        m[3:6] = near([own])
    return torch.from_numpy(m)


def dataset():
    """-> [(path, enemy blades, own blade or None, "you")] for frames you confirmed"""
    labels = load_labels()
    items = []
    for name, lab in sorted(labels.items()):
        p = FRAMES / name
        if (lab.get("done") and lab.get("source") not in ("auto", "pseudo") and p.exists()
                and not P.is_lfs_pointer(p)):          # a clone without the training frames
            items.append((p, lab.get("blades", []), lab.get("own"), "you"))
    return items


def pseudo_dataset(limit=PSEUDO_MAX):
    """Frames labelled by self-training (not checked by you): only what the network was sure
    of AND what stayed put across neighbouring frames. Up to `limit`, newest first.
    From labels.json (old ones) and labels_pseudo.json, through the label store: stale labels,
    other people's videos and held-out frames / near copies are left out (akayuki_labels.py)."""
    import akayuki_labels as L
    labels = L.usable_pseudo(LABELS.parent)
    items = []
    for name, lab in sorted(labels.items(), reverse=True):
        p = FRAMES / name
        if p.exists():
            bl, own = lab.get("suggest", []), lab.get("suggest_own")
            if bl or own:
                items.append((p, bl, own, "pseudo"))
    if SPLIT_MODE == "frozen":    # never from a held-out session, a pending session or near a held-out frame
        import akayuki_heldout as H
        F = H.Frozen()
        items = [it for it in items if F.train_ok(it[0].name)]
    return items[:limit]


# "moving": held-out frames recomputed from the current labels (as before; they move as labels grow).
# "frozen": the frozen list in data/heldout/frames_blade.json (akayuki_heldout.py, always-on design
# 4.1): new labels never move a held-out frame, new frames go to a side by their session, and
# evaluation refuses to run if a held-out file changed. Milestone M4 switches the default.
SPLIT_MODE = "moving"


def split(items, block=6, every=6):
    """Held-out frames in whole runs of neighbours (frames 1 s apart look almost the same,
    so a random split would just test on copies of training frames)."""
    if SPLIT_MODE == "frozen":
        import akayuki_heldout as H
        return H.split_frozen(items)
    items = sorted(items, key=lambda it: it[0].name)
    # clip frames are 1/6 s apart (near copies of each other): all of them train, none tests
    clip = [it for it in items if it[0].name.startswith("clip_")]
    items = [it for it in items if not it[0].name.startswith("clip_")]
    val, tr = [], list(clip)
    for k, it in enumerate(items):
        (val if (k // block) % every == every // 2 else tr).append(it)
    return val, tr


def _cache(paths, width=CACHE_W):
    """frames kept in memory at `width` (sharp enough for 2.5x close-up crops)"""
    imgs = {}
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.width > width:
                im = im.resize((width, round(width * im.height / im.width)), Image.BILINEAR)
            imgs[p] = im
    return imgs


def _motion_cache(paths, imgs):
    """motion maps of the frames that have one, at the cached frame's size"""
    mots = {}
    for p in paths:
        m = load_motion(p.name)
        if m is not None:
            mots[p] = m.resize(imgs[p].size, Image.BILINEAR) if p in imgs else m
    return mots


class TrainFrames(torch.utils.data.Dataset):
    """Training samples, made in DataLoader worker processes while the GPU trains on the
    previous batches. Each worker reads the JPEG itself (no 600 MB frame cache copied into every
    worker), crops / flips / shrinks it to the network size, then changes the lighting.
    -> (input [N_IN, IN_H, IN_W], targets [6, OUT_H, OUT_W], loss mask [6, OUT_H, OUT_W])"""

    def __init__(self, items, fmt, motion, n_out=N_OUT, blur_p=0.0, hue_p=0.0):
        self.items = [(str(p), bl, own, kind) for p, bl, own, kind in items]
        self.fmt, self.motion, self.n_out, self.blur_p, self.hue_p = fmt, motion, n_out, blur_p, hue_p

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if (IN_W, IN_H, N_IN) != self.fmt:      # a fresh worker process starts at the defaults
            set_format(*self.fmt)
        p, bl, own, kind = self.items[i]
        with Image.open(p) as im:
            img = im.convert("RGB")
        mot = None
        if self.motion and random.random() >= MOTION_DROP:
            mot = load_motion(p)
            if mot is not None and mot.size != img.size:
                mot = mot.resize(img.size, Image.BILINEAR)
        img, bb, oo, known, mot = augment(img, bl, own, mot, out_size=(IN_W, IN_H), blur_p=self.blur_p,
                                           hue_p=self.hue_p)
        return (to_input(img, mot), targets(bb, oo, self.n_out),
                loss_mask(kind, bb, oo, known, self.n_out))


def _worker_init(_):
    torch.set_num_threads(1)                    # 6 workers x 1 thread, not 6 x 24


def _loader(items, batch, motion, workers=None, n_out=N_OUT, blur_p=0.0, hue_p=0.0):
    """DataLoader with worker processes and prefetching; falls back to the main process."""
    ds = TrainFrames(items, (IN_W, IN_H, N_IN), motion, n_out, blur_p, hue_p)
    if workers is None:
        workers = TRAIN_WORKERS
    kw = dict(batch_size=batch, shuffle=True, drop_last=False, pin_memory=DEV == "cuda",
              generator=torch.Generator().manual_seed(0))
    if workers > 0:
        kw.update(num_workers=workers, persistent_workers=True, prefetch_factor=4,
                  worker_init_fn=_worker_init)
    return torch.utils.data.DataLoader(ds, **kw)


def _cpus():
    try:
        import os
        return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    except Exception:
        return 2


TRAIN_WORKERS = max(0, min(6, _cpus() // 2 - 1))     # 24 logical CPUs -> 6
TRAIN_BATCH = 16
TRAIN_LR = 2e-3                                       # at batch 16
NEAR_WEIGHT = 1.0        # how much the nearness output counts in the loss (vs blade finding)
# training frames given a motion-blur streak (fast swings, quick draws). Tried 26/11 (held-out /
# motion-blurred held-out F1): none 0.52 / 0.36 (in use), 30% 0.45 / 0.41, 15% 0.44 / 0.33: helps
# blurred frames only at a cost on sharp ones, so off; train(blur=0.3) to try again.
BLUR_P = 0.0
BLUR_LEN = (3, 11)       # its length in network pixels (384 wide)
# Blade skins (assets/cosmetics.json, 7 Dec 2026): enemy blades can be red, green, purple, orange, dark
# blue, striped, silver or a pine branch, but the labelled frames so far show few colours. HUE_P = share
# of training frames turned round the colour wheel so enemy blades are learned by shape, not colour.
# Measured 9 Dec (bench/sword_model_compare.py, same 126 held-out frames, 120 epochs): hue 0.3 held-out
# F1 0.347 vs 0.410 with it off, your blade 88% vs 90%. Worse, so off. The held-out frames have few
# non-red enemy skins, so a gain there can't show yet: try again once such frames are labelled.
HUE_P = 0.0
# torch.compile (lab, design 8.6 / 14.5; tools/akayuki_compile.py sets up Triton + MSVC, falls back
# to eager). TRAIN_COMPILE: "off" or a torch.compile mode for the training forward/backward.
# BLADE_RUNNER: how BladeDetector runs the FP16 net on CUDA: "graph" = hand-written CUDA graph
# (14.2), "compile" = torch.compile(mode="reduce-overhead") (CUDA graphs recorded by Inductor),
# "eager". Measured 04/12 (docs/DEVELOPMENT_NOTES.md, "torch.compile in lab"): compiled training
# step 114 -> 30 ms (p50, eager cuDNN FP16 BatchNorm was 82% of the GPU time), same first-step
# loss; the "compile" runner is faster but changed the replay bench's events, so "graph" stays.
TRAIN_COMPILE = "default"
BLADE_RUNNER = "graph"


# ------------------------------------------------------------------------- train
def _with_nearness(items):
    """training items whose enemy swords carry the depth teacher's nearness as a 5th number
    (only where the teacher read exactly these swords: python tools/akayuki_depth.py label)"""
    try:
        import akayuki_depth
        T = akayuki_depth.load_teacher()
    except Exception:
        T = {}
    out, seen = [], set()
    for p, bl, own, kind in items:
        t = T.get(p.name)
        if t and t.get("blades") == bl and bl:
            bl = [list(s) + [float(v)] for s, v in zip(bl, t["near"])]
            seen.add((p.name, len(bl)))
        out.append((p, bl, own, kind))
    # distinct swords: train() shows enemy-blade frames twice, which doubled this count (and halved its gate)
    return out, sum(k for _, k in seen)


def train(epochs=120, post=print, batch=None, path=None, use_pseudo=True, size=None, motion=None,
          workers=None, lr=None, nearness=None, blur=None, near_weight=None, compile_mode=None,
          eval_every=5, log=None, hue=None, seed=0, exclude=None, pseudo=None):
    """eval_every: epochs between held-out checks (the best check is the one saved); log: a list
    that gets one dict per epoch (seconds, loss, held-out scores) for tools/akayuki_epochs.py.
    seed: random seed (the promotion rule trains two). exclude: hand-labelled frames left out of training:
    "pro video" = frames from other people's videos (ext_* and self_ext_*, akayuki_heldout.is_own_footage),
    any other text = names starting with it, "" = nothing, None = follow the ext_* decision in
    training_filters.json (akayuki_promote.py). pseudo: the self-trained frames to use (None: read them now;
    the promotion tools pass one fixed list so every run of a comparison gets the same ones).
    SPLIT_MODE "frozen": the best epoch and the threshold are chosen on a calibration slice of the
    training frames (held out of training too), never on the held-out frames (design 4.1)."""
    path = P.save_path(path or NET_PATH)              # a shipped model pack stays as shipped
    compile_mode = TRAIN_COMPILE if compile_mode is None else compile_mode
    blur = BLUR_P if blur is None else blur
    hue = HUE_P if hue is None else hue
    near_w = NEAR_WEIGHT if near_weight is None else near_weight
    batch = batch or TRAIN_BATCH
    lr = lr or TRAIN_LR * (batch / 16) ** 0.5     # bigger batches take bigger steps
    size = size or TRAIN_SIZE
    motion = TRAIN_MOTION if motion is None else motion
    set_format(size[0], size[1], 4 if motion else 3)
    items = dataset()
    if len(items) < 30:
        post(f"Only {len(items)} labelled frames. Label at least ~100 (300 is better) with:  "
             "python tools/akayuki_label.py")
        return None
    random.seed(seed)
    torch.manual_seed(seed)
    val, tr = split(items)
    if exclude is None:
        try:
            import akayuki_promote as PR
            exclude = None if PR.ext_filter().get("use", True) else PR.EXT_EXCLUDE
        except Exception:  # noqa: BLE001
            exclude = None
    n_excl = 0
    if exclude:
        import akayuki_promote as PR
        n_excl = sum(1 for it in tr if PR.is_excluded(it[0].name, exclude))
        tr = [it for it in tr if not PR.is_excluded(it[0].name, exclude)]
    check = val                                    # what picks the best epoch and the threshold
    if SPLIT_MODE == "frozen":
        check, tr = calibration_split(tr)
    n_lab_tr = len(tr)
    tr = tr + [it for it in tr if it[1]]          # enemy blades are rare: show those frames twice
    pseudo = (pseudo_dataset() if pseudo is None else list(pseudo)) if use_pseudo else []
    tr += pseudo
    # how near each enemy sword is (7th output) where the depth teacher has read the frame
    n_near = 0
    if nearness is None or nearness:
        tr, n_near = _with_nearness(tr)
    n_out = 7 if n_near >= 50 else N_OUT
    # only the held-out frames are kept in memory (for the checks every 5 epochs); training
    # frames are read and prepared by the loader's worker processes
    imgs = _cache({it[0] for it in check})
    mots = _motion_cache({it[0] for it in check}, imgs) if motion else {}
    n_mot = sum(1 for it in items + pseudo if (MOTION_DIR / (it[0].stem + ".png")).exists()) if motion else 0
    n_bl = sum(len(it[1]) for it in items)
    n_own = sum(1 for it in items if it[2])
    post(f"Training BladeNet {IN_W}x{IN_H}{' + motion' if motion else ''} on {n_lab_tr} frames "
         f"({n_bl} enemy blades, {n_own} of your blade in {len(items)} frames)"
         + (f" + {len(pseudo)} self-trained frames" if pseudo else "")
         + (f"; {n_mot} frames have a motion map" if motion else "")
         + (f"; nearness taught on {n_near} enemy sword showings" if n_out >= 7 else "")
         + (f"; {hue * 100:.0f}% of frames recoloured (blade skins)" if hue else "")
         + (f"; {n_excl} frames left out ({exclude!r})" if n_excl else "")
         + (f", checking on {len(check)} calibration frames (training side; {len(val)} frozen held-out "
            f"frames untouched)" if check is not val else f", checking on {len(val)} held-out frames")
         + f", seed {seed}, on {DEV}")
    try:
        loader = _loader(tr, batch, motion, workers, n_out, blur, hue)
        it0 = iter(loader)                       # start the workers now (fails here, not mid-run)
    except Exception as e:
        post(f"  (parallel data loading unavailable: {e}; preparing frames in this process)")
        loader = _loader(tr, batch, motion, 0, n_out, blur, hue)
        it0 = None
    if DEV == "cuda":
        torch.backends.cudnn.benchmark = True    # fixed input size: let cuDNN pick its fastest kernels
    net = BladeNet(n_out, N_IN).to(DEV).to(memory_format=torch.channels_last)
    fwd = net                                    # what the training steps call
    if compile_mode not in (None, "", "off", "eager") and DEV == "cuda":
        import akayuki_compile
        fwd = akayuki_compile.compile_model(net, compile_mode, post, dynamic=False)
        if fwd is not net:
            post(f"  torch.compile(mode={compile_mode!r}): the first batches are slow while it compiles")
    steps = len(loader)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps)
    # blades are thin and rare; a lower line weight keeps the found lines thin (clean ends)
    pw = torch.tensor([10.0, 60.0, 60.0, 10.0, 60.0, 60.0], device=DEV).view(1, 6, 1, 1)
    amp = DEV == "cuda"
    # FP16 training: half-precision maths, full-precision master weights, and loss scaling so
    # small gradients don't round to zero in FP16
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state = -1.0, None
    for ep in range(epochs):
        t_ep = time.perf_counter()
        net.train()
        tot = torch.zeros((), device=DEV)
        batches = it0 if (ep == 0 and it0 is not None) else iter(loader)
        for x, t, m in batches:
            x = x.to(DEV, non_blocking=True).contiguous(memory_format=torch.channels_last)
            t = t.to(DEV, non_blocking=True)
            m = m.to(DEV, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                try:
                    out = fwd(x)
                except Exception as e:
                    if fwd is net:
                        raise
                    post(f"  (torch.compile failed: {type(e).__name__}: {str(e).strip()[:160]}; "
                         "training eager)")
                    fwd = net
                    out = net(x)
            o = out.float()
            l = F.binary_cross_entropy_with_logits(o[:, :6], t[:, :6], pos_weight=pw, reduction="none") * m[:, :6]
            loss = l[:, :3].sum() / m[:, :3].sum().clamp(min=1) + l[:, 3:6].sum() / m[:, 3:6].sum().clamp(min=1)
            if n_out >= 7:                       # nearness along the enemy swords (soft 0..1 target)
                ln = F.binary_cross_entropy_with_logits(o[:, 6], t[:, 6], reduction="none") * m[:, 6]
                loss = loss + near_w * ln.sum() / m[:, 6].sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.detach()
        t_train = time.perf_counter() - t_ep
        mtr = None
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            mtr = evaluate(net, check, imgs, mots=mots)
            post(f"  epoch {ep + 1}/{epochs}  loss {float(tot) / steps:.4f}  held-out: found "
                 f"{mtr['recall'] * 100:.0f}% of enemy blades, {mtr['precision'] * 100:.0f}% of finds "
                 f"were real, hilt/tip right {mtr['orient'] * 100:.0f}%, your blade "
                 f"{mtr['own'] * 100:.0f}%")
            score = mtr["f1"] + 0.25 * mtr["own"]
            if score >= best and ep + 1 >= epochs // 4:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if log is not None:
            log.append({"epoch": ep + 1, "seconds": t_train, "train": float(tot) / steps,
                        "score": None if mtr is None else mtr["f1"] + 0.25 * mtr["own"],
                        "f1": None if mtr is None else mtr["f1"], "own": None if mtr is None else mtr["own"]})
    net.load_state_dict(best_state)
    thr, m = tune_threshold(net, check, imgs, mots)
    P.save_model({"state": best_state, "n_out": n_out, "n_in": N_IN, "n_train": len(items) - len(val),
                "n_val": len(val), "n_cal": len(check) if check is not val else 0, "seed": seed,
                "exclude": exclude, "n_excluded": n_excl, "n_pseudo": len(pseudo), "f1": m["f1"], "own": m["own"],
                "precision": m["precision"], "recall": m["recall"], "thr": thr,
                "in_size": (IN_W, IN_H), "crops": True, "n_motion": len(mots), "hue_p": hue}, path)
    use_e = "the coach will use it for enemy blades" if m["f1"] >= MIN_F1 else \
        f"enemy blades: below {MIN_F1:.2f}, so the coach keeps the old line finder (label more enemy blades)"
    use_o = "it reads your blade" if m["own"] >= MIN_OWN else "your blade: the colour rules stay"
    post(f"Saved {path.name}: held-out enemy F1 {m['f1']:.2f} (found {m['recall'] * 100:.0f}%, "
         f"real {m['precision'] * 100:.0f}%) at threshold {thr:.2f}, your blade right "
         f"{m['own'] * 100:.0f}%. {use_e}; {use_o}.")
    return net


def calibration_split(tr, block=6, every=6):
    """-> (calibration, rest) of training items: whole runs of `block` neighbours, 1 run in `every`
    (split()'s old rule, applied to the training side). Clip frames (1/6 s apart) always train."""
    items = sorted(tr, key=lambda it: it[0].name)
    cal, rest = [], []
    k = 0
    for it in items:
        if it[0].name.startswith("clip_"):
            rest.append(it)
            continue
        (cal if (k // block) % every == every // 2 else rest).append(it)
        k += 1
    return cal, rest


def tune_threshold(net, items, imgs=None, mots=None):
    best = None
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        m = evaluate(net, items, imgs, thr, mots)
        if best is None or m["f1"] > best[1]["f1"] + 1e-9:
            best = (thr, m)
    return best


# ------------------------------------------------------------------------ predict
def blades_from_prob(prob, thr=0.5):
    """prob [B, 6 or 7, OUT_H, OUT_W] (sigmoid output, any device) -> per image
    (enemy blades, your blade or None). With a 7th map each enemy blade also gets "near"
    (0 far .. 1 near, learned from the depth teacher)."""
    n6 = prob.shape[1] >= 6
    n7 = prob.shape[1] >= 7
    # The small maps go to the CPU once, and the blobs are found there too: on the GPU every
    # blob search waited for it 4-5 times (8 searches a frame with close-ups), and live the
    # GPU is busy drawing Roblox, so those waits were ~1/4 of the vision's time.
    cpu = prob.float().cpu().numpy()
    on_cpu = _cv2 is not None
    if not on_cpu:
        masks = torch.stack([prob[:, 0] > thr, prob[:, 3] > 0.5], 1) if n6 else (prob[:, :1] > thr)
    out = []
    for k in range(prob.shape[0]):
        m_en = cpu[k, 0] > thr if on_cpu else masks[k, 0]
        en = _segments(cpu[k, 0:3], m_en, cpu[k, 6] if n7 else None)
        own = []
        if n6:
            own = _segments(cpu[k, 3:6], cpu[k, 3] > 0.5 if on_cpu else masks[k, 1])
        out.append((en, own[0] if own else None))
    return out


try:
    import cv2 as _cv2
except Exception:                       # no OpenCV: blobs are found on the GPU instead
    _cv2 = None


def _blobs_np(m, min_px=4):
    """The blob numbers _segments needs, for a bool numpy mask, on the CPU. Same 8-neighbour
    blobs and the same maths as akayuki_vision.blobs (which does it on the GPU)."""
    if not m.any():
        return None
    n, lab = _cv2.connectedComponents(m.astype(np.uint8), connectivity=8, ltype=_cv2.CV_32S)
    ys, xs = np.nonzero(m)                                # row-major, like torch.nonzero
    inv = lab[ys, xs] - 1                                 # labels are 1..K, all used
    K = n - 1
    xf, yf = xs.astype(np.float64), ys.astype(np.float64)
    cnt = np.bincount(inv, minlength=K).astype(np.float64)

    def mean(v):
        return np.bincount(inv, weights=v, minlength=K) / cnt
    cx, cy = mean(xf), mean(yf)
    vxx, vyy, vxy = mean(xf * xf) - cx * cx, mean(yf * yf) - cy * cy, mean(xf * yf) - cx * cy
    th = 0.5 * np.arctan2(2 * vxy, vxx - vyy)
    dx, dy = np.cos(th), np.sin(th)
    proj = (xf - cx[inv]) * dx[inv] + (yf - cy[inv]) * dy[inv]
    perp = -(xf - cx[inv]) * dy[inv] + (yf - cy[inv]) * dx[inv]

    def lo_hi(v):
        lo, hi = np.full(K, np.inf), np.full(K, -np.inf)
        np.minimum.at(lo, inv, v)
        np.maximum.at(hi, inv, v)
        return lo, hi
    pmin, pmax = lo_hi(proj)
    qmin, qmax = lo_hi(perp)
    f32 = np.float32
    length, width = (pmax - pmin + 1).astype(f32), (qmax - qmin + 1).astype(f32)
    return {"n": cnt.astype(f32), "cx": cx.astype(f32), "cy": cy.astype(f32),
            "dx": dx.astype(f32), "dy": dy.astype(f32), "pmin": pmin.astype(f32),
            "pmax": pmax.astype(f32), "length": length, "width": width,
            "elong": length / np.maximum(width, 1.0), "keep": cnt >= min_px,
            "inv": inv, "ys": ys, "xs": xs}


@torch.no_grad()
def predict_all(net, x, thr=0.5):
    """x [B, 3, IN_H, IN_W] on DEV -> list (per image) of (enemy blades, your blade or None);
    a blade is {"hilt": (x, y), "tip": (x, y), "conf": c, "len": l} in fractions of the image."""
    net.eval()
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        prob = torch.sigmoid(net(x)).float()
    return blades_from_prob(prob, thr)


@torch.no_grad()
def uncertainty(net, x):
    """How unsure the network is about each image (higher = more worth labelling by hand):
    the amount of 'maybe a blade' (probability 0.15-0.85) in the enemy map, plus half that
    for your own blade. x [B, 3, IN_H, IN_W] -> numpy [B]"""
    net.eval()
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        p = torch.sigmoid(net(x)).float()
    unsure = (4 * p * (1 - p)) * ((p > 0.15) & (p < 0.85))
    return (unsure[:, 0].flatten(1).sum(1) + 0.5 * unsure[:, 3].flatten(1).sum(1)).cpu().numpy()


def predict(net, x, thr=0.5):
    """enemy blades only (per image)"""
    return [en for en, _ in predict_all(net, x, thr)]


# One blob with 2 hilts + 2 tips = two blades touching (dual wield, a clash): split it. Measured
# 26/11 (settings below, tuned on training frames): 15 frames with 2 swords close together F1
# 0.50 -> 0.84-0.89, but held-out frames 0.491 -> 0.459 (on unseen frames the peaks are less
# reliable). Off until there are more dual-wield labels to tune it on.
SPLIT_CROSSED = False
SPLIT_THR = 0.7          # both hilt and both tip peaks at least this strong
SPLIT_SEP = 8.0          # peaks at least this far apart (output pixels)
SPLIT_ANGLE = 0.0        # the two blades differ in direction by at least this (degrees)


def _peaks(vals, xs, ys, thr=0.3, sep=4.0):
    """up to 2 well-separated peaks (index into xs / ys) of a heat map over one blob's pixels"""
    order = np.argsort(-vals)
    out = []
    for i in order[:200]:
        if vals[i] < thr:
            break
        if all(math.hypot(xs[i] - xs[j], ys[i] - ys[j]) >= sep for j in out):
            out.append(i)
            if len(out) == 2:
                break
    return out


def _split_pair(xs, ys, hilt, tip, line, near, min_len):
    """If one blob holds two hilts AND two tips (two blades crossing / touching), -> the two
    blades (pairing hilts to tips so both lines run along the blob), else None."""
    hp = _peaks(hilt[ys, xs], xs, ys, SPLIT_THR, SPLIT_SEP)
    tp = _peaks(tip[ys, xs], xs, ys, SPLIT_THR, SPLIT_SEP)
    if len(hp) < 2 or len(tp) < 2:
        return None
    on = set(zip(xs.tolist(), ys.tolist()))

    def support(a, b):          # share of points along a -> b that lie on (or next to) the blob
        n = 0
        for f in np.linspace(0, 1, 9):
            x = round(xs[a] + (xs[b] - xs[a]) * f)
            y = round(ys[a] + (ys[b] - ys[a]) * f)
            n += any((x + dx, y + dy) in on for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        return n / 9
    best = None
    for (h1, h2), (t1, t2) in (((hp[0], hp[1]), (tp[0], tp[1])), ((hp[0], hp[1]), (tp[1], tp[0]))):
        segs = ((h1, t1), (h2, t2))
        if any(math.hypot(xs[t] - xs[h], ys[t] - ys[h]) < 0.6 * min_len for h, t in segs):
            continue
        a1 = math.atan2(ys[segs[0][1]] - ys[segs[0][0]], xs[segs[0][1]] - xs[segs[0][0]])
        a2 = math.atan2(ys[segs[1][1]] - ys[segs[1][0]], xs[segs[1][1]] - xs[segs[1][0]])
        dang = abs((a1 - a2 + math.pi) % (2 * math.pi) - math.pi)
        if math.degrees(min(dang, math.pi - dang)) < SPLIT_ANGLE:
            continue                                  # two near-parallel halves of one blade
        s = min(support(h, t) for h, t in segs)
        if s >= 0.75 and (best is None or s > best[0]):
            best = (s, segs)
    if best is None:
        return None
    out = []
    pts = np.stack([xs, ys], 1).astype(np.float32)
    d = []
    for h, t in best[1]:          # each blob pixel goes to the nearer of the two lines
        a, b = pts[h], pts[t]
        v = b - a
        u = np.clip(((pts - a) @ v) / max(float(v @ v), 1e-6), 0, 1)
        d.append(np.hypot(*(pts - (a + u[:, None] * v)).T))
    mine = np.argmin(np.stack(d), 0)
    for k, (h, t) in enumerate(best[1]):
        sel = mine == k
        b = {"hilt": (float(xs[h]) / OUT_W, float(ys[h]) / OUT_H), "tip": (float(xs[t]) / OUT_W, float(ys[t]) / OUT_H),
             "conf": float(line[ys[sel], xs[sel]].mean()) if sel.any() else 0.0,
             "len": math.hypot(xs[t] - xs[h], ys[t] - ys[h]) / OUT_W, "split": True}
        if near is not None and sel.any():
            b["near"] = float(near[ys[sel], xs[sel]].mean())
        out.append(b)
    return out


def _segments(p, m, near=None):
    """p: numpy [3, OUT_H, OUT_W] line/hilt/tip probabilities; m: bool line mask (any device);
    near: optional nearness map [OUT_H, OUT_W] (each blade gets its mean over the blade)"""
    line, hilt, tip = p[0], p[1], p[2]
    if isinstance(m, np.ndarray):
        bl = _blobs_np(m, min_px=4)
    else:
        from akayuki_vision import blobs
        bl = blobs(m, None, min_px=4)
    if bl is None:
        return []
    min_len = MIN_LEN * OUT_W
    np_ = lambda a: a.cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    ys_all, xs_all, inv = np_(bl["ys"]), np_(bl["xs"]), np_(bl["inv"])
    res = []
    for k in np.nonzero(bl["keep"])[0]:
        ys_k = ys_all[inv == k]
        xs_k = xs_all[inv == k]
        if SPLIT_CROSSED:
            two = _split_pair(xs_k, ys_k, hilt, tip, line, near, min_len)
            if two:
                res += two
                continue
        # Ends from the hilt / tip heat maps: short blades come out as fat blobs whose long
        # axis is unreliable, but the network still marks where the hilt and tip are.
        hv, tv = hilt[ys_k, xs_k], tip[ys_k, xs_k]
        ih, it = int(hv.argmax()), int(tv.argmax())
        h = (float(xs_k[ih]), float(ys_k[ih]))
        t = (float(xs_k[it]), float(ys_k[it]))
        if float(hv[ih]) > 0.25 and float(tv[it]) > 0.25 and math.dist(h, t) >= 0.6 * min_len:
            length = math.dist(h, t)
        else:
            # no clear ends: fall back to the blob's long axis (only for line-shaped blobs)
            if bl["length"][k] < min_len or bl["elong"][k] < 2.0:
                continue
            cx, cy, dx, dy = bl["cx"][k], bl["cy"][k], bl["dx"][k], bl["dy"][k]
            e1 = (cx + dx * bl["pmin"][k], cy + dy * bl["pmin"][k])
            e2 = (cx + dx * bl["pmax"][k], cy + dy * bl["pmax"][k])

            def heat(mp, e):
                # blade ends can land just off the map: clamp, or the window would be empty
                x = min(max(int(round(e[0])), 0), mp.shape[1] - 1)
                y = min(max(int(round(e[1])), 0), mp.shape[0] - 1)
                return float(mp[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max())
            # the end with more "hilt" (and less "tip") is the hilt
            if heat(hilt, e1) + heat(tip, e2) >= heat(hilt, e2) + heat(tip, e1):
                h, t = e1, e2
            else:
                h, t = e2, e1
            length = float(bl["length"][k])
        conf = float(line[ys_k, xs_k].mean())
        b = {"hilt": (h[0] / OUT_W, h[1] / OUT_H), "tip": (t[0] / OUT_W, t[1] / OUT_H),
             "conf": conf, "len": length / OUT_W}
        if near is not None:
            b["near"] = float(near[ys_k, xs_k].mean())
        res.append(b)
    res.sort(key=lambda b: -b["conf"] * b["len"])
    return res


def _seg_err(b, lab):
    """-> (worst endpoint error, flipped?) between a found blade and a labelled one"""
    hx, hy, tx, ty = lab
    d1 = max(math.hypot(b["hilt"][0] - hx, b["hilt"][1] - hy), math.hypot(b["tip"][0] - tx, b["tip"][1] - ty))
    d2 = max(math.hypot(b["hilt"][0] - tx, b["hilt"][1] - ty), math.hypot(b["tip"][0] - hx, b["tip"][1] - hy))
    return min(d1, d2), d2 < d1


def _match(pred, labs, tol=0.04):
    """greedy matching of found and labelled blades by endpoint distance.
    Labelled blades shorter than MIN_LEN (pointing at the camera: a dot, not a line) can't be
    found as lines, so they don't count as missed, and a find on one isn't counted as wrong.
    -> (hits, hilt/tip right, labels that count, finds that count)"""
    used, hits, orient, neutral = set(), 0, 0, 0
    short = {j for j, s in enumerate(labs) if math.hypot(s[2] - s[0], s[3] - s[1]) < MIN_LEN}
    for b in pred:
        best, bj, flip = 9.0, None, False
        for j, s in enumerate(labs):
            if j in used:
                continue
            d, f = _seg_err(b, s)
            if d < best:
                best, bj, flip = d, j, f
        if bj is not None and best <= tol * 2.5:
            used.add(bj)
            if bj in short:
                neutral += 1
            else:
                hits += 1
                orient += not flip
    return hits, orient, len(labs) - len(short), len(pred) - neutral


def evaluate(net, items, imgs=None, thr=0.5, mots=None, rows=False):
    """held-out scores; a motion network gets each frame's motion map when there is one
    (mots: {path: map}; None = load from data/blade_frames/motion). rows=True: also "rows", one
    {name, tp, n_pred, n_lab, own_ok, own_n} per frame (the promotion rule's bootstrap)"""
    tp = n_pred = n_lab = ori = 0
    own_ok = own_n = 0
    per = []
    use_mot = getattr(net, "n_in", 3) == 4

    def mot(p):
        if not use_mot:
            return None
        return mots.get(p) if mots is not None else load_motion(p.name)
    for b in range(0, len(items), 16):
        chunk = items[b:b + 16]
        x = torch.stack([to_input(imgs[it[0]] if imgs else Image.open(it[0]), mot(it[0]))
                         for it in chunk]).to(DEV)
        for (preds, own_p), it in zip(predict_all(net, x, thr), chunk):
            labs = it[1]
            h, o, nl, npred = _match(preds, labs)
            tp += h
            ori += o
            n_pred += npred
            n_lab += nl
            own = it[2] if len(it) > 2 else None
            o_n = o_ok = 0
            if own and math.hypot(own[2] - own[0], own[3] - own[1]) >= MIN_LEN:
                o_n = 1
                if own_p is not None:
                    d, flip = _seg_err(own_p, own)
                    o_ok = int(d <= 0.1 and not flip)
            own_n += o_n
            own_ok += o_ok
            if rows:
                per.append({"name": it[0].name, "tp": h, "n_pred": npred, "n_lab": nl, "own_ok": o_ok, "own_n": o_n})
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_lab if n_lab else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {"precision": prec, "recall": rec, "f1": f1, "orient": ori / tp if tp else 0.0,
           "own": own_ok / own_n if own_n else 0.0, "n_lab": n_lab, "n_pred": n_pred}
    if rows:
        out["rows"] = per
    return out


def _blade_err(a, b):
    """worst endpoint distance between two found blades (either way round)"""
    return _seg_err(a, [b["hilt"][0], b["hilt"][1], b["tip"][0], b["tip"][1]])[0]


CROP_NEW_CONF = 0.8     # a blade ONLY a close-up saw must be this sure (close-ups see more junk)


def merge_crops(full, crops, new_conf=None):
    """full: enemy blades found in the whole frame; crops: [(box, blades found in that crop)].
    A blade seen in a close-up replaces the same blade from the whole frame (the close-up is
    sharper); a blade only the close-up saw is added if it is very sure (new_conf)."""
    new_conf = CROP_NEW_CONF if new_conf is None else new_conf
    out = [dict(b) for b in full]
    for (x0, y0, x1, y1), found in crops:
        sw, sh = x1 - x0, y1 - y0
        for b in found:
            # a blade running off the close-up's edge is only partly in it: the whole-frame
            # view of that one is better
            if any(v < 0.03 or v > 0.97 for v in (*b["hilt"], *b["tip"])):
                continue
            m = {"hilt": (x0 + b["hilt"][0] * sw, y0 + b["hilt"][1] * sh),
                 "tip": (x0 + b["tip"][0] * sw, y0 + b["tip"][1] * sh),
                 "conf": b["conf"], "len": b["len"] * sw, "crop": True}
            if "near" in b:
                m["near"] = b["near"]
            j = min(range(len(out)), key=lambda k: _blade_err(out[k], m), default=None)
            if j is not None and _blade_err(out[j], m) <= 0.05:
                m["conf"] = max(m["conf"], out[j]["conf"])
                if "near" in m and "near" in out[j]:          # two looks at the same blade
                    m["near"] = 0.5 * (m["near"] + out[j]["near"])
                out[j] = m
            elif m["conf"] >= new_conf:
                out.append(m)
    out.sort(key=lambda b: -b["conf"] * b["len"])
    return out


class BladeDetector:
    """What the vision uses: load blade_net.pt once, then find_tensor(image, crops) per frame.
    On CUDA the network runs as a captured CUDA graph (one launch instead of ~60 small ones)."""

    def __init__(self, path=None, device=DEV, runner=None, post=print):
        ck = torch.load(path or NET_PATH, map_location="cpu")
        # older models: 384x208 RGB
        set_format(*ck.get("in_size", (384, 208)), ck.get("n_in", 3))
        self.n_in = N_IN
        self.in_size = (IN_W, IN_H)
        self.net = BladeNet(ck.get("n_out", 3), N_IN)
        self.net.load_state_dict(ck["state"])
        self.net.to(device).eval()
        self.dev = device
        self.thr = ck.get("thr", 0.5)
        self.f1 = ck.get("f1", 0.0)
        self.usable = self.f1 >= MIN_F1                   # good enough for enemy blades
        self.own_score = ck.get("own", 0.0)
        self.own_usable = self.own_score >= MIN_OWN       # good enough for your own blade
        self.crops = bool(ck.get("crops"))                # trained on close-up crops too
        self.has_near = ck.get("n_out", 3) >= 7           # also says how near each enemy blade is
        f1_txt = (f"held-out F1 {ck['f1_crops']:.2f} with close-ups, {self.f1:.2f} whole frame"
                  if ck.get("f1_crops") else f"held-out F1 {self.f1:.2f}")
        self.info = (f"BladeNet ({f1_txt}, your blade {ck.get('own', 0) * 100:.0f}%, "
                     f"{ck.get('n_train', 0)} frames"
                     + (f" + {ck['n_pseudo']} self-trained" if ck.get("n_pseudo") else "")
                     + (", + enemy distance" if self.has_near else "") + ")")
        self.last_own = None
        self._graphs = {}
        self.use_graphs = str(device).startswith("cuda")
        # live reading runs an FP16 copy on the GPU (half the memory traffic); self.net stays
        # FP32 for evaluation / the labeller. On the CPU FP16 is slower, so it stays FP32 there.
        self.half = str(device).startswith("cuda")
        self.fast = copy.deepcopy(self.net).half().eval() if self.half else self.net
        # BLADE_RUNNER "compile": torch.compile(reduce-overhead) instead of the hand-written graph;
        # needs Triton + MSVC (lab), otherwise the hand-written graph is kept
        self.runner = (runner or BLADE_RUNNER) if self.use_graphs else "eager"
        self._compiled = None
        if self.runner == "eager":
            self.use_graphs = False
        elif self.runner == "compile":
            import akayuki_compile

            def prob(x):
                return torch.sigmoid(self.fast(x))
            c = akayuki_compile.compile_model(prob, "reduce-overhead", post, dynamic=False)
            if c is prob:
                self.runner = "graph"
            else:
                self._compiled, self._compiled_ok = c, set()

    @torch.no_grad()
    def _prob(self, x):
        """x [B, 3, IN_H, IN_W] -> sigmoid maps (float32), through a CUDA graph per batch size"""
        if self.half:
            x = x.half()
        if self._compiled is not None:
            B = x.shape[0]
            if B not in self._compiled_ok:       # first call per batch size compiles + records
                try:
                    for _ in range(3):
                        self._compiled(x)
                    self._compiled_ok.add(B)
                except Exception as e:
                    print(f"  (torch.compile failed: {type(e).__name__}; BladeNet back to the CUDA graph)")
                    self._compiled, self.runner = None, "graph"
            if self._compiled is not None:
                torch.compiler.cudagraph_mark_step_begin()
                return self._compiled(x).float()  # .float() copies out of the graph's buffer
        if not self.use_graphs:
            return torch.sigmoid(self.fast(x)).float()
        B = x.shape[0]
        g = self._graphs.get(B)
        if g is None:
            try:
                static_in = torch.zeros_like(x)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self.fast(static_in)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = torch.sigmoid(self.fast(static_in))
                g = self._graphs[B] = (graph, static_in, static_out)
            except Exception:
                self.use_graphs = False
                return torch.sigmoid(self.fast(x)).float()
        graph, static_in, static_out = g
        static_in.copy_(x)
        graph.replay()
        return static_out.float()

    def _fit(self, img_t, mot=None):
        """float [3, h, w] 0..255 (+ motion [1, h', w'] 0..1) -> the network's input [1, N_IN, IN_H, IN_W]"""
        x = F.interpolate(img_t[None] / 255.0, size=(IN_H, IN_W), mode="bilinear",
                          align_corners=False, antialias=img_t.shape[-1] > IN_W)
        if self.n_in == 4:
            if mot is None:
                m = torch.zeros(1, 1, IN_H, IN_W, device=x.device, dtype=x.dtype)
            else:
                m = F.interpolate(mot[None].to(x.dtype), size=(IN_H, IN_W), mode="bilinear",
                                  align_corners=False, antialias=mot.shape[-1] > IN_W)
            x = torch.cat([x, m], 1)
        return x

    @staticmethod
    def _crop_motion(mot, box):
        if mot is None:
            return None
        h, w = mot.shape[-2:]
        x0, y0, x1, y1 = box
        return mot[:, int(y0 * h):max(int(y0 * h) + 2, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 2, int(x1 * w))]

    @torch.no_grad()
    def find_tensor(self, img_t, crops=None, motion=None):
        """img_t: float [3, h, w] 0..255 on the device (the vision's working image).
        crops: optional [(box (x0, y0, x1, y1) fractions, float [3, hc, wc] 0..255 crop of
        the FULL-resolution frame)] around far-away enemies, read in the same pass.
        motion: optional float [1, h, w] 0..1 motion map of the working image (motion networks).
        -> enemy blades; your blade as the network sees it is left in self.last_own"""
        crops = crops or []
        x = torch.cat([self._fit(img_t, motion)]
                      + [self._fit(c, self._crop_motion(motion, box)) for box, c in crops])
        res = blades_from_prob(self._prob(x), self.thr)
        en, self.last_own = res[0]
        if crops:
            en = merge_crops(en, [(box, r[0]) for (box, _), r in zip(crops, res[1:])])
        return en


def evaluate_like_coach(path=None, runner=None, names=None, rows=False):
    """Held-out score of a BladeNet file read the way the coach reads live: the vision's
    working image + close-ups of far enemies (by their name tags). -> {f1, recall, precision}
    names: score only the held-out frames with these file names (night school: the frames that
    neither the old nor the new model trained on). None = all held-out frames, as before.
    rows=True: also "rows", one {name, tp, n_pred, n_lab} per frame (the promotion rule's bootstrap)."""
    if SPLIT_MODE == "frozen":
        import akayuki_heldout as H
        H.require_intact()                    # a changed held-out set: scores wouldn't compare
    import akayuki_vision as V
    reader = V.FrameReader()                  # (loads the installed BladeNet: make it first)
    det = BladeDetector(path, runner=runner)  # ... so this one's input size is the one in force
    reader.blade_det = det
    val, _ = split(dataset())
    if names is not None:
        names = set(names)
        val = [it for it in val if it[0].name in names]
    tp = n_pred = n_lab = 0
    per = []
    for p, bl, own, _ in val:
        f = np.asarray(Image.open(p).convert("RGB"))
        img, h, w = reader._prep(f)
        hud, _ = reader.masks(h, w)
        tags = reader._names(img[0], img[1], img[2], hud, w, h)
        en = det.find_tensor(img, reader._enemy_crops(f, tags))
        a, o, n, k = _match(en, bl)
        tp, n_pred, n_lab = tp + a, n_pred + k, n_lab + n
        if rows:
            per.append({"name": p.name, "tp": a, "n_pred": k, "n_lab": n})
    pr, rc = tp / max(n_pred, 1), tp / max(n_lab, 1)
    out = {"f1": 2 * pr * rc / max(pr + rc, 1e-9), "recall": rc, "precision": pr, "n": n_lab,
           "frames": len(val)}
    if rows:
        out["rows"] = per
    return out


def load_detector(require_good=True):
    """the trained detector, or None if there isn't one (or it scored too low to trust)"""
    if not NET_PATH.exists():
        return None
    try:
        det = BladeDetector()
    except Exception:
        return None
    if require_good and not det.usable:
        return None
    return det


# --------------------------------------------------------------------- self-training
SESSION_VIDEO = P.VIDEO


def _sha1(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
HUD_BAR_MIN = 0.65      # measured 25/11: AKAYUKI frames 0.71-0.96, menus / desktop / other games 0.46-0.58


def _hud_bar(rgb):
    """Is this AKAYUKI gameplay? The game's bottom bar is a row of evenly spaced squares, so a
    row through it repeats at the square pitch. -> True if that repeat is strong."""
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    if w != 960:
        a = np.asarray(Image.fromarray(np.ascontiguousarray(a[..., :3])).resize((960, round(960 * h / w)), Image.BOX))
        h, w = a.shape[:2]
    g = a[..., :3].astype(np.float32).mean(2)
    best = 0.0
    for y in np.linspace(0.91, 0.97, 13):
        row = g[int(y * h), int(0.20 * w):int(0.46 * w)]
        row = row - row.mean()
        den = float((row * row).sum()) + 1e-6
        if den / len(row) < 30:
            continue
        best = max(best, max(float((row[:-L] * row[L:]).sum()) / den for L in range(6, 16)))
    return best >= HUD_BAR_MIN


def _steady(mid, before, after, tol=0.05):
    """blades in `mid` that are also found (about the same place) in BOTH neighbours"""
    return [b for b in mid if any(_blade_err(b, o) <= tol for o in before)
            and any(_blade_err(b, o) <= tol for o in after)]


def selftrain(videos=(), every=0.4, conf=0.6, post=print):
    """Label frames automatically with the current BladeNet, keeping only blades it is sure
    of that also stay put in the frames just before and after (a blink-and-gone find is
    usually wrong). They are saved as 'pseudo' labels: used for training at half weight and
    shown as suggestions in the labeller, never mixed up with what you clicked.
    They go to labels_pseudo.json through the label store (akayuki_labels.py), which refuses your
    own frames, other people's videos (ext_*) and anything held out; labels.json isn't written."""
    import akayuki_labels as L
    det = load_detector(require_good=False)
    if det is None:
        post("Train BladeNet first (python tools/akayuki_bladenet.py train).")
        return 0
    try:
        import cv2
    except ImportError:
        post("Self-training on video needs OpenCV:  pip install opencv-python-headless")
        return 0
    # Only AKAYUKI footage: the coach's own session videos are cut to the Roblox window. Other
    # clips you pass must be gameplay only (menus, other games and the desktop get "found"
    # blades too: tested 25/11, 13 of 14 frames from non-game clips were junk).
    videos = [pathlib.Path(v) for v in videos] or sorted(SESSION_VIDEO.glob("*.mp4"))
    not_mine = [v for v in videos if L.footage_refusal(v)]
    if not_mine:
        post(f"  {len(not_mine)} video(s) skipped: not your own recordings ({', '.join(v.name for v in not_mine[:3])}"
             + (" ..." if len(not_mine) > 3 else "") + ")")
    videos = [v for v in videos if not L.footage_refusal(v)]
    labels = L.read_all(LABELS.parent)
    hand = L.read_hand(LABELS.parent)
    held = L._Held()
    made_by = f"{NET_PATH.name}:{_sha1(NET_PATH)[:12]}" if NET_PATH.exists() else None
    new = {}
    added = 0
    import akayuki_vision as V
    reader = V.FrameReader()

    def in_game(im):
        """not a death screen, and the game's own HUD is there (the threat-arrow / name
        reader runs fine on menus, so use the death-button and bottom-bar checks)"""
        a = np.asarray(im)
        r = reader.read(a)
        s = a[::4, ::4].astype(np.int16)
        grey = ((s.max(2) - s.min(2)) <= 12).mean()   # death / impact screens have no colour
        return r["death"] < 0.40 and grey < 0.85 and _hud_bar(a)

    def keep(bl):
        return [b for b in bl if b["conf"] >= conf]

    def seg(b):
        return [round(float(v), 4) for v in (*b["hilt"], *b["tip"])]
    for vp in videos:
        cap = VR.open_video(vp, post)       # stops before a cut-off end (no FFmpeg spam, no garbage frames)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(every * fps))
        win, i, last_saved, n_here, skipped = [], 0, -10 ** 9, 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                im = Image.fromarray(np.ascontiguousarray(f[..., ::-1]))
                if im.width > 960:
                    im = im.resize((960, round(960 * im.height / im.width)), Image.BILINEAR)
                if in_game(im):
                    en, own = predict_all(det.net, to_input(im)[None].to(DEV), det.thr)[0]
                else:
                    en, own = [], None      # menu / death screen / not the game: nothing counts
                    skipped += 1
                win.append((i, im, keep(en), own if own and own["conf"] >= conf else None))
                if len(win) == 3:
                    (_, _, e0, o0), (im_i, im1, e1, o1), (_, _, e2, o2) = win
                    good = _steady(e1, e0, e2)
                    own_ok = o1 if (o1 and o0 and o2 and _blade_err(o1, o0) <= 0.05
                                    and _blade_err(o1, o2) <= 0.05) else None
                    name = f"self_{vp.stem.replace(' ', '_')}_{im_i:06d}.jpg"
                    if (good or own_ok) and im_i - last_saved >= fps and \
                            not L.refusal(name, hand, held):
                        im1.save(FRAMES / name, quality=90)
                        new[name] = {"suggest": [seg(b) for b in good],
                                     "suggest_own": seg(own_ok) if own_ok else None,
                                     "video": vp.stem, "frame": im_i, "t": round(im_i / fps, 2)}
                        last_saved = im_i
                        n_here += 1
                    win.pop(0)
            i += 1
        post(f"  {vp.name}: {n_here} frames with sure, steady blades"
             + (f" ({skipped} looked-at frames weren't gameplay: skipped)" if skipped else ""))
    # single frames the coach collected and you haven't labelled: no neighbours to check
    # against, so only very sure finds count
    for p in sorted(FRAMES.glob("live_*.jpg")):
        lab = labels.get(p.name, {})
        if lab.get("done") or lab.get("source") == "pseudo" or L.refusal(p.name, hand, held):
            continue
        im = Image.open(p).convert("RGB")
        if not in_game(im):
            continue
        en, own = predict_all(det.net, to_input(im)[None].to(DEV), det.thr)[0]
        en = [b for b in en if b["conf"] >= 0.85]
        own = own if own and own["conf"] >= 0.85 else None
        if en or own:
            new[p.name] = {"suggest": [seg(b) for b in en], "suggest_own": seg(own) if own else None}
    added, _ = L.write_pseudo(new, made_by=made_by, post=post, folder=LABELS.parent)
    post(f"Self-training labelled {added} frames (pseudo labels; check any of them in the "
         "labeller to turn them into real ones). Retrain to use them:  python tools/akayuki_bladenet.py train")
    return added


# ------------------------------------------------------------------ motion maps
def _thumb(rgb, w=64):
    import cv2
    h = max(1, round(w * rgb.shape[0] / rgb.shape[1]))
    return cv2.resize(rgb.astype(np.float32).mean(2), (w, h), interpolation=cv2.INTER_AREA)


def _video_sessions():
    """[(video, times, start wall time (s), start perf_counter)] for sessions with footage"""
    import datetime as dt
    out = []
    for v in sorted(SESSION_VIDEO.glob("session_*.mp4")):
        tf = v.with_suffix(".times.npy")
        stamp = v.stem.replace("session_", "")
        npz = P.SESSIONS / f"session_{stamp}.npz"
        if not tf.exists() or not npz.exists():
            continue
        try:
            tick_pc = np.load(npz)["tick_pc"]
            wall0 = dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S").timestamp()
        except Exception:
            continue
        out.append((v, np.load(tf), wall0, float(tick_pc[0])))
    return out


def _frame_wall(name):
    """live_YYYYmmdd_HHMMSS_d.jpg -> wall time (s), or None"""
    import datetime as dt
    try:
        _, day, hms, tenth = pathlib.Path(name).stem.split("_")
        return dt.datetime.strptime(day + hms, "%Y%m%d%H%M%S").timestamp() + int(tenth) / 10
    except Exception:
        return None


def make_motion(post=print, redo=False):
    """Motion maps for collected frames that were saved during a session with footage: find
    the frame in the session video (by picture, near its time) and compare it with the video
    frame before it (the previous reading). New frames get their map while you play."""
    import cv2
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    frames = sorted(p for p in FRAMES.glob("live_*.jpg")
                    if redo or not (MOTION_DIR / (p.stem + ".png")).exists())
    made = 0
    for video, times, wall0, pc0 in _video_sessions():
        span = times[-1] - pc0 + 10
        mine = [(p, _frame_wall(p.name)) for p in frames]
        mine = [(p, w) for p, w in mine if w is not None and -5 <= w - wall0 <= span]
        if not mine:
            continue
        post(f"  {video.name}: {len(mine)} frames to place in the video ...")
        thumbs = []
        cap = VR.open_video(video, post)
        while True:
            ok, f = cap.read()
            if not ok:
                break
            thumbs.append(_thumb(f[..., ::-1]))
        cap.release()
        thumbs = np.stack(thumbs)
        n = min(len(thumbs), len(times))
        targets = {}
        offsets = []
        for p, w in mine:
            with Image.open(p) as im:
                th = _thumb(np.asarray(im.convert("RGB")))
            est = pc0 + (w - wall0)
            idx = np.nonzero(np.abs(times[:n] - est) <= 8.0)[0]
            if len(idx) < 2:
                continue
            err = ((thumbs[idx] - th[None]) ** 2).mean((1, 2))
            k = int(idx[int(err.argmin())])
            targets[p] = (k, float(err.min()), est)
            offsets.append(times[k] - est)
        if not targets:
            continue
        off = float(np.median(offsets))
        # second pass: the clock offset is known now, so only look +-1 s around it
        for p, (k, e, est) in list(targets.items()):
            with Image.open(p) as im:
                th = _thumb(np.asarray(im.convert("RGB")))
            idx = np.nonzero(np.abs(times[:n] - (est + off)) <= 1.0)[0]
            idx = idx[idx >= 1]
            if len(idx) == 0:
                del targets[p]
                continue
            err = ((thumbs[idx] - th[None]) ** 2).mean((1, 2))
            k = int(idx[int(err.argmin())])
            gap = times[k] - times[k - 1]
            if float(err.min()) > 30.0 or not 0 < gap <= 0.25:
                del targets[p]                     # no clear match, or no recent frame before it
                continue
            targets[p] = (k, float(err.min()), est)
        want = {}
        for p, (k, _, _) in targets.items():
            want.setdefault(k - 1, []).append(("before", p))
            want.setdefault(k, []).append(("now", p))
        got = {}
        cap = VR.open_video(video, None)
        i, last = 0, max(want) if want else -1
        while i <= last:
            ok, f = cap.read()
            if not ok:
                break
            for role, p in want.get(i, []):
                got.setdefault(p, {})[role] = np.ascontiguousarray(f[..., ::-1])
            i += 1
        cap.release()
        for p, d in got.items():
            if "now" not in d or "before" not in d:
                continue
            with Image.open(p) as im:
                size = im.size
            a = np.asarray(Image.fromarray(d["now"]).resize(size, Image.BILINEAR))
            b = np.asarray(Image.fromarray(d["before"]).resize(size, Image.BILINEAR))
            save_motion(p.name, motion_np(a, b))
            made += 1
        post(f"    placed {len(targets)} of {len(mine)} (clock offset {off:+.2f} s), saved {made} motion maps so far")
    post(f"Made {made} motion maps in {MOTION_DIR.relative_to(P.ROOT).as_posix()}/.")
    return made


# ------------------------------------------------------------- tracking clip
CLIPS = P.FRAMES / "clips.json"


def make_clip(stamp=None, seconds=10.0, fps=6.0, post=print):
    """Cut a tracking-test clip out of a session video: `fps` frames a second for `seconds`,
    from the stretch with the most enemy blades (and no death screen). The frames go into
    data/blade_frames as clip_<session>_<n>.jpg (with motion maps) for the labeller
    (python tools/akayuki_label.py --clip); once labelled, `trackcheck` scores the tracking."""
    import cv2
    import akayuki_vision as V
    vids = _video_sessions()
    if stamp:
        vids = [v for v in vids if stamp in v[0].name]
    if not vids:
        post("No session with a video yet (the coach saves one while you play).")
        return None
    video, times, _, _ = vids[-1]
    sstamp = video.stem.replace("session_", "")
    d = np.load(P.SESSIONS / f"session_{sstamp}.npz")
    vis = V.upgrade_rows(d["vision"])
    tick_pc = d["tick_pc"]
    act = vis[:, V.VI["en_count"]].astype(np.float64)
    act[vis[:, V.VI["death"]] > 0.5] = -5.0
    n = max(1, int(round(seconds * 4)))
    if len(act) <= n:
        post("That session is too short for a clip.")
        return None
    sums = np.convolve(act, np.ones(n), "valid")
    i0 = int(sums.argmax())
    t0 = float(tick_pc[i0])
    want = []
    for k in range(int(round(seconds * fps))):
        j = int(np.abs(times - (t0 + k / fps)).argmin())
        if j >= 1 and (not want or j > want[-1]):
            want.append(j)
    clip_id = f"clip_{sstamp}_{int(t0 - tick_pc[0]):05d}"
    cap = VR.open_video(video, post)
    prev, i, saved, entries = None, 0, 0, []
    wanted = set(want)
    MOTION_DIR.mkdir(parents=True, exist_ok=True)
    while i <= want[-1]:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            rgb = np.ascontiguousarray(f[..., ::-1])
            name = f"{clip_id}_{len(entries):03d}.jpg"
            Image.fromarray(rgb).save(FRAMES / name, quality=92)
            if prev is not None and 0 < times[i] - times[i - 1] <= 0.25:
                save_motion(name, motion_np(rgb, prev))
            entries.append([name, int(i), float(times[i])])
            saved += 1
        prev = np.ascontiguousarray(f[..., ::-1])
        i += 1
    cap.release()
    clips = json.loads(CLIPS.read_text(encoding="utf-8")) if CLIPS.exists() else {}
    clips[clip_id] = {"video": video.name, "frames": entries, "fps": fps}
    CLIPS.write_text(json.dumps(clips, indent=1), encoding="utf-8")
    post(f"Saved {saved} frames ({seconds:.0f} s of {video.name} from {(t0 - tick_pc[0]) / 60:.1f} min, "
         f"{fps:g}/s) as {clip_id}_*.jpg. Label them in order:  python tools/akayuki_label.py --clip\n"
         f"then score the tracking:  python tools/akayuki_bladenet.py trackcheck")
    return clip_id


def _pairs(preds, labs, tol=0.1):
    """greedy one-to-one matches -> {label index: pred index}"""
    cand = []
    for i, p in enumerate(preds):
        for j, s in enumerate(labs):
            e, _ = _seg_err(p, s)
            if e <= tol:
                cand.append((e, i, j))
    out, ui = {}, set()
    for e, i, j in sorted(cand):
        if i in ui or j in out:
            continue
        ui.add(i)
        out[j] = i
    return out


def trackcheck(post=print, tag_coasts=(0.0, 0.5)):
    """Score the enemy-blade tracking on labelled clips: play the clip's video stretch through
    the vision at its real timing and compare, at every labelled frame, (a) BladeNet alone,
    (b) the tracker, with and without name-tag coasting. Also counts identity switches: the
    same labelled blade in two neighbouring labelled frames held by different track ids."""
    import cv2
    import akayuki_vision as V
    if not CLIPS.exists():
        post("No clips yet:  python tools/akayuki_bladenet.py clip")
        return None
    labels = load_labels()
    clips = json.loads(CLIPS.read_text(encoding="utf-8"))
    results = {}
    for cid, c in clips.items():
        fr = c["frames"]
        lab = {e[1]: labels.get(e[0], {}) for e in fr}
        n_done = sum(1 for v in lab.values() if v.get("done"))
        if n_done < len(fr):
            post(f"{cid}: {n_done}/{len(fr)} frames labelled; label the rest with  python tools/akayuki_label.py --clip")
            continue
        video = SESSION_VIDEO / c["video"]
        times = np.load(video.with_suffix(".times.npy"))
        reader = V.FrameReader()
        variants = {"BladeNet alone": None}
        for tc in tag_coasts:
            tr = V.Tracker()
            tr.blades.tag_coast = tc
            variants["tracker" + (f" + tag coast {tc:g}s" if tc else "")] = tr
        seen = {k: {} for k in variants}
        first, last = max(0, fr[0][1] - 48), fr[-1][1]
        cap = VR.open_video(video, post)
        for _ in range(first):              # seeking in mp4v can land on the wrong frame: skip
            cap.grab()
        i = first
        while i <= last:
            ok, f = cap.read()
            if not ok:
                break
            t = float(times[i])
            r = reader.read(np.ascontiguousarray(f[..., ::-1]), t=t)
            for k, tr in variants.items():
                if tr is not None:
                    tr.feed(t, r)
            if i in lab:
                for k, tr in variants.items():
                    if tr is None:
                        seen[k][i] = [dict(hilt=e["hilt"], tip=e["tip"], id=None) for e in r["enemies"]]
                    else:
                        seen[k][i] = [dict(hilt=e["hilt"], tip=e["tip"], id=e.get("id"))
                                      for e in tr.current().get("enemies", [])]
            i += 1
        cap.release()
        post(f"{cid}: {len(fr)} labelled frames, {sum(len(v.get('blades', [])) for v in lab.values())} enemy blades")
        idx = [e[1] for e in fr]
        for k in variants:
            tp = n_pred = n_lab = 0
            links = switches = 0
            prev_match = None
            for a, vi in enumerate(idx):
                labs = lab[vi].get("blades", [])
                preds = seen[k].get(vi, [])
                m = _pairs(preds, labs)
                tp += len(m)
                n_pred += len(preds)
                n_lab += len(labs)
                if prev_match is not None and k != "BladeNet alone":
                    plabs, pm, ppreds = prev_match
                    for j, s in enumerate(labs):          # same blade in the previous labelled frame?
                        best = min(range(len(plabs)), key=lambda q: _seg_err({"hilt": s[:2], "tip": s[2:]}, plabs[q])[0],
                                   default=None)
                        if best is None or _seg_err({"hilt": s[:2], "tip": s[2:]}, plabs[best])[0] > 0.08:
                            continue
                        if j in m and best in pm:
                            links += 1
                            switches += preds[m[j]]["id"] != ppreds[pm[best]]["id"]
                prev_match = (labs, m, preds)
            prec = tp / n_pred if n_pred else 0.0
            rec = tp / n_lab if n_lab else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            extra = f", same id kept {links - switches}/{links}" if links else ""
            post(f"  {k:28s} found {rec * 100:3.0f}%  real {prec * 100:3.0f}%  F1 {f1:.2f}{extra}")
            results.setdefault(k, []).append((f1, links, switches))
    return results


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description="AKAYUKI BladeNet: trained enemy-blade finder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--no-pseudo", action="store_true", help="ignore self-training labels")
    t.add_argument("--hue", type=float, default=None, metavar="P",
                   help="recolour this share of training frames (blade skins); with P > 0 the model is "
                        "saved as blade_net_hue.pt unless --out says otherwise")
    t.add_argument("--out", default=None, help="save the model here instead of models/blade_net.pt")
    ck = sub.add_parser("check")
    ck.add_argument("--net", default=None, help="another model file to check (e.g. models/blade_net_hue.pt)")
    s = sub.add_parser("show")
    s.add_argument("frame")
    st = sub.add_parser("selftrain", help="pseudo-label frames from session videos / clips")
    st.add_argument("--video", nargs="*", default=[], help="clips (default: data/video/*.mp4)")
    st.add_argument("--every", type=float, default=0.4, help="seconds between looked-at frames")
    t.add_argument("--size", default=f"{TRAIN_SIZE[0]}x{TRAIN_SIZE[1]}",
                   help="network input WxH, multiples of 16 (default %(default)s; old models 384x208)")
    t.add_argument("--motion", action="store_true", help="add the motion channel (RGB + motion)")
    t.add_argument("--compile", default=None, metavar="MODE",
                   help=f"torch.compile mode for training: off, default, max-autotune-no-cudagraphs "
                        f"(default: TRAIN_COMPILE = {TRAIN_COMPILE!r})")
    mo = sub.add_parser("motion", help="motion maps for collected frames, from the session videos")
    mo.add_argument("--redo", action="store_true", help="also frames that already have one")
    cl = sub.add_parser("clip", help="cut a tracking-test clip from a session video for labelling")
    cl.add_argument("--session", help="session time stamp (default: the latest with a video)")
    cl.add_argument("--seconds", type=float, default=10.0)
    cl.add_argument("--fps", type=float, default=6.0)
    sub.add_parser("trackcheck", help="score the tracking on labelled clips")
    a = ap.parse_args()
    if a.cmd == "train":
        w, h = (int(v) for v in a.size.lower().split("x"))
        out = a.out or (NET_PATH.with_name("blade_net_hue.pt") if a.hue else None)
        train(a.epochs, use_pseudo=not a.no_pseudo, size=(w, h), motion=a.motion or TRAIN_MOTION,
              compile_mode=a.compile, hue=a.hue, path=out)
    elif a.cmd == "motion":
        make_motion(redo=a.redo)
    elif a.cmd == "clip":
        make_clip(a.session, a.seconds, a.fps)
    elif a.cmd == "trackcheck":
        trackcheck()
    elif a.cmd == "selftrain":
        selftrain(a.video, a.every)
    elif a.cmd == "check":
        if a.net:
            det = BladeDetector(a.net) if pathlib.Path(a.net).exists() else None
        else:
            det = load_detector(require_good=False)
        items = dataset()
        if det is None or not items:
            print("Need blade_net.pt and labelled frames.")
            return
        print(det.info)
        print("The coach uses it for enemy blades: "
              + ("yes" if det.usable else f"no (held-out F1 below {MIN_F1:.2f})")
              + ";  for your blade: " + ("yes" if det.own_usable else f"no (below {MIN_OWN * 100:.0f}%)"))
        val, _ = split(items)
        for name, its in (("held-out frames (honest)", val), ("all labelled frames (optimistic)", items)):
            m = evaluate(det.net, its, thr=det.thr)
            print(f"{name}: found {m['recall'] * 100:.0f}% of enemy blades, {m['precision'] * 100:.0f}% "
                  f"of finds real, hilt/tip right {m['orient'] * 100:.0f}%, your blade {m['own'] * 100:.0f}%")
    else:
        det = load_detector(require_good=False)
        if det is None:
            print("No blade_net.pt yet: label frames, then  python tools/akayuki_bladenet.py train")
            return
        im = Image.open(a.frame).convert("RGB")
        x = to_input(im)[None].to(DEV)
        blades, own = predict_all(det.net, x, det.thr)[0]
        d = ImageDraw.Draw(im)
        W, H = im.size
        for b, col in [(b, (255, 0, 255)) for b in blades] + ([(own, (54, 226, 122))] if own else []):
            d.line([b["hilt"][0] * W, b["hilt"][1] * H, b["tip"][0] * W, b["tip"][1] * H], fill=col, width=4)
            d.ellipse([b["tip"][0] * W - 6, b["tip"][1] * H - 6, b["tip"][0] * W + 6, b["tip"][1] * H + 6], outline=(255, 255, 0), width=3)
        out = P.debug_file("bladenet_check.png")
        im.save(out)
        print(f"{len(blades)} enemy blade(s) (magenta), your blade {'found' if own else 'not found'} "
              f"(green); saved {out}")


if __name__ == "__main__":
    main()
