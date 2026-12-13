#!/usr/bin/env python3
"""
AKAYUKI RangeNet - how near each enemy sword is (0 = far .. 1 = near), live and cheap.

BladeNet finds swords on a flat picture; it can't tell a near sword from a far one (their
screen length depends mostly on the angle). A general depth network can (Depth Anything V2
Small agreed with near / mid / far judged by eye 80% of the time) but costs ~63 ms a frame.
So it TEACHES this small network instead: for every sword BladeNet finds in the saved frames,
the depth model says how near it is, and RangeNet learns to say the same from a small
close-up of the sword and its position on screen. Live it costs well under a millisecond
for the 0-4 swords of a frame, on the GPU or a laptop CPU. Kept apart from BladeNet so
learning distance can't make sword finding worse (it did when it was a 7th BladeNet output).

    python tools/akayuki_range.py data     depth teacher on every saved frame -> data/range/samples.json
    python tools/akayuki_range.py train    -> models/range_net.pt (held-out frames checked)
    python tools/akayuki_range.py check    held-out agreement with the depth teacher (and your N/M/F)

The depth helper (akayuki_depthhelp.py) adds frames from confusing live moments to the data.
"""
import argparse
import json
import math
import os
import pathlib
import random
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:                                  # the coach still runs without it
    torch = None

NET_PATH = P.RANGE_NET
DATA = P.RANGE_DATA
SAMPLES = DATA / "samples.json"
EXTRA = DATA / "helper"                  # frames + depth from the live helper's confusing moments
CROP = 0.22                              # close-up: this share of the frame width, around the sword
SIZE = 64                                # ... shrunk to SIZE x SIZE
N_GEO = 8                                # hilt x/y, tip x/y, length, sin, cos of 2*angle, middle y
MIN_CONF = 0.3                           # BladeNet finds used as samples (any spot teaches distance)


def geo(seg):
    hx, hy, tx, ty = seg[:4]
    a = math.atan2(ty - hy, tx - hx)
    return [hx, hy, tx, ty, math.hypot(tx - hx, ty - hy) * 4, math.sin(2 * a), math.cos(2 * a), (hy + ty) / 2]


def crop_box(seg, aspect):
    """square-on-screen close-up around the sword's middle -> (x0, y0, x1, y1) fractions"""
    mx, my = (seg[0] + seg[2]) / 2, (seg[1] + seg[3]) / 2
    cw, ch = CROP, min(1.0, CROP * aspect)
    x0 = min(max(mx - cw / 2, 0.0), 1.0 - cw)
    y0 = min(max(my - ch / 2, 0.0), 1.0 - ch)
    return x0, y0, x0 + cw, y0 + ch


if torch is not None:
    class RangeNet(nn.Module):
        """close-up [3, 64, 64] + sword geometry [8] -> nearness logit"""

        def __init__(self):
            super().__init__()

            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                     nn.MaxPool2d(2))
            self.conv = nn.Sequential(blk(3, 16), blk(16, 32), blk(32, 64), blk(64, 96))   # 64 -> 4
            self.head = nn.Sequential(nn.Linear(96 + N_GEO, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                      nn.Linear(64, 1))

        def forward(self, img, g):
            f = self.conv(img).mean((2, 3))
            return self.head(torch.cat([f, g], 1))[:, 0]


def crops_np(rgb, segs):
    """uint8 RGB frame [h, w, 3] + swords -> float32 [n, 3, SIZE, SIZE] (0..1)"""
    import cv2
    H, W = rgb.shape[:2]
    out = np.zeros((len(segs), 3, SIZE, SIZE), np.float32)
    for k, s in enumerate(segs):
        x0, y0, x1, y1 = crop_box(s, W / H)
        c = rgb[int(y0 * H):max(int(y0 * H) + 2, int(y1 * H)), int(x0 * W):max(int(x0 * W) + 2, int(x1 * W))]
        out[k] = cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
    return out


# --------------------------------------------------------------------------- data
def build_data(post=print):
    """For every saved frame: the swords (your labels, else BladeNet's sure finds) and how near
    the depth teacher says each one is. -> data/range/samples.json"""
    import cv2
    import akayuki_bladenet as B
    import akayuki_depth as D
    if D.load_model() is None:
        return 0
    det = B.load_detector(require_good=False)
    labels = B.load_labels()
    frames = sorted(P.FRAMES.glob("*.jpg"))
    old = json.loads(SAMPLES.read_text(encoding="utf-8")) if SAMPLES.exists() else {}
    out = {}
    post(f"RangeNet data: {len(frames)} saved frames ...")
    for k, p in enumerate(frames):
        lab = labels.get(p.name, {})
        if lab.get("done") and lab.get("source") != "auto":
            segs, src = [[float(v) for v in s[:4]] for s in lab.get("blades", [])], "label"
        else:
            if det is None:
                continue
            im = B.Image.open(p).convert("RGB")
            x = B.to_input(im, B.load_motion(p.name))[None].to(B.DEV)
            en, _ = B.predict_all(det.net, x, det.thr)[0]
            segs = [[round(float(v), 4) for v in (*b["hilt"], *b["tip"])] for b in en if b["conf"] >= MIN_CONF]
            src = "bladenet"
        if not segs:
            continue
        prev = old.get(p.name)
        if prev and prev["segs"] == segs:
            out[p.name] = prev
            continue
        d = D.depth_map(cv2.imread(str(p)))
        rng = D.depth_range(d)
        out[p.name] = {"segs": segs, "near": [round(D.nearness(d, s, rng), 4) for s in segs], "src": src}
        if (k + 1) % 100 == 0:
            post(f"  {k + 1}/{len(frames)}")
    DATA.mkdir(parents=True, exist_ok=True)
    _write_atomic(SAMPLES, json.dumps(out))     # a kill mid-write (always-on preemption) can't truncate it
    n = sum(len(v["segs"]) for v in out.values())
    post(f"Saved {n} swords in {len(out)} frames ({sum(len(v['segs']) for v in out.values() if v['src'] == 'label')} "
         f"from your labels) to {SAMPLES.relative_to(P.ROOT).as_posix()}")
    return n


VIDEO_DIR = DATA / "video"
VIDEO_SAMPLES = DATA / "video_samples.json"


def build_video_data(every=1.0, post=print):
    """More RangeNet data from the session videos: one frame every `every` seconds, BladeNet's
    finds in it and the depth teacher's nearness for each. -> data/range/video/"""
    import cv2
    import akayuki_bladenet as B
    import akayuki_depth as D
    if D.load_model() is None:
        return 0
    det = B.load_detector(require_good=False)
    if det is None:
        return 0
    old = json.loads(VIDEO_SAMPLES.read_text(encoding="utf-8")) if VIDEO_SAMPLES.exists() else {}
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for video, times, wall0, pc0 in B._video_sessions():
        stamp = video.stem.replace("session_", "")
        if any(k.startswith(stamp) for k in old):
            continue                                  # this session's frames are done
        post(f"  {video.name}: one frame every {every:g} s ...")
        cap = cv2.VideoCapture(str(video))
        nxt, i = float(times[0]), 0
        while True:
            ok, f = cap.read()
            if not ok or i >= len(times):
                break
            t = float(times[i])
            i += 1
            if t < nxt:
                continue
            nxt = t + every
            rgb = np.ascontiguousarray(f[..., ::-1])
            x = B.to_input(B.Image.fromarray(rgb))[None].to(B.DEV)
            en, _ = B.predict_all(det.net, x, det.thr)[0]
            segs = [[round(float(v), 4) for v in (*b["hilt"], *b["tip"])] for b in en]
            if not segs:
                continue
            d = D.depth_map(f)
            name = f"{stamp}_{i:06d}.jpg"
            cv2.imwrite(str(VIDEO_DIR / name), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rng = D.depth_range(d)
            old[name] = {"segs": segs, "near": [round(D.nearness(d, s, rng), 4) for s in segs],
                         "wall": wall0 + (t - pc0)}
            n_new += len(segs)
        cap.release()
    _write_atomic(VIDEO_SAMPLES, json.dumps(old))     # a kill mid-write (always-on preemption) can't truncate it
    post(f"Video data: {sum(len(v['segs']) for v in old.values())} swords in {len(old)} frames ({n_new} new).")
    return n_new


def _all_samples():
    """[(image path, seg, nearness, frame name)] from the saved frames, the session videos
    (names "video/...") and the live helper ("helper/...")"""
    S = json.loads(SAMPLES.read_text(encoding="utf-8")) if SAMPLES.exists() else {}
    out = [(P.FRAMES / n, s, v, n) for n, e in S.items() for s, v in zip(e["segs"], e["near"])]
    VS = json.loads(VIDEO_SAMPLES.read_text(encoding="utf-8")) if VIDEO_SAMPLES.exists() else {}
    out += [(VIDEO_DIR / n, s, v, "video/" + n) for n, e in VS.items() for s, v in zip(e["segs"], e["near"])]
    if EXTRA.exists():
        for j in sorted(EXTRA.glob("*.json")):
            try:
                e = json.loads(j.read_text(encoding="utf-8"))
            except Exception:
                continue
            img = j.with_suffix(".jpg")
            if img.exists():
                out += [(img, s, v, "helper/" + j.stem) for s, v in zip(e["segs"], e["near"])]
    return out


def _write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _split(samples):
    """held-out = swords in BladeNet's held-out frames (same frames, so nothing leaks)"""
    import akayuki_bladenet as B
    if B.SPLIT_MODE == "frozen":                   # the frozen held-out list (akayuki_heldout.py)
        return _split_frozen(samples)
    val_names = {p.name for p, *_ in B.split(B.dataset())[0]}
    val = [s for s in samples if s[3] in val_names]
    # video frames from within 3 s of a held-out frame would be near copies of it: left out
    val_walls = [w for w in (B._frame_wall(n) for n in val_names) if w is not None]
    VS = json.loads(VIDEO_SAMPLES.read_text(encoding="utf-8")) if VIDEO_SAMPLES.exists() else {}

    def helper_wall(name):
        """helper/YYYYmmdd_HHMMSS_seq (the depth helper's saved frames) -> wall time (s), or None"""
        import datetime as dt
        try:
            day, hms = name[7:].split("_")[:2]
            return dt.datetime.strptime(day + hms, "%Y%m%d%H%M%S").timestamp()
        except ValueError:
            return None

    def too_close(name):
        if name.startswith("video/"):
            w = VS.get(name[6:], {}).get("wall")
        elif name.startswith("helper/"):      # live helper frames too (audit 11 Dec, T-M2: 126 of 1142 were near)
            w = helper_wall(name)
        else:
            return False
        return w is not None and any(abs(w - v) < 3.0 for v in val_walls)
    tr = [s for s in samples if s[3] not in val_names and not too_close(s[3])]
    return tr, val


def _split_frozen(samples):
    """_split for SPLIT_MODE "frozen": held-out = swords in the frozen frames; training = swords in
    training-side frames (akayuki_heldout.side) that aren't near copies of a held-out frame, plus
    video frames not within 3 s of one (as above). Helper samples (no frame name) train."""
    import akayuki_heldout as H
    F = H.Frozen()
    VS = json.loads(VIDEO_SAMPLES.read_text(encoding="utf-8")) if VIDEO_SAMPLES.exists() else {}
    val, tr = [], []
    for s in samples:
        name = s[3]
        if name.startswith("video/"):
            w = VS.get(name[6:], {}).get("wall")
            w = None if w is None else H.from_local_epoch(w)
            in_heldout = w is not None and any(win and win[0] - 1 <= w <= win[1] + 1
                                               for win in F.windows.values())
            if not in_heldout and (w is None or not any(abs(w - v) < H.NEAR_S for v in F.walls)):
                tr.append(s)
        elif name.startswith("helper/"):
            tr.append(s)
        elif F.side(name) == "heldout":
            val.append(s)
        elif F.train_ok(name):
            tr.append(s)
    return tr, val


def calibration_split(tr, block=6, every=6):
    """-> (calibration, rest) of training swords: all swords of a frame stay together; whole runs of
    `block` neighbouring frames, 1 run in `every`, by frame name (BladeNet's old split rule)"""
    names = sorted({s[3] for s in tr})
    cal_names = {n for k, n in enumerate(names) if (k // block) % every == every // 2}
    return [s for s in tr if s[3] in cal_names], [s for s in tr if s[3] not in cal_names]


# --------------------------------------------------------------------------- train
def _batch(samples, cache, augment):
    import cv2
    imgs, geos, ys = [], [], []
    for path, seg, v, _ in samples:
        rgb = cache.get(path)
        if rgb is None:
            rgb = cache[path] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        s = list(seg)
        if augment:
            j = 0.01
            s = [c + random.uniform(-j, j) for c in s]
        im = crops_np(rgb, [s])[0]
        g = geo(s)
        if augment:
            if random.random() < 0.5:                   # mirror: left / right doesn't change distance
                im = im[:, :, ::-1].copy()
                g = geo([1 - s[0], s[1], 1 - s[2], s[3]])
            im = np.clip(im * random.uniform(0.7, 1.3) + random.uniform(-0.08, 0.08), 0, 1)
        imgs.append(im)
        geos.append(g)
        ys.append(v)
    return (torch.from_numpy(np.stack(imgs)), torch.tensor(geos, dtype=torch.float32),
            torch.tensor(ys, dtype=torch.float32))


def evaluate(net, val, cache, dev, preds=False):
    """held-out scores; preds=True: also "preds", the nearness given to each sword (in val order)"""
    import akayuki_depth as D
    net.eval()
    pr = []
    with torch.no_grad():
        for k in range(0, len(val), 128):
            im, g, _ = _batch(val[k:k + 128], cache, False)
            pr += torch.sigmoid(net(im.to(dev), g.to(dev))).cpu().tolist()
    y = np.array([s[2] for s in val])
    pr = np.array(pr)
    ra, rb = np.argsort(np.argsort(pr)), np.argsort(np.argsort(y))
    out = {"rank_corr": float(np.corrcoef(ra, rb)[0, 1]) if len(y) > 2 else 0.0,
           "mae": float(np.abs(pr - y).mean()) if len(y) else 0.0,
           "same_class": float(np.mean([D.near_class(a) == D.near_class(b) for a, b in zip(pr, y)])) if len(y) else 0.0,
           "n": len(y)}
    if preds:
        out["preds"] = pr.tolist()
    return out


CALIB = False    # frozen mode: True = pick the best epoch on a calibration slice; False = keep the last epoch.
# Measured 12 Dec (cloud CPU, 2 seeds, scored on the 68 swords of the old model's own held-out frames,
# which neither model trained on): last epoch rank corr 0.785 / 0.794, calibration slice 0.753 / 0.761.


def train(epochs=60, post=print, path=None, eval_every=5, log=None, seed=0, calib=None):
    """eval_every: epochs between held-out checks (the best check is the one saved); log: a list
    that gets one dict per epoch (seconds, held-out scores) for tools/akayuki_epochs.py.
    seed: random seed (the promotion rule trains two). BladeNet SPLIT_MODE "frozen": the best epoch is
    chosen on a calibration slice of the training swords (left out of training), never on the frozen
    held-out swords (design 4.1)."""
    path = P.save_path(pathlib.Path(path) if path else NET_PATH)   # a shipped model pack stays as shipped
    samples = _all_samples()
    if len(samples) < 200:
        post(f"Only {len(samples)} swords with a depth teacher value: run  python tools/akayuki_range.py data")
        return None
    random.seed(seed)
    torch.manual_seed(seed)
    tr, val = _split(samples)
    import akayuki_bladenet as B
    check, where = val, "in BladeNet's held-out frames"
    last_epoch = False
    if B.SPLIT_MODE == "frozen":
        if CALIB if calib is None else calib:
            check, tr = calibration_split(tr)
            where = f"of the training side for calibration ({len(val)} frozen held-out swords untouched)"
        else:      # no epoch picking at all: the last epoch is kept; held-out scores are only reported
            last_epoch, where = True, "frozen held-out swords (reported only; the last epoch is kept)"
    dev = P.torch_device()
    net = RangeNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = math.ceil(len(tr) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
    cache = {}
    post(f"Training RangeNet on {len(tr)} swords, checking on {len(check)} {where}, seed {seed}, on {dev}")
    best, best_state, last = -9.0, None, None
    for ep in range(epochs):
        t_ep = time.perf_counter()
        net.train()
        random.shuffle(tr)
        for k in range(0, len(tr), 64):
            im, g, y = _batch(tr[k:k + 64], cache, True)
            loss = F.binary_cross_entropy_with_logits(net(im.to(dev), g.to(dev)), y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        t_train = time.perf_counter() - t_ep
        m = None
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            m = evaluate(net, check, cache, dev)
            post(f"  epoch {ep + 1}/{epochs}  held-out: rank corr {m['rank_corr']:+.2f}, mean |diff| {m['mae']:.3f}, "
                 f"same near/mid/far {m['same_class'] * 100:.0f}%")
            if last_epoch or (m["rank_corr"] > best and ep + 1 >= epochs // 3):
                best = m["rank_corr"]
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                last = m
        if log is not None:
            log.append({"epoch": ep + 1, "seconds": t_train,
                        "score": None if m is None else m["rank_corr"],
                        "mae": None if m is None else m["mae"]})
    P.save_model({"state": best_state, "held_out": last, "n_train": len(tr), "crop": CROP, "size": SIZE,
                  "seed": seed, "n_cal": len(check) if check is not val else 0}, path)
    post(f"Saved {path.name}: held-out rank corr {last['rank_corr']:+.2f}, same near/mid/far "
         f"{last['same_class'] * 100:.0f}% (vs the depth teacher, {last['n']} swords).")
    return last


# --------------------------------------------------------------------------- live
class RangeEstimator:
    """What the vision uses: nearness of each found enemy sword from the working image."""

    def __init__(self, device=None):
        ck = torch.load(NET_PATH, map_location="cpu", weights_only=False)
        self.net = RangeNet()
        self.net.load_state_dict(ck["state"])
        self.dev = device or P.torch_device()
        self.net.to(self.dev).eval()
        self.held_out = ck.get("held_out") or {}

    @torch.no_grad()
    def predict(self, small_rgb, segs):
        """small_rgb: uint8 [h, w, 3] (the vision's working image); segs [[hx,hy,tx,ty]] -> [nearness]"""
        if not segs:
            return []
        im = torch.from_numpy(crops_np(small_rgb, segs)).to(self.dev)
        g = torch.tensor([geo(s) for s in segs], dtype=torch.float32, device=self.dev)
        return torch.sigmoid(self.net(im, g)).float().cpu().tolist()


def load():
    if torch is None or not NET_PATH.exists():
        return None
    try:
        return RangeEstimator()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="RangeNet: how near each enemy sword is")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=60)
    sub.add_parser("check")
    a = ap.parse_args()
    if a.cmd == "data":
        build_data()
        build_video_data()
    elif a.cmd == "train":
        train(a.epochs)
    else:
        est = load()
        if est is None:
            print("No range_net.pt yet:  python tools/akayuki_range.py data, then train")
            return
        tr, val = _split(_all_samples())
        m = evaluate(est.net, val, {}, est.dev)
        print(f"held-out ({m['n']} swords): rank corr {m['rank_corr']:+.2f}, mean |diff| {m['mae']:.3f}, "
              f"same near/mid/far as the depth teacher {m['same_class'] * 100:.0f}%")


if __name__ == "__main__":
    main()
