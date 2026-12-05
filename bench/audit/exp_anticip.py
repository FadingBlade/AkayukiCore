"""Audit experiment: what helps the anticipation net, on synthetic sessions (Prompt 6 code).

Needs the Prompt 6 code (tools/akayuki_anticip*.py, akayuki_labeller.py): pass the folder that has it
(a checkout of the Prompt 6 branch) with --p6. Same synthetic generator, labeller and training loop
for every row; only one thing changes per row:
  base       30 readings/s, steady crops (the generator's crops follow the opponent exactly)
  jumpy      30/s, crops jump like recorder v2's old "main" crop did: on 14% of steps the window
             moves by half its side or more for 1-5 readings (another person / the tag), aux unchanged
  fps60      60 readings/s (clip frames at the capture rate instead of the vision rate)
  motion     30/s, the encoder also sees the change from the previous crop (6 input channels)
Scratch encoder, 64 px crops (CPU budget). Prints zone accuracy, TTI median error, miss recall /
false rate per row and seed. Numbers are synthetic: they rank the ideas, they don't predict the game.
    python bench/audit/exp_anticip.py --p6 <folder> [--steps 800] [--seeds 0,1]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np


def jumpy(clips, rng, p=0.14):
    """crops jump for 1-5 readings on a share p of steps (the old recorder crop on the bench run)"""
    for c in clips:
        x = c["crops"]
        S = x.shape[-1]
        i = 0
        while i < len(x):
            if rng.random() < p:
                k = int(rng.integers(1, 6))
                dy, dx = (int(v) for v in rng.integers(S // 2, S, 2) * rng.choice([-1, 1], 2))
                x[i:i + k] = np.roll(x[i:i + k], (dy, dx), axis=(-2, -1))
                i += k
            i += 1
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--train", type=int, default=6)
    ap.add_argument("--rows", default="base,jumpy,fps60,motion")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(a.p6) / "tools"))
    import torch
    import torch.nn as nn
    import akayuki_anticip as A
    import akayuki_anticip_train as TR
    torch.set_num_threads(4)

    class MotionCNN(A.ScratchCNN):
        def __init__(self):
            super().__init__()
            self.net[0] = A.cbs(6, 24, 5, 2)

    def motion_encode(self, x):
        B, T = x.shape[:2]
        f = x.float().div(255)
        d = f - torch.cat([f[:, :1], f[:, :-1]], 1)          # change since the previous crop
        im = torch.cat([f, d], 2).flatten(0, 1).contiguous(memory_format=torch.channels_last)
        return self.enc(im).float().view(B, T, -1)

    rows = a.rows.split(",")
    res = []
    for seed in (int(s) for s in a.seeds.split(",")):
        cache = {}
        for row in rows:
            fps = 60.0 if row == "fps60" else 30.0
            if fps not in cache:
                t0 = time.perf_counter()
                tr_c, _ = TR.synthetic_clips(range(100 * seed, 100 * seed + a.train), minutes=2.0, crop=64, fps=fps)
                va_c, _ = TR.synthetic_clips(range(100 * seed + 50, 100 * seed + 52), minutes=2.0, crop=64, fps=fps)
                cache[fps] = (tr_c, va_c)
                print(f"[seed {seed}] {fps:.0f}/s data: {len(tr_c)} train clips, {len(va_c)} held-out ({time.perf_counter() - t0:.0f} s)", flush=True)
            tr_c, va_c = cache[fps]
            if row == "jumpy":
                import copy
                rng = np.random.default_rng(seed)
                tr_c = jumpy([dict(c, crops=c["crops"].copy()) for c in tr_c], rng)
                va_c = jumpy([dict(c, crops=c["crops"].copy()) for c in va_c], rng)
            T = 48 if fps == 60 else 24                     # the same 0.8 s of time per window
            orig_scratch, orig_encode = A.ScratchCNN, A.Anticipator.encode
            if row == "motion":
                A.ScratchCNN = MotionCNN
                A.Anticipator.encode = motion_encode
            try:
                t0 = time.perf_counter()
                _, m = TR.train_one(tr_c, va_c, "scratch", steps=a.steps, B=16, T=T, lr=1e-3, wd=0.01,
                                    device="cpu", seed=seed, pretrained=False, post=lambda *_: None)
            finally:
                A.ScratchCNN, A.Anticipator.encode = orig_scratch, orig_encode
            r = dict(row=row, seed=seed, zone_acc=m.get("zone_acc"), tti_median_ms=m.get("tti_median_ms"),
                     miss_recall=m.get("miss_recall"), miss_false_rate=m.get("miss_false_rate"),
                     train_s=round(time.perf_counter() - t0))
            res.append(r)
            print(json.dumps(r), flush=True)
    print("\nrow     zone acc  TTI med ms  miss rec  miss false   (mean over seeds)")
    for row in rows:
        rr = [r for r in res if r["row"] == row]
        f = lambda k: np.mean([r[k] for r in rr if r[k] is not None]) if any(r[k] is not None for r in rr) else float("nan")
        print(f"{row:7s} {f('zone_acc'):8.3f}  {f('tti_median_ms'):10.1f}  {f('miss_recall'):8.3f}  {f('miss_false_rate'):10.3f}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
