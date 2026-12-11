#!/usr/bin/env python3
"""Train the anticipation net (design 5.3, 14.5, Prompt 6 task 6b) and score it against 5.5. For .venv-lab.

    # pipeline proof on synthetic sessions (makes, labels and trains on debug/anticip_synth/):
    python -m anticip.train --synth --compare --out models/anticip_v0_synth

    # real run, once Prompts 3c and 4 have written pose.npz + hud.npz and the labeller has run:
    python -m anticip.train --compare --out models/anticip_v1
      (train: every recorder-v2 session in data/sessions; held-out: data/heldout/<v2 session>)

Training: 5.3. AdamW (lr 3e-4, weight decay 0.01, try 0.05 with --wd), linear warm-up over the first 5% of
steps, cosine decay to 1% of the peak; bfloat16 autocast; channels_last CNNs; crops stay uint8 on the GPU.
Windows are cut short: each one ends at a random frame (60% of them inside a swing, before its contact) and
is 4..T frames long, so the GRU learns to answer from partial swings. 5% of frames are dropped at random.
Image augmentation: brightness / colour jitter, shift +-8 px, scale +-10%, no flips. Split by session.
--compare: the one-off encoder comparison (cnn, resnet18, mobilenet, dinov2 with cached frozen embeddings).
--compile: torch.compile through tools/akayuki_compile.py (off by default; see bench/compile.json).
--cond: tell the net your style and the opponent's sword (anticip/blades.py) so it keeps one "reading" per
sword instead of averaging them. Off by default (= the old model). 15% of windows train with both set to
"unknown" (--cond-drop) so it still works before the opponent's sword is known. --balance-blades samples
clips evenly across opponent swords. metrics.json splits the held-out scores by sword either way.
--device cpu: runs without CUDA (slow; only for small synthetic proofs in the cloud).
"""
import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from anticip import dataset as D  # noqa: E402
from anticip import labeller as L  # noqa: E402
from anticip.blades import BLADES, COND_DIM, NB  # noqa: E402
from anticip.common import AUX_DIM, CACHE, HELDOUT, MODELS, SESSIONS, SYNTH_DIR, ZONES  # noqa: E402
from anticip.model import DINO_DIM, ENCODERS, Anticipator, dino_embed, unknown_cond  # noqa: E402

CRITERIA = {"zone_acc": (">=", 0.90), "tti_median_err_ms": ("<=", 40.0), "miss_recall": (">=", 0.60),
            "false_miss_rate": ("<=", 0.10)}


# ----------------------------------------------------------------------------- data
def find_sessions(synth, synth_dir=SYNTH_DIR):
    if synth:
        root = pathlib.Path(synth_dir)
        train = sorted(p for p in root.glob("synth_*") if (p / "states.npz").exists())
        held = [root / "heldout_synth"]
    else:
        train = sorted(p.parent for p in SESSIONS.glob("*/states.npz"))
        held = sorted(p.parent for p in HELDOUT.glob("*/states.npz"))
    return train, held


def load(sessions, post):
    parts = []
    for s in sessions:
        if not (s / "labels.npz").exists():
            post(f"  labelling {s.name}")
            L.label_folder(s)
        parts.append(D.build_session(s, post=post))
    d = D.concat(parts)
    d["ranges"] = D.clip_ranges(d)
    return d


def dino_cache(d, pretrained, post, device="cuda"):
    key = hashlib.sha1(json.dumps([d["session"], len(d["clip"]), bool(pretrained)]).encode()).hexdigest()[:12]
    p = CACHE / f"dinov2_{key}.npy"
    if p.exists():
        return np.load(p), True
    t = time.perf_counter()
    e = dino_embed(d["frames"], pretrained=pretrained, device=device, post=post)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, e)
    post(f"  DINOv2 embeddings for {len(e)} frames: {time.perf_counter() - t:.1f} s (cached -> {p.name})")
    return e, False


class GPUData:
    """everything on the GPU (14.5): crops uint8 or embeddings, aux, targets"""

    def __init__(self, d, dev, emb=None):
        self.n = len(d["clip"])
        self.x = torch.from_numpy(emb).to(dev) if emb is not None else \
            torch.from_numpy(np.asarray(d["frames"])).to(dev).permute(0, 3, 1, 2).contiguous()
        self.emb = emb is not None
        t = lambda a, dt: torch.from_numpy(np.asarray(a)).to(dev, dt)
        self.aux = t(d["aux"], torch.float32)
        self.zone = t(d["zone"], torch.long)
        self.tti = t(np.nan_to_num(d["tti"], nan=-1), torch.float32)
        self.attack = t(d["attack"], torch.bool)
        self.miss = t(d["miss"], torch.float32)
        self.swmask = t(d["swing"] & d["mask"], torch.bool)
        path = np.asarray(d["path"])
        self.path_ok = t(np.isfinite(path).all(1), torch.bool)
        self.path = t(np.nan_to_num(path), torch.float32)
        self.cond = t(d["cond"], torch.float32)
        self.ranges = d["ranges"]
        self.clip_of = np.asarray(d["clip"])
        self.swing_frames = np.asarray(d["swing"] & d["mask"])
        # opponent sword per clip (most likely at its first frame), for --balance-blades and the per-sword scores
        opp = np.asarray(d["cond"])[:, NB:].argmax(1)
        self.clip_blade = np.array([opp[a] for a, _ in self.ranges], np.int64)
        self.range_p = None

    def balance_blades(self):
        """sample clips evenly across opponent swords (each sword's clips share 1 / swords)"""
        cnt = np.bincount(self.clip_blade, minlength=NB).astype(np.float64)
        w = 1.0 / cnt[self.clip_blade]
        self.range_p = w / w.sum()


def sample_windows(g, B, T, rng, p_swing=0.6, drop=0.05):
    """[B, T] frame indices (-1 = padding) of windows cut short (see the module doc)"""
    idx = np.full((B, T), -1, np.int64)
    for b in range(B):
        a, e = g.ranges[rng.choice(len(g.ranges), p=g.range_p) if g.range_p is not None else rng.integers(len(g.ranges))]
        sw = np.flatnonzero(g.swing_frames[a:e])
        end = a + (sw[rng.integers(len(sw))] if len(sw) and rng.random() < p_swing else rng.integers(e - a))
        L_ = int(rng.integers(4, T + 1))
        take = []
        i = end
        while i >= a and len(take) < L_:
            if not (take and rng.random() < drop):               # drop 5% of frames (never the last)
                take.append(i)
            i -= 1
        take = take[::-1]
        idx[b, T - len(take):] = take
    return idx


def augment(x, rng_t):
    """crops uint8 [B, T, 3, 96, 96] -> float 0..1, one jitter / shift / scale per window (camera-consistent)"""
    B, T = x.shape[:2]
    x = x.float().div_(255)
    dev = x.device
    br = 1 + (torch.rand(B, 1, 1, 1, 1, device=dev, generator=rng_t) - 0.5) * 0.5
    col = 1 + (torch.rand(B, 1, 3, 1, 1, device=dev, generator=rng_t) - 0.5) * 0.2
    x = (x * br * col).clamp_(0, 1)
    s = 1 + (torch.rand(B, device=dev, generator=rng_t) - 0.5) * 0.2
    sh = (torch.rand(B, 2, device=dev, generator=rng_t) - 0.5) * (16 / 96) * 2 / 1   # +-8 px in [-1, 1] units
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = th[:, 1, 1] = 1 / s
    th[:, :, 2] = sh
    th = th.repeat_interleave(T, 0)
    grid = F.affine_grid(th, (B * T, 3, 96, 96), align_corners=False)
    x = F.grid_sample(x.flatten(0, 1), grid, padding_mode="border", align_corners=False)
    return x.view(B, T, 3, 96, 96)


def batch(g, idx, train, rng_t, cond_drop=0.0):
    dev = g.aux.device
    it = torch.from_numpy(idx).to(dev)
    valid = it >= 0
    i = it.clamp(min=0)
    x = g.x[i]
    if not g.emb:
        x = augment(x, rng_t) if train else x.float().div(255)
    x = x * valid.view(*valid.shape, *([1] * (x.dim() - 2))).to(x.dtype)
    aux = g.aux[i] * valid[..., None]
    cond = g.cond[i]
    if train and cond_drop > 0:                                    # whole windows: "sword not known yet"
        drop = torch.rand(cond.shape[0], 1, 1, device=dev, generator=rng_t) < cond_drop
        cond = torch.where(drop, unknown_cond(*cond.shape[:2], cond.shape[-1], dev), cond)
    tg = {"zone": torch.where(valid, g.zone[i], -1), "tti": g.tti[i], "attack": g.attack[i] & valid,
          "miss": g.miss[i], "swmask": g.swmask[i] & valid, "path": g.path[i], "path_ok": g.path_ok[i] & valid}
    return x, aux, cond, tg


def losses(out, tg, zone_w, miss_pw):
    zl = out["zone"].float().flatten(0, 1)
    zt = tg["zone"].flatten()
    keep = zt >= 0
    lz = F.cross_entropy(zl[keep], zt[keep], weight=zone_w) if keep.any() else zl.sum() * 0
    a = tg["attack"]
    lt = F.huber_loss(out["tti"].float()[a], tg["tti"][a], delta=0.05) * 10 if a.any() else lz * 0
    m = tg["swmask"]
    lm = F.binary_cross_entropy_with_logits(out["miss"].float()[m], tg["miss"][m], pos_weight=miss_pw) if m.any() else lz * 0
    p = tg["path_ok"]
    lp = F.huber_loss(out["path"].float()[p], tg["path"][p], delta=0.1) if p.any() else lz * 0
    return lz + lt + 0.5 * lm + lp, {k: float(v.detach()) for k, v in (("zone", lz), ("tti", lt), ("miss", lm), ("path", lp))}


# ----------------------------------------------------------------------------- train / evaluate
def lr_lambda(steps, warm=0.05, floor=0.01):
    w = max(1, int(steps * warm))

    def f(s):
        if s < w:
            return (s + 1) / w
        u = (s - w) / max(1, steps - w)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * u))
    return f


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _autocast(dev):
    # bfloat16 on the GPU (5.3); plain float32 on the CPU (CPU autocast is slower than fp32 for the GRU)
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


def train_one(encoder, g_tr, g_ho, d_ho, a, post, emb_tr=None):
    dev = g_tr.aux.device
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    rng_t = torch.Generator(device=dev).manual_seed(a.seed)
    net = Anticipator(encoder, pretrained=a.pretrained, cond_dim=COND_DIM if a.cond else 0,
                      cond_heads=a.cond_heads).to(dev) \
        .to(memory_format=torch.channels_last)
    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=True)["state_dict"]
        # an old (no-cond) model into a --cond net: the heads grew (they also see the sword, one per sword
        # with --cond-heads), so those start fresh; everything else (encoder, GRU, ...) is reused
        own = net.state_dict()
        skip = sorted(k for k, v in sd.items() if k in own and own[k].shape != v.shape)
        res = net.load_state_dict({k: v for k, v in sd.items() if k not in skip}, strict=False)
        post(f"  init from {a.init}: {res}" + (f"; started fresh (new shape): {', '.join(skip)}" if skip else ""))
    net.set_aux_stats(g_tr.aux)                                 # always from THIS training set (fine-tuning too)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.steps))
    zt = np.asarray(g_tr.zone.cpu())
    cnt = np.bincount(zt[zt >= 0], minlength=len(ZONES)).astype(np.float64)
    zone_w = torch.tensor(np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1) / len(ZONES), 0) ** 0.5,
                          dtype=torch.float32, device=dev)
    # misses are rare: weight them by the swing-frame ratio (contact : miss) so the head doesn't learn "never"
    mf = g_tr.miss[g_tr.swmask]
    miss_pw = ((1 - mf).sum() / mf.sum().clamp(min=1)).clamp(1, 20).reshape(1)
    fwd = net
    if a.compile:
        import akayuki_compile as C
        fwd = C.compile_model(net, mode="default", post=post)
    step_ms = []
    t0 = time.perf_counter()
    for s in range(a.steps):
        idx = sample_windows(g_tr, a.batch, a.T, rng)
        x, aux, cond, tg = batch(g_tr, idx, True, rng_t, a.cond_drop if a.cond else 0.0)
        _sync(dev)
        ts = time.perf_counter()
        with _autocast(dev):
            out = fwd(x, aux, cond=cond) if a.cond else fwd(x, aux)
        loss, parts = losses(out, tg, zone_w, miss_pw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        _sync(dev)
        step_ms.append((time.perf_counter() - ts) * 1000)
        if s % max(1, a.steps // 5) == 0 or s == a.steps - 1:
            post(f"  [{encoder}] step {s:5d}  loss {float(loss):.3f}  " +
                 "  ".join(f"{k} {v:.3f}" for k, v in parts.items()))
    train_s = time.perf_counter() - t0
    m = evaluate(net, g_ho, d_ho)
    if a.cond:                                      # the same net before the opponent's sword is known
        u = evaluate(net, g_ho, d_ho, cond_unknown=True)
        m["sword_unknown"] = {k: u[k] for k in ("zone_acc", "tti_median_err_ms", "miss_recall", "false_miss_rate")}
    sm = np.array(step_ms[5:] or step_ms)
    m["train"] = {"steps": a.steps, "batch": a.batch, "T": a.T, "seconds": round(train_s, 1),
                  "step_ms_p50": round(float(np.percentile(sm, 50)), 2),
                  "step_ms_p95": round(float(np.percentile(sm, 95)), 2), "compile": bool(a.compile)}
    m["encoder_latency"] = encoder_latency(net, emb_tr is not None)
    m["cond"] = bool(a.cond)
    m["cond_heads"] = bool(a.cond and a.cond_heads)
    m["params"] = sum(p.numel() for p in net.parameters())
    m["trainable_params"] = sum(p.numel() for p in params)
    return net, m


def _core(zone_p, tti_p, miss_p, d, sel):
    """the four 5.5 numbers on the frames in sel (one sword, say)"""
    zone, tti, attack = np.asarray(d["zone"]), np.asarray(d["tti"]), np.asarray(d["attack"])
    za = attack & (zone >= 1) & sel
    at = attack & sel
    err_ms = np.abs(tti_p[at] - tti[at]) * 1000
    sw = np.asarray(d["swing"] & d["mask"]) & sel
    sid, miss = np.asarray(d["swing_id"]), np.asarray(d["miss"])
    tm, ta = [], []
    for k in np.unique(sid[sw]):
        f = sw & (sid == k)
        is_miss = bool(miss[f].any())
        use = f if is_miss else (f & at)
        if use.any():
            (tm if is_miss else ta).append(float(miss_p[use].mean()))
    return {"zone_acc": float((zone_p[za] == zone[za]).mean()) if za.any() else None,
            "tti_median_err_ms": float(np.median(err_ms)) if len(err_ms) else None,
            "miss_recall": float(np.mean(np.array(tm) > 0.5)) if tm else None,
            "false_miss_rate": float(np.mean(np.array(ta) > 0.5)) if ta else None,
            "zone_frames": int(za.sum()), "miss_swings": len(tm), "contact_swings": len(ta)}


@torch.inference_mode()
def evaluate(net, g, d, cond_unknown=False):
    """run every held-out clip from a zero state, like live; score against 5.5"""
    net.eval()
    dev = g.aux.device
    use_cond = getattr(net, "cond_dim", 0) > 0
    zone_p, tti_p, miss_p = (np.zeros(g.n, np.int64), np.zeros(g.n, np.float32), np.zeros(g.n, np.float32))
    path_p = np.zeros((g.n, D.PATH_STEPS * 2), np.float32)
    for a, e in g.ranges:
        x = g.x[a:e][None]
        x = x if g.emb else x.float() / 255
        with _autocast(dev):
            if use_cond:
                out = net(x, g.aux[a:e][None], cond=None if cond_unknown else g.cond[a:e][None])
            else:
                out = net(x, g.aux[a:e][None])
        zone_p[a:e] = out["zone"][0].float().argmax(-1).cpu().numpy()
        tti_p[a:e] = out["tti"][0].float().cpu().numpy()
        miss_p[a:e] = torch.sigmoid(out["miss"][0].float()).cpu().numpy()
        path_p[a:e] = out["path"][0].float().cpu().numpy()
    net.train()
    zone, tti, attack = np.asarray(d["zone"]), np.asarray(d["tti"]), np.asarray(d["attack"])
    za = attack & (zone >= 1)
    early = za & (tti >= 0.1)
    err_ms = np.abs(tti_p[attack] - tti[attack]) * 1000
    # miss: one verdict per swing = mean miss probability over its frames before contact
    sw = np.asarray(d["swing"] & d["mask"])
    sid = np.asarray(d["swing_id"])
    miss = np.asarray(d["miss"])
    verdict = {}
    for k in np.unique(sid[sw]):
        f = sw & (sid == k)
        is_miss = bool(miss[f].any())
        use = f if is_miss else (f & attack)
        if use.any():
            verdict[int(k)] = (is_miss, float(miss_p[use].mean()))
    tm = [p for im, p in verdict.values() if im]
    ta = [p for im, p in verdict.values() if not im]
    pok = np.isfinite(np.asarray(d["path"])).all(1)
    perr = np.linalg.norm((path_p[pok] - np.asarray(d["path"])[pok]).reshape(-1, D.PATH_STEPS, 2), axis=-1)
    # straight-line baseline for the tip path (test 18): tip now + its last velocity x 150 ms
    aux_np, t_np, clip = np.asarray(d["aux"]), np.asarray(d["t_ms"], np.float64), np.asarray(d["clip"])
    prev = np.r_[False, (clip[1:] == clip[:-1]) & (aux_np[1:, 9] > 0) & (aux_np[:-1, 9] > 0)]
    cv = pok & prev
    i = np.flatnonzero(cv)
    cv_err = None
    if len(i):
        v = (aux_np[i, 3:5] - aux_np[i - 1, 3:5]) / np.maximum(t_np[i] - t_np[i - 1], 1)[:, None]
        tgt = np.asarray(d["path"])[i].reshape(-1, D.PATH_STEPS, 2)[:, -1]
        cv_err = float(np.linalg.norm(aux_np[i, 3:5] + v * 150 - tgt, axis=1).mean() * 96)
        e_net = np.linalg.norm(path_p[i].reshape(-1, D.PATH_STEPS, 2)[:, -1] - tgt, axis=1) * 96
        e_cv = np.linalg.norm(aux_np[i, 3:5] + v * 150 - tgt, axis=1) * 96
        net_err_same = float(e_net.mean())
        in_sw = np.asarray(d["swing"])[i]                   # idle frames flatter the straight line: split them out
        sw_cmp = {"net_crop_px": round(float(e_net[in_sw].mean()), 2), "straight_line_crop_px":
                  round(float(e_cv[in_sw].mean()), 2), "frames": int(in_sw.sum())} if in_sw.any() else None
    # zone accuracy by time before contact, and the "tell": per contact swing, how long before contact the
    # predicted zone became right and stayed right until contact (ported from PR #1's metrics)
    by_ms = {}
    for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 400), (400, 1000)):
        f = za & (tti * 1000 >= lo) & (tti * 1000 < hi)
        by_ms[f"{lo}-{hi}"] = {"acc": float((zone_p[f] == zone[f]).mean()) if f.any() else None, "frames": int(f.sum())}
    tells = []
    for k in np.unique(sid[sw]):
        f = np.flatnonzero(sw & (sid == k) & za)
        if not len(f) or miss[f].any():
            continue
        ok = zone_p[f] == zone[f]
        if not ok[-1]:
            tells.append(0.0)                               # wrong right up to contact: no tell
            continue
        j = len(ok) - 1
        while j > 0 and ok[j - 1]:
            j -= 1
        tells.append(float(tti[f[j]] * 1000))
    conf = np.zeros((len(ZONES), len(ZONES)), int)
    np.add.at(conf, (zone[za], zone_p[za]), 1)
    m = {"zone_acc": float((zone_p[za] == zone[za]).mean()) if za.any() else None,
         "zone_acc_early_100ms": float((zone_p[early] == zone[early]).mean()) if early.any() else None,
         "tti_median_err_ms": float(np.median(err_ms)) if len(err_ms) else None,
         "tti_p90_err_ms": float(np.percentile(err_ms, 90)) if len(err_ms) else None,
         "miss_recall": float(np.mean(np.array(tm) > 0.5)) if tm else None,
         "false_miss_rate": float(np.mean(np.array(ta) > 0.5)) if ta else None,
         "path_err_crop_px_150ms": float(perr[:, -1].mean() * 96) if len(perr) else None,
         "path_vs_straight_line_150ms": None if cv_err is None else
         {"net_crop_px": round(net_err_same, 2), "straight_line_crop_px": round(cv_err, 2), "frames": int(len(i)),
          "swing_frames": sw_cmp},
         "zone_acc_by_ms_before_contact": by_ms,
         "tell_ms_median": float(np.median(tells)) if tells else None,
         "tell_ms_p25_p75": [float(np.percentile(tells, 25)), float(np.percentile(tells, 75))] if tells else None,
         "tell_none": int(sum(t == 0 for t in tells)),
         "counts": {"attack_frames": int(attack.sum()), "zone_frames": int(za.sum()), "swings_scored": len(verdict),
                    "miss_swings": len(tm), "contact_swings": len(ta)},
         "zone_confusion": {"rows_true_cols_pred": list(ZONES), "matrix": conf.tolist()}}
    # the same scores per opponent sword and per own style (most likely sword at each frame): a mixed model
    # that blurs the swords shows up here as one sword far below the others
    cnd = np.asarray(d["cond"])
    for key, part in (("by_opp_blade", cnd[:, NB:]), ("by_own_blade", cnd[:, :NB])):
        b = part.argmax(1)
        m[key] = {BLADES[k]: _core(zone_p, tti_p, miss_p, d, b == k) for k in np.unique(b)}
    m["pass"] = {k: (None if m[k] is None else (m[k] >= v if op == ">=" else m[k] <= v))
                 for k, (op, v) in CRITERIA.items()}
    return m


@torch.inference_mode()
def encoder_latency(net, takes_emb, n=200):
    """batch 1, one frame: encoder + fuse + one GRU step, bf16 autocast, eager (ms p50 / p95).
    For dinov2 the frozen ViT pass is timed too (it runs live on every frame)."""
    dev = next(net.parameters()).device
    net.eval()
    cond = unknown_cond(1, 1, net.cond_dim, dev) if getattr(net, "cond_dim", 0) else None
    x = torch.zeros(1, 1, DINO_DIM, device=dev) if takes_emb else torch.zeros(1, 1, 3, 96, 96, dtype=torch.uint8, device=dev)
    aux = torch.zeros(1, 1, AUX_DIM, device=dev)
    h = None
    ts = []
    for i in range(n + 20):
        _sync(dev)
        t = time.perf_counter()
        with _autocast(dev):
            out = net(x, aux, h, cond=cond) if cond is not None else net(x, aux, h)
        h = out["h"]
        _sync(dev)
        if i >= 20:
            ts.append((time.perf_counter() - t) * 1000)
    net.train()
    r = {"p50_ms": round(float(np.percentile(ts, 50)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3)}
    if takes_emb:
        from transformers import Dinov2Config, Dinov2Model
        vit = Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                       intermediate_size=1536, patch_size=14)).to(dev).eval()
        vit = vit.half() if dev.type == "cuda" else vit
        px = torch.zeros(1, 3, 224, 224, device=dev, dtype=torch.half if dev.type == "cuda" else torch.float32)
        tv = []
        for i in range(n + 20):
            _sync(dev)
            t = time.perf_counter()
            vit(pixel_values=px)
            _sync(dev)
            if i >= 20:
                tv.append((time.perf_counter() - t) * 1000)
        r["dinov2_vit_p50_ms"] = round(float(np.percentile(tv, 50)), 3)
        r["dinov2_vit_p95_ms"] = round(float(np.percentile(tv, 95)), 3)
        del vit
    return r


def rank_key(m):
    return (-(m["zone_acc"] or 0), m["tti_median_err_ms"] if m["tti_median_err_ms"] is not None else 1e9)


def drop_heldout(train, heldout):
    """training sessions minus the held-out ones, compared as resolved paths: --heldout data/sessions/x is
    relative, the default training list absolute, and a raw Path compare kept the held-out session in
    training (audit 11 Dec, X-M1)"""
    held = {pathlib.Path(s).resolve() for s in heldout}
    return [s for s in train if pathlib.Path(s).resolve() not in held]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--synth", action="store_true", help="make + label synthetic sessions and train on them")
    ap.add_argument("--synth-dir", default=str(SYNTH_DIR), help="where the synthetic sessions live / are made")
    ap.add_argument("--synth-swings", type=int, default=70, help="swings per synthetic session when making them")
    ap.add_argument("--train", nargs="*", help="session folders to train on (default: data/sessions v2)")
    ap.add_argument("--heldout", help="held-out session folder (default: data/heldout v2)")
    ap.add_argument("--encoder", choices=ENCODERS, default=None, help="default: the comparison's winner, else cnn")
    ap.add_argument("--compare", action="store_true", help="one-off comparison of the four encoders")
    ap.add_argument("--compare-steps", type=int, default=None, help="steps per encoder (default: --steps)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--T", type=int, default=24, help="longest window (frames)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01, help="5.3: try 0.01 and 0.05")
    ap.add_argument("--pretrained", action="store_true", help="ImageNet / DINOv2 weights (downloads ~140 MB once)")
    ap.add_argument("--init", help="start from this model.pt (13.6: pretrain on Studio clips, fine-tune on real)")
    ap.add_argument("--compile", action="store_true", help="torch.compile (tools/akayuki_compile.py), off by default")
    ap.add_argument("--cond", action="store_true", help="condition on your style + the opponent's sword (blades.py)")
    ap.add_argument("--cond-heads", action="store_true", help="with --cond: one output head per opponent sword")
    ap.add_argument("--cond-drop", type=float, default=0.15, help="with --cond: share of windows trained as 'unknown'")
    ap.add_argument("--balance-blades", action="store_true", help="sample clips evenly across opponent swords")
    ap.add_argument("--only-blade", choices=BLADES[1:], help="train only on clips against this opponent sword "
                    "(the one-model-per-sword baseline; read its row in heldout.by_opp_blade)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="cpu only for small synthetic proofs (slow)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODELS / "anticip_v1"))
    a = ap.parse_args(argv)
    post = lambda s: print(s, flush=True)
    if a.cond_heads and not a.cond:
        ap.error("--cond-heads needs --cond")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else None
    if a.device is None or (a.device == "cuda" and not torch.cuda.is_available()):
        sys.exit("needs CUDA (.venv-lab); --device cpu runs small synthetic proofs without it")
    out_dir = pathlib.Path(a.out)
    if (out_dir / "model.pt").exists():                 # CLAUDE.md: never overwrite model files
        sys.exit(f"{out_dir / 'model.pt'} exists: models are never overwritten. Pick a new --out "
                 f"(e.g. {out_dir.name.rsplit('_v', 1)[0]}_v<k+1>).")
    if a.synth and not (pathlib.Path(a.synth_dir) / "heldout_synth" / "states.npz").exists():
        from anticip import synth
        synth.main(["--out", a.synth_dir, "--swings", str(a.synth_swings)])
    tr_s, ho_s = find_sessions(a.synth, a.synth_dir)
    if a.train:
        tr_s = [pathlib.Path(p) for p in a.train]
    if a.heldout:
        ho_s = [pathlib.Path(a.heldout)]
    tr_s = drop_heldout(tr_s, ho_s)
    if not tr_s or not ho_s:
        sys.exit(f"need training and held-out sessions (train {len(tr_s)}, held-out {len(ho_s)})")
    post(f"train: {[s.name for s in tr_s]}  held-out: {[s.name for s in ho_s]}")
    d_tr, d_ho = load(tr_s, post), load(ho_s, post)
    dev = torch.device(a.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"synthetic": bool(a.synth),
               "note": ("SYNTHETIC flat drawings (anticip/synth.py): proves the pipeline runs end to end. "
                        "These numbers say nothing about the real game.") if a.synth else None,
               "criteria_5_5": {k: f"{op} {v}" for k, (op, v) in CRITERIA.items()},
               "data": {"train_sessions": d_tr["session"], "heldout_sessions": d_ho["session"],
                        "train_frames": int(len(d_tr["clip"])), "heldout_frames": int(len(d_ho["clip"])),
                        "train_clips": len(d_tr["ranges"]), "heldout_clips": len(d_ho["ranges"])},
               "config": {k: v for k, v in vars(a).items()}, "torch": torch.__version__,
               "python": sys.version.split()[0],
               "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else f"cpu ({torch.get_num_threads()} threads)",
               "pretrained_weights": bool(a.pretrained)}
    g_cache = {}

    def gpu(enc):
        kind = "emb" if enc == "dinov2" else "img"
        if kind not in g_cache:
            for k in list(g_cache):
                del g_cache[k]
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if kind == "emb":
                e_tr, hit_tr = dino_cache(d_tr, a.pretrained, post, dev)
                e_ho, _ = dino_cache(d_ho, a.pretrained, post, dev)
                g_cache[kind] = (GPUData(d_tr, dev, e_tr), GPUData(d_ho, dev, e_ho), e_tr)
                metrics.setdefault("dinov2_cache", {})["train_cache_hit"] = hit_tr
            else:
                g_cache[kind] = (GPUData(d_tr, dev), GPUData(d_ho, dev), None)
            if a.only_blade:                        # one model per sword (the "separate packs" baseline)
                g = g_cache[kind][0]
                keep = g.clip_blade == BLADES.index(a.only_blade)
                g.ranges = [r for r, k in zip(g.ranges, keep) if k]
                g.clip_blade = g.clip_blade[keep]
            if a.balance_blades:
                g_cache[kind][0].balance_blades()
        return g_cache[kind]

    enc = a.encoder
    if a.compare:
        cmp = {}
        steps_main = a.steps
        a.steps = a.compare_steps or a.steps
        for e in ENCODERS:
            g_tr, g_ho, emb = gpu(e)
            post(f"--- encoder {e}")
            _, m = train_one(e, g_tr, g_ho, d_ho, a, post, emb)
            cmp[e] = m
            post(f"  {e}: zone {m['zone_acc']:.3f}  TTI median {m['tti_median_err_ms']:.1f} ms  "
                 f"miss recall {m['miss_recall']}  false miss {m['false_miss_rate']}  "
                 f"latency {m['encoder_latency']}")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        a.steps = steps_main
        winner = sorted(cmp, key=lambda k: rank_key(cmp[k]))[0]
        metrics["encoder_comparison"] = {"steps_each": a.compare_steps or a.steps, "results": cmp, "winner": winner,
                                         "rule": "highest held-out zone accuracy, then lowest TTI median error; "
                                                 "check latency on the bench before keeping a bigger encoder"}
        enc = enc or winner
    enc = enc or "cnn"
    post(f"--- final model: {enc}, {a.steps} steps")
    g_tr, g_ho, emb = gpu(enc)
    net, m = train_one(enc, g_tr, g_ho, d_ho, a, post, emb)
    metrics.update({"encoder": enc, "heldout": m})
    metrics["passes_5_5"] = all(v for v in m["pass"].values() if v is not None) and None not in m["pass"].values()
    torch.save({"state_dict": net.state_dict(), "encoder": enc, "aux_cols": list(__import__("anticip.common").common.AUX_COLS),
                "zones": list(ZONES), "pretrained": bool(a.pretrained), "synthetic": bool(a.synth),
                "cond_dim": COND_DIM if a.cond else 0, "cond_heads": bool(a.cond and a.cond_heads),
                "blades": list(BLADES)}, out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    post(f"wrote {out_dir / 'model.pt'} and metrics.json")
    post("5.5 on the held-out session:")
    for k, (op, v) in CRITERIA.items():
        post(f"  {k:20s} {m[k]!s:>22}  {op} {v}  -> {'PASS' if m['pass'][k] else 'FAIL' if m['pass'][k] is False else 'n/a'}")


if __name__ == "__main__":
    main()
