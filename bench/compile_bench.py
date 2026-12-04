#!/usr/bin/env python3
"""
torch.compile vs eager for BladeNet, lab only (.venv-lab, design 8.6 / 14.5). 04/12 task.

    python bench/compile_bench.py infer            BladeDetector: eager / hand-written CUDA graph /
                                                   torch.compile(reduce-overhead), batch 1 and 4
    python bench/compile_bench.py step             one training step (FP16 autocast, AdamW, real
                                                   batches): eager vs torch.compile
    python bench/compile_bench.py train --epochs 20    the real train() both ways (scratch model
                                                   files, models/ is not touched): wall time + F1

Results are merged into bench/compile.json. Times are per call with torch.cuda.synchronize().
"""
import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_bladenet as B  # noqa: E402
import akayuki_compile as C  # noqa: E402

OUT = ROOT / "bench" / "compile.json"
SCRATCH = ROOT / "bench" / "runs" / "compile_scratch"


def stats(ms):
    a = np.asarray(ms)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "mean": round(float(a.mean()), 3), "n": int(len(a))}


def save(section, res):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[section] = res
    d.setdefault("env", {}).update(python=platform.python_version(), torch=torch.__version__,
                                   gpu=torch.cuda.get_device_name(0))
    OUT.write_text(json.dumps(d, indent=1))
    print(f"saved {OUT.relative_to(ROOT)} [{section}]")


def timeit(fn, n):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000)
    return out


# --------------------------------------------------------------------------- inference
def same_blades(ra, rb, tol=0.01):
    """(enemy blades, own) from two runs: same blade count / own found, every hilt and tip
    within tol (fraction of the frame). -> (same?, worst endpoint shift among matched blades)"""
    (ea, oa), (eb, ob) = ra, rb
    if len(ea) != len(eb) or (oa is None) != (ob is None):
        return False, 0.0
    worst = 0.0
    for x, y in zip(sorted(ea, key=lambda b: b["hilt"]), sorted(eb, key=lambda b: b["hilt"])):
        worst = max(worst, B._seg_err(x, [*y["hilt"], *y["tip"]])[0])
    if oa is not None:
        worst = max(worst, B._seg_err(oa, [*ob["hilt"], *ob["tip"]])[0])
    return worst <= tol, worst


def infer(n=1000, n_frames=200):
    import random
    from PIL import Image
    items = B.dataset()
    val, _ = B.split(items)
    random.seed(0)
    frames = [it[0] for it in val[:n_frames]]
    det = {r: B.BladeDetector(runner=r) for r in ("eager", "graph", "compile")}
    print(det["graph"].info)
    d0 = det["graph"]
    xs = []
    for p in frames:
        with Image.open(p) as im:
            img = torch.from_numpy(np.asarray(im.convert("RGB"))).permute(2, 0, 1).float().to(B.DEV)
        xs.append(d0._fit(img))
    res = {"frames": len(xs)}
    with torch.no_grad():
        ref32 = [torch.sigmoid(d0.net(x)) for x in xs]           # FP32 eager: the reference
    for bs in (1, 4):
        batches = [torch.cat(xs[i:i + bs]) for i in range(0, len(xs) - bs + 1, bs)]
        refs = [torch.cat(ref32[i:i + bs]) for i in range(0, len(xs) - bs + 1, bs)]
        r = {}
        outs = {}
        for name, d in det.items():
            t0 = time.perf_counter()
            d._prob(batches[0])                                  # graph capture / compile
            torch.cuda.synchronize()
            first = (time.perf_counter() - t0) * 1000
            outs[name] = [d._prob(b).clone() for b in batches]
            k = [0]

            def call():
                d._prob(batches[k[0] % len(batches)])
                k[0] += 1
            timeit(call, 50)
            r[name] = {"first_call_ms": round(first, 1), "runner": d.runner, **stats(timeit(call, n))}
            diff = max(float((o - ref).abs().max()) for o, ref in zip(outs[name], refs))
            r[name]["max_diff_vs_fp32"] = round(diff, 5)
        for name in ("eager", "compile"):
            r[name]["max_diff_vs_graph"] = round(max(float((a - b).abs().max())
                                                     for a, b in zip(outs[name], outs["graph"])), 5)
            same, worst = 0, 0.0
            for a, b in zip(outs[name], outs["graph"]):
                for ra, rb in zip(B.blades_from_prob(a, d0.thr), B.blades_from_prob(b, d0.thr)):
                    ok, w = same_blades(ra, rb)
                    same += ok
                    worst = max(worst, w)
            r[name]["same_blades_as_graph"] = f"{same}/{len(batches) * bs} images"
            r[name]["worst_endpoint_shift"] = round(worst, 4)
        res[f"batch{bs}"] = r
        print(f"batch {bs}:")
        for name, v in r.items():
            print(f"  {name:<8} p50 {v['p50']:.3f}  p95 {v['p95']:.3f} ms  first call {v['first_call_ms']:.0f} ms  "
                  f"max diff vs FP32 {v['max_diff_vs_fp32']}"
                  + (f", vs graph {v['max_diff_vs_graph']}, same blades {v['same_blades_as_graph']}"
                     if "max_diff_vs_graph" in v else ""))
    res["coach_style_heldout"] = {}
    for name in ("graph", "compile"):
        torch._dynamo.reset()
        m = B.evaluate_like_coach(runner=name)
        res["coach_style_heldout"][name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
        print(f"  held-out, read like the coach (frame + close-ups), {name}: F1 {m['f1']:.4f} "
              f"(found {m['recall'] * 100:.1f}%, real {m['precision'] * 100:.1f}%, {m['n']} blades)")
    save("infer", res)


# --------------------------------------------------------------------------- training step
def step(n_batches=24, reps=8, modes=("off", "default")):
    torch.manual_seed(0)
    items = B.dataset()
    _, tr = B.split(items)
    loader = B._loader(tr, B.TRAIN_BATCH, False, 0, B.N_OUT, 0.0)
    data = []
    for x, t, m in loader:
        data.append((x.to(B.DEV).contiguous(memory_format=torch.channels_last), t.to(B.DEV), m.to(B.DEV)))
        if len(data) == n_batches:
            break
    pw = torch.tensor([10.0, 60.0, 60.0, 10.0, 60.0, 60.0], device=B.DEV).view(1, 6, 1, 1)
    torch.backends.cudnn.benchmark = True
    res = {"batch": B.TRAIN_BATCH, "batches": len(data), "input": [B.IN_W, B.IN_H]}
    losses = {}
    for mode in modes:
        torch._dynamo.reset()
        torch.manual_seed(0)
        net = B.BladeNet(B.N_OUT, B.N_IN).to(B.DEV).to(memory_format=torch.channels_last)
        fwd = C.compile_model(net, mode, dynamic=False) if mode != "off" else net
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        k = [0]
        ls = []

        def one():
            x, t, m = data[k[0] % len(data)]
            k[0] += 1
            with torch.autocast("cuda", dtype=torch.float16):
                out = fwd(x)
            o = out.float()
            l = F.binary_cross_entropy_with_logits(o[:, :6], t[:, :6], pos_weight=pw, reduction="none") * m[:, :6]
            loss = l[:, :3].sum() / m[:, :3].sum().clamp(min=1) + l[:, 3:6].sum() / m[:, 3:6].sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ls.append(loss.detach())
        t0 = time.perf_counter()
        one()
        torch.cuda.synchronize()
        first = (time.perf_counter() - t0) * 1000
        times = timeit(one, len(data) * reps - 1)
        losses[mode] = torch.stack(ls).float().cpu().numpy()
        res[mode] = {"first_step_ms": round(first, 1), **stats(times[len(data):])}
        print(f"  {mode:<10} p50 {res[mode]['p50']:.2f}  p95 {res[mode]['p95']:.2f} ms/step, "
              f"first step {first / 1000:.1f} s, loss after {len(ls)} steps {losses[mode][-1]:.4f}")
    for mode in modes[1:]:
        a, b = losses["off"], losses[mode]
        res[mode]["loss_rel_diff_first_step"] = round(float(abs(b[0] - a[0]) / a[0]), 6)
        res[mode]["loss_last_eager_vs_this"] = [round(float(a[-1]), 4), round(float(b[-1]), 4)]
    save("step", res)


# --------------------------------------------------------------------------- whole train()
def train(epochs, modes=("off", "default")):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    res = {"epochs": epochs}
    for mode in modes:
        torch._dynamo.reset()
        lines = []

        def post(s):
            lines.append(s)
            print(s)
        t0 = time.perf_counter()
        B.train(epochs, post=post, path=SCRATCH / f"blade_net_{mode}.pt", compile_mode=mode)
        wall = time.perf_counter() - t0
        ck = torch.load(SCRATCH / f"blade_net_{mode}.pt", map_location="cpu")
        res[mode] = {"wall_s": round(wall, 1), "f1": round(ck["f1"], 3), "own": round(ck["own"], 3),
                     "recall": round(ck["recall"], 3), "precision": round(ck["precision"], 3),
                     "last_lines": lines[-3:]}
    save(f"train_{epochs}ep", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("infer", "step", "train"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--modes", default="off,default")
    a = ap.parse_args()
    if a.what == "infer":
        infer()
    elif a.what == "step":
        step(modes=tuple(a.modes.split(",")))
    else:
        train(a.epochs, tuple(a.modes.split(",")))
