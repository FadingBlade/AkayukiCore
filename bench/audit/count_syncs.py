"""Audit: GPU->CPU sync points per FrameReader.read() call, by part (no GPU needed).

On CUDA every one of these makes the CPU wait for the GPU queue to drain: scalar reads
(float()/int()/.item()/bool(), aten._local_scalar_dense), data-dependent shapes (nonzero, unique,
masked_select, equal) and .cpu() / .tolist() copies. The count is the same on the CPU, so this runs anywhere.
Also checks the read() outputs against a saved reference (--save / default compare).
    python bench/audit/count_syncs.py [--save ref.json] [--ref ref.json]
"""
import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_vision as V  # noqa: E402
from PIL import Image  # noqa: E402

SYNC_OPS = {"_local_scalar_dense", "nonzero", "_unique2", "unique_dim", "masked_select", "equal",
            "is_nonzero", "unique_consecutive"}


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.__name__.split(".")[0]
        if name in SYNC_OPS:
            self.n[name] += 1
        return func(*args, **(kwargs or {}))


def summary(res):
    """the parts of read() that the fixes may touch, rounded"""
    r = lambda v: None if v is None else round(float(v), 4)
    out = {"hit": r(res["hit"]), "death": r(res["death"]), "names": [[r(a), r(b)] for a, b in res["names"]],
           "threats": len(res["threats"]), "status": res["status"], "feed": len(res["feed"]),
           "own": None if res["own"] is None else [r(v) for v in (*res["own"]["hilt"], *res["own"]["tip"])],
           "enemies": len(res["enemies"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    ap.add_argument("--ref")
    a = ap.parse_args()
    files = sorted((ROOT / "assets/calib").glob("*.png"))
    rd = V.FrameReader()
    cpu_calls = collections.Counter()
    orig_cpu = torch.Tensor.cpu

    def cpu(self, *x, **k):
        cpu_calls["cpu"] += 1
        return orig_cpu(self, *x, **k)
    orig_tl = torch.Tensor.tolist

    def tolist(self):
        cpu_calls["cpu"] += 1
        return orig_tl(self)
    torch.Tensor.cpu, torch.Tensor.tolist = cpu, tolist
    per, outs, ms = [], {}, []
    for f in files:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        rd.read(rgb)                                      # warm
        cpu_calls.clear()
        with Count() as c:
            t0 = time.perf_counter()
            res = rd.read(rgb)
            ms.append((time.perf_counter() - t0) * 1000)
        tot = sum(c.n.values()) + cpu_calls["cpu"]
        per.append(tot)
        outs[f.name] = summary(res)
    torch.Tensor.cpu, torch.Tensor.tolist = orig_cpu, orig_tl
    print(f"{len(files)} calib frames: sync points per read() p50 {np.median(per):.0f}, max {max(per)}; "
          f"CPU read p50 {np.median(ms):.1f} ms")
    if a.save:
        pathlib.Path(a.save).write_text(json.dumps(outs, indent=1))
    if a.ref:
        ref = json.loads(pathlib.Path(a.ref).read_text())
        diff = [k for k in ref if ref[k] != outs.get(k)]
        print("outputs identical to the reference" if not diff else f"outputs differ on {diff}")
        for k in diff[:3]:
            print(" ", k, ref[k], "->", outs[k])


def by_part(path=None):
    """sync points per FrameReader part on one calib frame (default: the first)"""
    files = sorted((ROOT / "assets/calib").glob("*.png"))
    rgb = np.asarray(Image.open(path or files[0]).convert("RGB"))
    rd = V.FrameReader()
    rd.read(rgb)
    counts = collections.Counter()
    stack = []
    orig_cpu = torch.Tensor.cpu

    def cpu(self, *x, **k):
        counts[stack[-1] if stack else "read()"] += 1
        return orig_cpu(self, *x, **k)

    class C(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.__name__.split(".")[0] in SYNC_OPS:
                counts[stack[-1] if stack else "read()"] += 1
            return func(*args, **(kwargs or {}))

    def wrap(obj, name, label):
        f = getattr(obj, name)

        def g(*x, **k):
            stack.append(label)
            try:
                return f(*x, **k)
            finally:
                stack.pop()
        setattr(obj, name, g)
    for m in ("_prep", "_hit_death", "_feed", "_status", "_own_blade", "_names", "_arrows", "_learned_steel",
              "_enemy_crops", "_motion"):
        wrap(rd, m, m)
    if rd.blade_det is not None:
        wrap(rd.blade_det, "find_tensor", "BladeNet.find_tensor")
    if rd.range is not None:
        wrap(rd.range, "predict", "RangeNet.predict")
    orig_tl = torch.Tensor.tolist

    def tolist(self):
        counts[stack[-1] if stack else "read()"] += 1
        return orig_tl(self)
    torch.Tensor.cpu, torch.Tensor.tolist = cpu, tolist
    with C():
        rd.read(rgb)
    torch.Tensor.cpu, torch.Tensor.tolist = orig_cpu, orig_tl
    return dict(counts)


if __name__ == "__main__":
    if "--parts" in sys.argv:
        sys.argv.remove("--parts")
        print("per part (first calib frame):", by_part())
    main()
