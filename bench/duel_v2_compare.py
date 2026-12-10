#!/usr/bin/env python3
"""
Sword model v1 vs v2 (10 Dec 2026, reports/parry_speed_theory.md). The coach's parry labels were mostly
misread clashes. v2 keeps the parry column only as a hidden helper: never shown, never in the advice
score, not used for style. v2drop doesn't train the column at all. Both are trained fresh from the same seeds on
data/sessions/*.npz and scored on the held-out session (data/heldout/session_20261126_011156.npz),
which neither trains on.

Scores (parry is not scored: its labels are the problem):
  impact / hit   AUC and log loss of the outcome odds for the move you actually made, per window
  advice         how often v1 and v2 pick the same best sword move
  latency        advise() p50 / p95 ms (same network size, so it should match)

    python bench/duel_v2_compare.py [--seeds 0 1 2] [--epochs 12] [--install 0]

--install SEED also saves that seed's v2 model as models/duel_v2/duel.pt with metrics.json (the old
models/duel.pt is never touched). Run with .venv-lab (training env). Results: bench/duel_v2_compare.json
"""
import argparse
import json
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_duel as D  # noqa: E402
import akayuki_paths as P  # noqa: E402

VERSIONS = ("v1", "v2", "v2drop")  # v2: parry column a hidden helper; v2drop: parry column not trained at all
HELD = ROOT / "data" / "heldout" / "session_20261126_011156.npz"


def auc(y, p):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    r = np.argsort(np.argsort(p)) + 1.0
    # ties: average ranks
    order = np.argsort(p)
    ps = p[order]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def held_windows():
    arr = D.session_arrays(np.load(HELD))
    if arr is None:
        raise SystemExit(f"{HELD.name}: no usable vision rows")
    return D.windows(*arr)


@torch.no_grad()
def score(net, hw, parry_learned):
    seq, a, lab = (torch.from_numpy(z).to(D.DEV) for z in hw[:3])
    ps = []
    for b in range(0, len(seq), 1024):
        q, _, _ = net(seq[b:b + 1024], a[b:b + 1024])
        ps.append(torch.sigmoid(q.float()))
    p = torch.cat(ps).cpu().numpy()
    y = lab.cpu().numpy()
    out = {}
    for k, name in ((0, "impact"), (2, "hit")):
        pk = np.clip(p[:, k], 1e-6, 1 - 1e-6)
        out[name] = {"auc": auc(y[:, k] > 0.5, pk),
                     "logloss": float(-np.mean(y[:, k] * np.log(pk) + (1 - y[:, k]) * np.log(1 - pk))),
                     "positives": int((y[:, k] > 0.5).sum())}
    # best move per window, as advise() picks it
    keys = hw[1][:, :D.NK]
    best = []
    D.PARRY_LEARNED = parry_learned
    for i in range(0, len(hw[0]), 7):                      # every 7th window: ~360 decisions
        best.append(D.advise(net, hw[0][i], keys[i])["best"])
    return out, best


def latency(net, hw, parry_learned, n=300):
    D.PARRY_LEARNED = parry_learned
    keys = hw[1][:, :D.NK]
    ts = []
    for i in range(n + 20):
        j = i % len(hw[0])
        t0 = time.perf_counter()
        D.advise(net, hw[0][j], keys[j])
        if D.DEV == "cuda":
            torch.cuda.synchronize()
        if i >= 20:
            ts.append((time.perf_counter() - t0) * 1000)
    return {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95))}


def train_one(version, seed, epochs, tmp):
    D.PARRY_LABELS = version == "v1"
    D.PARRY_AUX = version == "v2"
    D.DUEL_VERSION = version
    D.DUEL_PATH = tmp / f"duel_{version}_s{seed}.pt"
    lines = []
    net = D.train(epochs=epochs, post=lines.append, fresh=True, seed=seed)
    return net, D.DUEL_PATH, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12, help="the coach's own default (epoch sweep 5 Dec)")
    ap.add_argument("--install", type=int, default=None, help="save this seed's v2 as models/duel_v2/")
    a = ap.parse_args()
    hw = held_windows()
    print(f"held-out: {len(hw[0])} windows, impacts {int(hw[2][:, 0].sum())}, "
          f"parries {int(hw[2][:, 1].sum())}, hits {int(hw[2][:, 2].sum())}; device {D.DEV}")
    res = {"heldout": HELD.name, "windows": len(hw[0]), "epochs": a.epochs, "runs": []}
    D.DUEL_PATH = P.DUEL_NET                     # score models/duel.pt itself, whatever the default version
    installed = D.load() if P.DUEL_NET.exists() else None
    if installed is not None:
        s, best_inst = score(installed, hw, True)
        res["installed_v1"] = {"file": str(P.DUEL_NET.relative_to(ROOT)), **s}
        print("installed models/duel.pt:", json.dumps(s))
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="duelcmp_"))
    try:
        for seed in a.seeds:
            run = {"seed": seed}
            bests = {}
            for ver in VERSIONS:
                t0 = time.perf_counter()
                net, path, lines = train_one(ver, seed, a.epochs, tmp)
                s, best = score(net, hw, ver == "v1")
                run[ver] = {**s, "train_s": round(time.perf_counter() - t0, 1),
                            "kept": next((ln for ln in lines if "kept epoch" in ln), None),
                            "latency_ms": latency(net, hw, ver == "v1")}
                bests[ver] = best
                print(f"seed {seed} {ver}: impact AUC {s['impact']['auc']:.3f} loss {s['impact']['logloss']:.3f} | "
                      f"hit AUC {s['hit']['auc']:.3f} loss {s['hit']['logloss']:.3f} | "
                      f"advise p50/p95 {run[ver]['latency_ms']['p50']:.2f}/{run[ver]['latency_ms']['p95']:.2f} ms")
                if ver == "v2" and a.install == seed:
                    dst = P.MODELS / "duel_v2"
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, dst / "duel.pt")
                    run["installed_as"] = str((dst / "duel.pt").relative_to(ROOT))
            same = np.mean([x == y for x, y in zip(bests["v1"], bests["v2"])])
            run["advice_same_share"] = float(same)
            if "v2drop" in bests:
                run["advice_same_share_drop"] = float(np.mean([x == y for x, y in zip(bests["v1"], bests["v2drop"])]))
            print(f"seed {seed}: same best move in {same * 100:.0f}% of {len(bests['v1'])} held-out decisions")
            res["runs"].append(run)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for ver in VERSIONS:
        for k in ("impact", "hit"):
            vals = [r[ver][k]["auc"] for r in res["runs"] if r[ver][k]["auc"] is not None]
            res.setdefault("mean", {}).setdefault(ver, {})[f"{k}_auc"] = float(np.mean(vals)) if vals else None
            res["mean"][ver][f"{k}_logloss"] = float(np.mean([r[ver][k]["logloss"] for r in res["runs"]]))
    print("mean:", json.dumps(res["mean"]))
    out = ROOT / "bench" / "duel_v2_compare.json"
    out.write_text(json.dumps(res, indent=1))
    if a.install is not None:
        r = next(x for x in res["runs"] if x["seed"] == a.install)
        meta = {"name": "duel_v2", "made": time.strftime("%Y-%m-%d"),
                "what": "Sword model (akayuki_duel.DuelNet). The coach's parry labels (mostly misread clashes, "
                        "reports/parry_speed_theory.md) are kept only as a hidden helper: no parry chance is "
                        "shown or used in the advice score, and style learns from landed hits only. "
                        "Switch: AKAYUKI_DUEL=v2.",
                "seed": a.install, "epochs": a.epochs, "heldout": res["heldout"],
                "heldout_scores": {k: r["v2"][k] for k in ("impact", "hit")},
                "v1_same_seed": {k: r["v1"][k] for k in ("impact", "hit")},
                "advice_same_share": r["advice_same_share"], "compare": "bench/duel_v2_compare.json"}
        (P.MODELS / "duel_v2" / "metrics.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
