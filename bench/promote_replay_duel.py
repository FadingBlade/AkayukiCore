#!/usr/bin/env python3
"""
Replay of a past model decision through the M4 promotion rule (always-on design, milestone M4,
"Measured by"). On 10 Dec you installed sword model v2 (models/duel_v2/duel.pt) and did not take
v2drop (better impact AUC, much worse hit AUC) or keep v1 (bench/duel_v2_compare.json). This trains
the same challengers again from the same recipe and judges each pair of seeds against the installed
v2 with akayuki_promote.judge: primary metric impact AUC (MIN_GAIN +0.005), guard hit AUC, blocks of
240 windows (1 min), 1000 resamples, on the held-out session (data/heldout/session_20261126_011156.npz).
The rule must keep v2 every time.

The design also names duel_v3 / duel_v3c (made 11 Dec, not in git: they're only on your PC). Give their
files with --files: each one is judged against v2 as it is (ONE model, so rule 2's second seed is
missing: the result says what rules 1, 3 and 4 alone decide). A file this repo's DuelNet can't load is
reported as such.

    python bench/promote_replay_duel.py [--epochs 12] [--files models/duel_v3/duel.pt models/duel_v3c/duel.pt]
                                                              -> bench/promote_replay_duel.json
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "bench"))
import akayuki_duel as D  # noqa: E402
import akayuki_promote as PR  # noqa: E402
import duel_v2_compare as C  # noqa: E402

CHAMPION = ROOT / "models" / "duel_v2" / "duel.pt"
CHALLENGERS = {"v2 (same recipe, new seeds)": ("v2", (1, 2)), "v1": ("v1", (0, 1)), "v2drop": ("v2drop", (0, 1))}


@torch.no_grad()
def window_rows(net, hw):
    seq, a, lab = (torch.from_numpy(z).to(D.DEV) for z in hw[:3])
    ps = []
    for b in range(0, len(seq), 1024):
        q, _, _ = net(seq[b:b + 1024], a[b:b + 1024])
        ps.append(torch.sigmoid(q.float()))
    p = torch.cat(ps).cpu().numpy()
    y = lab.cpu().numpy() > 0.5
    return [{"p_impact": float(p[i, 0]), "y_impact": bool(y[i, 0]), "p_hit": float(p[i, 2]), "y_hit": bool(y[i, 2])}
            for i in range(len(p))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--files", nargs="*", default=[], help="existing sword-model files to judge against v2 as they are")
    ap.add_argument("--skip-train", action="store_true", help="only the --files (no retraining)")
    a = ap.parse_args()
    hw = C.held_windows()
    D.DUEL_PATH = CHAMPION
    champ = D.load()
    old = window_rows(champ, hw)
    print(f"held-out: {len(old)} windows; champion {CHAMPION.relative_to(ROOT)}: impact AUC "
          f"{PR.METRICS['impact_auc'](old):.3f}, hit AUC {PR.METRICS['hit_auc'](old):.3f}; device {D.DEV}")
    out = {"heldout": C.HELD.name, "windows": len(old), "epochs": a.epochs, "champion": str(CHAMPION.relative_to(ROOT)),
           "champion_scores": {"impact_auc": PR.METRICS["impact_auc"](old), "hit_auc": PR.METRICS["hit_auc"](old)},
           "rule": {"min_gain": PR.MIN_GAIN["duel"], "guard_margin": PR.GUARD_MARGIN["duel"], "block": PR.BLOCK["duel"],
                    "n_boot": PR.N_BOOT, "min_evidence": PR.MIN_EVIDENCE["duel"]},
           "challengers": {}}
    for f in a.files:
        f = pathlib.Path(f)
        D.DUEL_PATH = f
        net = D.load()
        if net is None:
            out["challengers"][f.as_posix()] = {"decision": "not scored",
                                                "why": "this repo's DuelNet can't load it (other input size or layers)"}
            print(f"{f}: can't be loaded by this repo's DuelNet")
            continue
        j = PR.judge("duel", old, [window_rows(net, hw)], guards=("hit_auc",), min_seeds=1)
        out["challengers"][f.as_posix()] = {
            "file": f.as_posix(), "seeds": "one model (rule 2 not checked)", "decision": j["decision"], "why": j["why"],
            "per_seed": [{k: s.get(k) for k in ("old", "new", "gain", "lo", "hi", "fails")} |
                         {"guards": s.get("guards")} for s in j["seeds"]]}
        print(f"{f} (one model): {j['decision'].upper()}  {j['why']}")
    with tempfile.TemporaryDirectory(prefix="replay_") as td:
        for label, (ver, seeds) in ({} if a.skip_train else CHALLENGERS).items():
            news = []
            t0 = time.perf_counter()
            for seed in seeds:
                net, _, _ = C.train_one(ver, seed, a.epochs, pathlib.Path(td))
                news.append(window_rows(net, hw))
            j = PR.judge("duel", old, news, guards=("hit_auc",))
            out["challengers"][label] = {
                "version": ver, "seeds": list(seeds), "train_s": round(time.perf_counter() - t0, 1),
                "decision": j["decision"], "why": j["why"],
                "per_seed": [{k: s.get(k) for k in ("old", "new", "gain", "lo", "hi", "fails")} |
                             {"guards": s.get("guards")} for s in j["seeds"]]}
            print(f"{label}: {j['decision'].upper()}  {j['why']}")
    out["v2_stays"] = all(c["decision"] != "install" for c in out["challengers"].values())
    print("v2 stays:", out["v2_stays"])
    f = ROOT / "bench" / ("promote_replay_duel_files.json" if a.skip_train else "promote_replay_duel.json")
    f.write_text(json.dumps(out, indent=1))
    print("wrote", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
