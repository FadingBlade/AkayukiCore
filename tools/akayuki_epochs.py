"""AKAYUKI epoch sweep: how many training epochs each model needs, and how long an epoch takes.

    python tools/akayuki_epochs.py                      # every model, default lengths
    python tools/akayuki_epochs.py --models duel agent  # just these
    python tools/akayuki_epochs.py --quick              # shorter sweep (a first look, ~4x faster)

For each model it trains on your recordings exactly as the real training does (same data, same
held-out split, same loss), checks the held-out part after every epoch, and writes the curve.

Two kinds of model:
  - constant learning rate (sword/duel model, agent): one long run; the best epoch is the one with
    the lowest held-out loss.
  - one-cycle learning rate (coach habits net, BladeNet, RangeNet): the schedule depends on the
    total length, so the best epoch of a 120-epoch run says little about a 40-epoch run. Several
    lengths are trained and compared on their best held-out score.
"Recommended" is the shortest run (or epoch) within --tol of the best held-out score: the extra
epochs past it buy less than the noise between runs.

It NEVER writes to models/: every model it trains goes to a temporary folder that is deleted at
the end. Results: reports/epochs/epochs_<time>.json and .md.
Seconds per epoch are for THIS machine and device (printed in the report); a CUDA GPU is much faster.
"""
import argparse
import datetime
import json
import pathlib
import platform
import random
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import akayuki_paths as P  # noqa: E402

try:
    import torch
except ImportError:
    sys.exit("Missing package (torch). Run in .venv-lab.")

OUT_DIR = P.REPORTS / "epochs"

# lengths tried for the one-cycle models, and the longest run for the constant-rate ones.
# bladenet: 160 dropped after the 5 Dec 2026 GPU sweep (docs/epochs.md); 120 stays the default.
DEFAULTS = {"coach": [4, 8, 12, 20, 30], "duel": [60], "agent": [40],
            "bladenet": [30, 60, 120], "range": [20, 40, 60, 90]}
QUICK = {"coach": [4, 8, 12], "duel": [30], "agent": [20],
         "bladenet": [20, 40], "range": [10, 20, 40]}
CURRENT = {"coach": 8, "duel": "max(10, coach epochs) = 10", "agent": 12, "bladenet": 120, "range": 60}
KIND = {"coach": "one-cycle", "duel": "constant", "agent": "constant", "bladenet": "one-cycle",
        "range": "one-cycle"}
HIGHER_IS_BETTER = {"coach": False, "duel": False, "agent": False, "bladenet": True, "range": True}
METRIC = {"coach": "held-out loss (habits + 5 mechanics + 2 outcome)",
          "duel": "held-out loss (outcomes + 2 enemy + style)",
          "agent": "held-out loss (keys + cursor)",
          "bladenet": "held-out F1 + 0.25 x own-blade accuracy",
          "range": "held-out rank correlation with the depth teacher"}


def seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def quiet(msg):
    print("    " + str(msg), flush=True)


# ----------------------------------------------------------------- one run per model
def run_coach(epochs, tmp):
    import akayuki_coach as C
    C.MODEL_PATH = tmp / "coach.pt"
    C.DUEL = None                                    # the sword model is swept on its own
    s = C.Session(epochs=epochs)
    s.net = None                                     # from scratch, like a first training
    s.retrain(quiet)
    return [r for r in getattr(s, "epoch_log", []) if r["epoch"] <= epochs], "val"


def run_duel(epochs, tmp):
    import akayuki_duel as D
    D.DUEL_PATH = tmp / "duel.pt"
    log = []
    D.train(epochs=epochs, post=quiet, patience=0, log=log, fresh=True)
    return log, "val"


def run_agent(epochs, tmp):
    import akayuki_agent as A
    A.AGENT_PATH = tmp / "agent.pt"
    log = []
    A.train(argparse.Namespace(epochs=epochs, mask=A.DEFAULT_MASK, patience=0), log=log)
    return log, "val"


def run_bladenet(epochs, tmp, eval_every=1):
    import akayuki_bladenet as B
    log = []
    B.train(epochs, post=quiet, path=tmp / "blade_net.pt", eval_every=eval_every, log=log)
    return log, "score"


def run_range(epochs, tmp, eval_every=1):
    import akayuki_range as R
    log = []
    R.train(epochs, post=quiet, path=tmp / "range_net.pt", eval_every=eval_every, log=log)
    return log, "score"


RUN = {"coach": run_coach, "duel": run_duel, "agent": run_agent, "bladenet": run_bladenet,
       "range": run_range}


# ------------------------------------------------------------------------- analysis
# the real training only keeps a check from this fraction of the run on (BladeNet ep >= E // 4,
# RangeNet ep >= E // 3): the sweep scores the same epochs
GATE = {"bladenet": 4, "range": 3}


def best_of(log, key, higher, gate=0):
    first = len(log) // gate if gate else 0
    pts = [(r["epoch"], r[key]) for r in log if r.get(key) is not None and r["epoch"] >= first]
    if not pts:
        return None
    return (max if higher else min)(pts, key=lambda p: p[1])


def within(v, best, tol, higher):
    """v is within tol (fraction) of best"""
    return v >= best - tol * abs(best) if higher else v <= best + tol * abs(best)


def summarise(name, runs, tol, higher):
    gate = GATE.get(name, 0)
    """runs: {length: (log, key)} -> summary dict"""
    out = {"kind": KIND[name], "metric": METRIC[name], "higher_is_better": higher, "runs": {}}
    secs = []
    for L, (log, key) in runs.items():
        b = best_of(log, key, higher, gate)
        s = [r["seconds"] for r in log]
        secs += s
        out["runs"][L] = {"epochs_run": len(log), "best_epoch": None if b is None else b[0],
                          "best": None if b is None else b[1],
                          "final": next((r[key] for r in reversed(log) if r.get(key) is not None), None),
                          "curve": [r.get(key) for r in log], "seconds": s}
    if secs:
        out["sec_per_epoch_p50"] = float(np.percentile(secs, 50))
        out["sec_per_epoch_p95"] = float(np.percentile(secs, 95))
    ok = {L: r for L, r in out["runs"].items() if r["best"] is not None}
    if not ok:
        out["note"] = "no held-out score (not enough data for a held-out part)"
        return out
    if KIND[name] == "constant":
        L, r = next(iter(ok.items()))
        best = r["best"]
        curve = r["curve"]
        rec = next(i + 1 for i, v in enumerate(curve) if v is not None and within(v, best, tol, higher))
        out.update(best_epoch=r["best_epoch"], best=best, recommended_epochs=rec,
                   recommended_score=curve[rec - 1])
        # patience that would have stopped right after the best epoch, with room for noise
        out["overfits_after"] = r["best_epoch"] < len(curve)
    else:
        bestL = (max if higher else min)(ok, key=lambda k: ok[k]["best"])
        best = ok[bestL]["best"]
        rec = min(L for L in ok if within(ok[L]["best"], best, tol, higher))
        out.update(best_length=bestL, best=best, best_epoch=ok[bestL]["best_epoch"],
                   recommended_epochs=rec, recommended_score=ok[rec]["best"])
    out["time_to_recommended_s"] = out.get("sec_per_epoch_p50", 0) * out["recommended_epochs"]
    return out


def fmt(v):
    return "-" if v is None else (f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")


def report_md(res, meta):
    L = [f"# Epoch sweep {meta['time']}", "",
         f"Device: **{meta['device']}** ({meta['cpu_or_gpu']}), Python {meta['python']}, "
         f"torch {meta['torch']}. Tolerance {meta['tol'] * 100:.1f}% of the best held-out score.",
         "Every model was trained from scratch into a temporary folder; models/ was not touched.", "",
         "| Model | Kind | Now | Best run (epochs) | Best epoch | Best held-out | Recommended epochs "
         "| Its held-out | s / epoch p50 (p95) | Time to recommended |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, r in res.items():
        if "recommended_epochs" not in r:
            L.append(f"| {n} | {KIND[n]} | {CURRENT[n]} | - | - | - | - | - | - | "
                     f"{r.get('error') or r.get('note')} |")
            continue
        L.append(f"| {n} | {r['kind']} | {CURRENT[n]} | {r.get('best_length', '-')} | {r['best_epoch']} | "
                 f"{fmt(r['best'])} | **{r['recommended_epochs']}** | {fmt(r['recommended_score'])} | "
                 f"{r['sec_per_epoch_p50']:.2f} ({r['sec_per_epoch_p95']:.2f}) | "
                 f"{r['time_to_recommended_s']:.0f} s |")
        if r.get("error"):
            L.append(f"| | | | | | | | | | {n} (partial): {r['error']} |")
    L += ["", "Held-out score per model:"] + [f"- {n}: {METRIC[n]} ({'higher' if HIGHER_IS_BETTER[n] else 'lower'} "
                                              "is better)" for n in res]
    L += ["", "## Runs", ""]
    for n, r in res.items():
        for Ln, rr in r.get("runs", {}).items():
            curve = ", ".join(fmt(v) for v in rr["curve"])
            L.append(f"- **{n}, {Ln} epochs**: best {fmt(rr['best'])} at epoch {rr['best_epoch']}, "
                     f"final {fmt(rr['final'])}. Curve: {curve}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Epoch sweep: best number of epochs per model")
    ap.add_argument("--models", nargs="*", default=list(DEFAULTS), choices=list(DEFAULTS))
    ap.add_argument("--quick", action="store_true", help="shorter sweep")
    ap.add_argument("--lengths", nargs="*", type=int, help="override the lengths (one model only)")
    ap.add_argument("--tol", type=float, default=0.01, help="'recommended' = within this fraction of best")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    table = QUICK if a.quick else DEFAULTS
    cuda = torch.cuda.is_available()
    meta = {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
            "torch": torch.__version__, "cpu_or_gpu": "CUDA" if cuda else "CPU only",
            "device": torch.cuda.get_device_name(0) if cuda else (platform.processor() or platform.machine())
            + f", {torch.get_num_threads()} threads", "tol": a.tol, "quick": a.quick}
    res = {}
    with tempfile.TemporaryDirectory(prefix="akayuki_epochs_") as td:
        tmp = pathlib.Path(td)
        for name in a.models:
            lengths = a.lengths if (a.lengths and len(a.models) == 1) else table[name]
            print(f"=== {name}: {KIND[name]} learning rate, lengths {lengths}", flush=True)
            runs, err = {}, None
            for L in lengths:
                seed(0)
                t0 = time.perf_counter()
                try:
                    log, key = RUN[name](L, tmp)
                except Exception as e:                # a failed run doesn't lose the finished ones
                    import traceback
                    traceback.print_exc()
                    err = f"{L} epochs failed: {type(e).__name__}: {e}"
                    break
                runs[L] = (log, key)
                b = best_of(log, key, HIGHER_IS_BETTER[name], GATE.get(name, 0))
                print(f"  {name} {L} epochs: {time.perf_counter() - t0:.0f} s, best held-out "
                      f"{fmt(None if b is None else b[1])} at epoch {None if b is None else b[0]}",
                      flush=True)
            res[name] = summarise(name, runs, a.tol, HIGHER_IS_BETTER[name]) if runs else {}
            if err:
                res[name]["error"] = err
            if not runs:
                res[name].setdefault("note", "no run finished")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"epochs_{stamp}.json").write_text(json.dumps({"meta": meta, "results": res}, indent=1,
                                                         default=float))
    md = report_md(res, meta)
    (out / f"epochs_{stamp}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"written {out / f'epochs_{stamp}.md'} and .json")


if __name__ == "__main__":
    main()
