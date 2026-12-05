"""Test 29: epoch sweep (tools/akayuki_epochs.py) logic, no game, no training.
1. 'best' and 'recommended' on hand-made curves, for constant-rate and one-cycle models, both score
   directions, and the BladeNet/RangeNet gate (early epochs the real training never keeps).
2. The duel model's held-out split: no window in the held-out part shares a tick with a training
   window of the same session (gap of SEQ + AHEAD ticks).
3. The sweep's run functions point every model path at the temporary folder, never at models/.
Runs on 3.13 and 3.15 (needs numpy + torch only)."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_epochs as E  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


def log(vals, key):
    return [{"epoch": i + 1, "seconds": 1.0, key: v} for i, v in enumerate(vals)]


# 1a. constant rate, lower is better: dips at epoch 4, back up after (overfitting)
curve = [1.0, 0.8, 0.705, 0.70, 0.72, 0.9]
s = E.summarise("duel", {6: (log(curve, "val"), "val")}, 0.01, False)
check(s["best_epoch"] == 4 and s["recommended_epochs"] == 3,
      f"constant: best epoch 4, recommended 3 (within 1%): got {s['best_epoch']}, {s['recommended_epochs']}")
check(s["overfits_after"], "constant: flags that the held-out loss rose after the best epoch")

# 1b. one-cycle, higher is better: the longest run wins, but 60 is within 1%
runs = {30: (log([0.1] * 29 + [0.60], "score"), "score"),
        60: (log([0.1] * 59 + [0.795], "score"), "score"),
        120: (log([0.1] * 119 + [0.80], "score"), "score")}
s = E.summarise("bladenet", runs, 0.01, True)
check(s["best_length"] == 120 and s["recommended_epochs"] == 60,
      f"one-cycle: best run 120, recommended 60: got {s['best_length']}, {s['recommended_epochs']}")

# 1c. gate: a lucky early check (epoch 2 of 40) is ignored, as the real RangeNet training ignores it
g = log([0.9, 0.95] + [0.5] * 37 + [0.6], "score")
b = E.best_of(g, "score", True, E.GATE["range"])
check(b == (40, 0.6), f"gate: early epochs not counted for RangeNet: got {b}")

# 1d. a failed run keeps the finished runs in the report
part = E.summarise("bladenet", {30: runs[30], 60: runs[60]}, 0.01, True)
part["error"] = "160 epochs failed: AcceleratorError"
md = E.report_md({"bladenet": part}, {"time": "t", "device": "d", "cpu_or_gpu": "CPU", "python": "3",
                                       "torch": "2", "tol": 0.01})
check("**60**" in md and "partial" in md, "partial sweep: finished runs still reported, failure noted")

# 2. duel held-out split has a gap (the real load_sessions, on a fake session of 400 windows)
try:
    import tempfile
    import akayuki_duel as D
    with tempfile.TemporaryDirectory() as td:
        np.savez(pathlib.Path(td) / "session_x.npz", a=np.zeros(1))
        D.DATA_DIR = pathlib.Path(td)
        D.session_arrays = lambda d: (None, None, None)
        D.windows = lambda *_: tuple(np.arange(400) for _ in range(6))   # window index = tick it starts at
        tr, va, used = D.load_sessions(0.1)
    gap = int(va[0].min() - tr[0].max())
    check(used == 1 and gap > D.SEQ + D.AHEAD,
          f"duel split: held-out starts {gap} windows after training ends (need > SEQ + AHEAD = "
          f"{D.SEQ + D.AHEAD}); {len(tr[0])} train / {len(va[0])} held-out")
except ImportError as e:                       # mss etc. missing on a bare test machine
    print(f"SKIP duel split ({e})")

# 3. no run function writes into models/
src = (ROOT / "tools" / "akayuki_epochs.py").read_text()
for name in ("MODEL_PATH = tmp", "DUEL_PATH = tmp", "AGENT_PATH = tmp", 'path=tmp / "blade_net.pt"',
             'path=tmp / "range_net.pt"'):
    check(name in src, f"sweep writes to the temporary folder: {name}")
check("fresh=True" in src, "duel sweep starts from scratch, not from the saved models/duel.pt")

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
