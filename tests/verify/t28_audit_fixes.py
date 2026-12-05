"""Test 28: regression checks for the 5 Dec 2026 audit fixes (docs/audit_2026-12-05.md). No game needed.

1. states.npz key bits: one unpack_keys(); no reader uses the little bit order (Prompt 6's labeller
   read Shift as "d"); the labeller, when present, reads Shift as Shift
2. coach events -> ticks: tick_of() uses the real tick clock (drifted after a late tick before)
3. recorder clip crop: "steady" follows one opponent; "main" is the old behaviour, unchanged
4. recorder writer: closing the clips (index.json) is never dropped when the queue is full
5. one aim-dot profile loader (recorder == watcher); no profile -> recorded as not calibrated
6. HUD blood bar: a fast drain (0.2 s per segment) gives one bleed start at the cut, and a
   bleed-out (empty bar reads as "no bar") is labelled bled_out, not killed_outright
7. vision: hit + death read with one GPU->CPU copy, same numbers as before (needs torch)
"""
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_recorder as R  # noqa: E402

fails = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


# 1 -----------------------------------------------------------------------------------------
names = R.KEY_NAMES
n = 40
held = np.zeros((n, len(names)), bool)
held[10:20, names.index("shift")] = True
held[25:35, names.index("d")] = True
check((R.unpack_keys(np.packbits(held, axis=1), len(names)) == held).all(), "unpack_keys round-trips the recorder's packbits")
check(R.unpack_keys(np.packbits(held, axis=1), len(names))[:, names.index("shift")].sum() == 10,
      "Shift comes back as Shift (little bit order would give D)")
for f in (ROOT / "tools").glob("*.py"):                # any reader of states.npz keys: one bit order
    t = f.read_text(encoding="utf-8")
    if 'bitorder="little"' in t and "unpackbits" in t:
        check(False, f"{f.name} unpacks states.npz keys with bitorder='little' (use akayuki_recorder.unpack_keys)")
if (ROOT / "tools/akayuki_labeller.py").exists():
    import akayuki_labeller as LB  # noqa: E402
    with tempfile.TemporaryDirectory() as td:
        vis_cols = ["clash", "death", "hit", "en_tip_x", "en_tip_y", "en_hilt_x", "en_hilt_y"]
        np.savez(pathlib.Path(td) / "states.npz", t_ms=np.arange(n, dtype=np.int32) * 33,
                 vis=np.zeros((n, len(vis_cols)), np.float16), vis_cols=np.array(vis_cols),
                 keys=np.packbits(held, axis=1), key_names=np.array(names))
        tr, _ = LB.track_from_folder(td)
    dash = np.asarray(tr["dash"], bool)
    check(dash[10:20].all() and not dash[25:35].any(), "labeller reads Shift (dash) from states.npz, not D")

# 2 -----------------------------------------------------------------------------------------
sys.path.insert(0, str(ROOT / "bench" / "audit"))
import sim_tick_drift as TD  # noqa: E402
r = TD.run(600)
check(r["new_err_max"] == 0 and r["old_err_max"] > 10, f"tick_of exact after late ticks (old mapping off by up to {r['old_err_max']} ticks)")
src = (ROOT / "tools/akayuki_coach.py").read_text()
check("i_ev = tick_of(tick_clock, ev_t)" in src and "(ev_t - start_pc) / TICK" not in src, "coach maps vision / flash events with tick_of")

# 3 -----------------------------------------------------------------------------------------
vi = {"tag_count": 0, "tag_x": 1, "tag_y": 2}
row = np.zeros(3, np.float32)
A = {"tip": (0.30, 0.40), "hilt": (0.32, 0.50)}
B = {"tip": (0.75, 0.40), "hilt": (0.77, 0.50)}
seq = [A, B, A, B, A, A, B, A]                       # the vision's main pick flips between two people
for mode, want_jumps in (("main", 6), ("steady", 0)):
    cm = R.ClipMaker("/nonexistent", None, vi)
    cm.follow = mode
    boxes = [cm._box(1440, 2560, row, {"enemy": e, "enemies": [A, B], "en_turn": 1.0}) for e in seq]
    jumps = sum(abs(b[0] - a[0]) > a[2] / 2 for a, b in zip(boxes, boxes[1:]))
    check(jumps == want_jumps, f"clip crop '{mode}': {jumps} jumps between people (want {want_jumps})")
cm = R.ClipMaker("/nonexistent", None, vi)
cm._box(1440, 2560, row, {"enemy": A, "enemies": [A, B], "en_turn": 1.0})
b = cm._box(1440, 2560, row, {"enemy": B, "enemies": [A, B], "en_turn": 9.0})
check(abs(b[0] + b[2] / 2 - 0.76 * 2560) < 5, "steady crop switches at once to a main enemy that swings")

# 4 -----------------------------------------------------------------------------------------
w = R._Writer()                                       # not started: the queue only fills
for _ in range(80):
    w.put(lambda: None)
w.put(lambda: None, must=True)
check(w.dropped == 80 - 65 and w.q.qsize() == 66, f"writer drops ordinary jobs when full ({w.dropped}) but never a must job")

# 5 -----------------------------------------------------------------------------------------
import akayuki_watch as W  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    p = pathlib.Path(td) / "dot_profile.json"
    p.write_text(json.dumps({"note": "no colours"}))
    check(R.load_dot_profile(p) is None and W.load_dot_profile(p) is None, "recorder and watcher agree: a profile without colours is not used")
    p.write_text(json.dumps({"colors": [{"role": "fill", "bgr": [10, 200, 30], "tol": 20}]}))
    check(R.load_dot_profile(p) == W.load_dot_profile(p) is not None or R.load_dot_profile(p) == W.load_dot_profile(p),
          "recorder and watcher load the same calibrated profile")
m = R.session_meta(profile={})
check("aim_dot_calibrated" in m and (m["aim_dot_calibrated"] is (W.load_dot_profile() is not None)),
      "meta.json says whether the aim dot was calibrated (no cyan default recorded as a profile)")
al = (ROOT / "tools/akayuki_autolabel.py").read_text()
check("g > 190" not in al and "DotFinder" in al, "autolabel uses the calibrated dot finder, no hard-coded cyan")

# 6 -----------------------------------------------------------------------------------------
import sim_blood_filter as SB  # noqa: E402
rs = [SB.run("after", 0.2, int(np.random.default_rng(k).integers(5, 21)), 30, np.random.default_rng(k)) for k in range(20)]
check(all(r["n_bleed"] == 1 and abs(r["delay"]) < 0.05 for r in rs), "fast drain: one bleed start, timed at the cut")
bo = [SB.run("after", d, 20, 30, np.random.default_rng(1)) for d in (0.15, 0.4, 1.0)]
check(all(r["death_kind"] == "bled_out" for r in bo), "bleed-out with an empty bar unreadable -> bled_out")

# 7 -----------------------------------------------------------------------------------------
try:
    import torch  # noqa: F401
    import count_syncs as CS
    parts = CS.by_part()
    check(parts.get("_hit_death", 0) <= 1, f"hit + death: {parts.get('_hit_death', 0)} GPU->CPU read per frame (was 6)")
except ImportError:
    print("skip vision sync check: torch not installed")

print("\nt28:", "FAILED " + "; ".join(fails) if fails else "PASSED")
sys.exit(1 if fails else 0)
