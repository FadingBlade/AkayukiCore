#!/usr/bin/env python3
"""Test 38: the still-guard sword hint (11 Dec 2026). No game, no GPU, no model files.

- An enemy name tag in front with no sword near it (tag_bare) gives the still-guard tip.
- Older sessions without tag columns (tags_known 0) don't: "unknown" is not "sheathed".
- A sword-model suggestion, or a fast enemy swing, still takes priority over the tip.
- The status reader in bench/parry_theory/stagger_check.py uses the vision's own box, threshold and margin.
- The coach sends no input: akayuki_coach has no input sender.
"""
import os
import pathlib
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import akayuki_coach as C  # noqa: E402
import akayuki_vision as V  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def session(duel=None):
    s = C.Session.__new__(C.Session)          # sword_line only needs these attributes
    s.duel_adv, s.duel_ok = duel, duel is not None
    return s


def row(**kw):
    r = np.zeros(V.VIS_DIM, np.float32)
    for k, v in kw.items():
        r[V.VI[k]] = v
    return r


C.VIS = V
line = session().sword_line(row(tags_known=1, tag_bare=1))
check("sheathed enemy in front -> still-guard tip", C.STILL_GUARD_TIP in line, line)
check("no tag columns (old session) -> no tip", session().sword_line(row(tags_known=0, tag_bare=1)) == "")
check("enemy tag with a sword near it -> no tip", session().sword_line(row(tags_known=1, tag_bare=0)) == "")
fast = session().sword_line(row(tags_known=1, tag_bare=1, en_seen=1, en_turn_peak=8))
check("fast enemy swing takes priority", "meet their blade" in fast and C.STILL_GUARD_TIP not in fast, fast)
adv = {"best": "dash left", "p_impact": 0.4, "p_parry": 0.0, "p_hit": 0.1, "parry_learned": False}
d = session(adv).sword_line(row(tags_known=1, tag_bare=1))
check("sword-model advice takes priority", "dash left" in d and C.STILL_GUARD_TIP not in d, d)
check("the tip is worded as a try, not a rule", C.STILL_GUARD_TIP.startswith("enemy in front") and "try" in C.STILL_GUARD_TIP)

src = (ROOT / "bench" / "parry_theory" / "stagger_check.py").read_text(encoding="utf-8")
check("stagger_check reads status with the vision's own box and thresholds",
      all(k in src for k in ("V.STATUS_BOX", "V.STATUS_THR", "V.STATUS_MARGIN", "V.STATUS_NAMES")))
coach_src = (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8")
check("coach sends no input (no SendInput / pydirectinput / keyboard controller)",
      not any(k in coach_src for k in ("SendInput", "pydirectinput", "keyboard.Controller", "mouse.Controller")))

print(f"\nt38 still guard: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
