#!/usr/bin/env python3
"""Test 40: the sparring bot never presses R, Z or M (CLAUDE.md hard rule), whatever --mask says.

R is the weapon wipe (an unstoppable animation that stuns you), Z unequips, M opens the menu. R is one of
the keys the bot's network learned, so the block has to hold even when the network asks for it.
Uses fake keyboard and mouse controllers: nothing is sent to the game. No GPU, no model files.
"""
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_agent as A  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


class FakeKeys:
    def __init__(self):
        self.log = []

    def press(self, k):
        self.log.append(("press", str(k).lower()))

    def release(self, k):
        self.log.append(("release", str(k).lower()))


def hands():
    h = A.Hands(dry=True)
    h.dry = False                                  # use the real press path, with fake controllers
    h.kb, h.ms = FakeKeys(), FakeKeys()
    return h


def pressed(h):
    return [k for a, k in h.kb.log + h.ms.log if a == "press"]


check("R, Z and M are in NEVER_PRESS", {"r", "z", "m"} <= A.NEVER_PRESS)
check("R is a learned key (so the network can ask for it)", "r" in A.KEYS)

# the network asks for every key at once, R included
h = hands()
h.set(np.ones(A.K, bool))
p = pressed(h)
check("set(): every key wanted -> R not pressed", "r" not in p, f"pressed {p}")
check("set(): the other keys are still pressed", {"w", "f", "key.shift", "button.left"} <= set(p))
check("set(): R not remembered as held", not h.down[A.KEYS.index("r")])
check("set(): R filtered out before the press step", h.refused == 0, f"refused {h.refused}")

# direct calls, upper and lower case
h = hands()
for k in ("r", "R", "z", "Z", "m", "M"):
    h._do(k, True)
    h.tap(k)
check("_do() and tap() refuse R, Z, M in any case", pressed(h) == [], f"pressed {pressed(h)}")
check("each refusal counted", h.refused == 12, f"refused {h.refused}")
h.tap("x")
check("tap() still works for allowed keys (X = calm draw)", pressed(h) == ["x"])

# releasing is always allowed (release_all goes through every key, R included)
h = hands()
h.release_all()
check("release_all() releases without pressing anything", pressed(h) == [])

# the play loop's mask: R blocked even with an empty --mask
mask = np.array([k not in set([]) and k not in A.NEVER_PRESS for k in A.KEYS])
check("empty --mask still masks R", not mask[A.KEYS.index("r")])
src = (ROOT / "tools" / "akayuki_agent.py").read_text(encoding="utf-8")
check("the play loop builds its mask with NEVER_PRESS",
      "k not in set(args.mask) and k not in NEVER_PRESS" in src)

# decide() with the play loop's mask never wants R, and exploring macros contain none of R, Z, M
args = type("Args", (), {"on_th": 0.5, "off_th": 0.3, "smooth": 0.0, "explore": 0.0})()
want, _ = A.decide(np.ones(A.K, np.float32), np.zeros(A.K, np.float32), np.zeros(A.K, bool), mask, args)
check("decide(): network sure of every key -> R not wanted", not want[A.KEYS.index("r")])
check("explore macros never include R, Z or M", not any(set(m) & A.NEVER_PRESS for m in A.MACROS))

print(f"\nt40 never press R/Z/M: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
