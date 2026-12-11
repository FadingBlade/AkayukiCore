#!/usr/bin/env python3
"""Test 41 (code audit 11 Dec 2026, reports/code_audit_20261211.md): sparring-bot input safety.

B1  --explore never presses a key that --mask masks.
B2  F10 releases every held key at once and blocks further presses, even if the play loop is stuck.
B3  Hands refuses any key outside the design-9 whitelist (W A S D Shift F E X Space Q, left/right click).
B4  The focus guard only accepts the game window itself (title exactly "Roblox"), and says no on errors.
B10 tap() releases its key even if the hold is interrupted, and release_all() releases X too.
Fake keyboard/mouse controllers: nothing is sent. No GPU, no model files.
"""
import os
import pathlib
import random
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
    def __init__(self, boom=False):
        self.log, self.boom = [], boom

    def press(self, k):
        self.log.append(("press", str(k).lower()))

    def release(self, k):
        self.log.append(("release", str(k).lower()))

    def move(self, *_):
        pass


def hands():
    h = A.Hands(dry=True)
    h.dry = False                                  # the real press path, with fake controllers
    h.kb, h.ms = FakeKeys(), FakeKeys()
    return h


def pressed(h):
    return [k for a, k in h.kb.log + h.ms.log if a == "press"]


def released(h):
    return [k for a, k in h.kb.log + h.ms.log if a == "release"]


# B1: explore + mask
masked = {"w", "shift", "mouse_left"}
mask = np.array([k not in masked and k not in A.NEVER_PRESS for k in A.KEYS])
args = type("Args", (), {"on_th": 0.5, "off_th": 0.3, "smooth": 0.0, "explore": 1.0})()
random.seed(0)
bad = 0
for _ in range(200):
    want, _ = A.decide(np.zeros(A.K, np.float32), np.zeros(A.K, np.float32), np.zeros(A.K, bool), mask, args)
    bad += bool((want & ~mask).any())
check("B1 explore never wants a --mask'ed key", bad == 0, f"{bad} of 200 ticks")

# B2: F10 halt
h = hands()
h.set(A.vec(["w", "shift", "mouse_left"]))
h.halt()
check("B2 halt() releases the held keys", {"w", "key.shift", "button.left"} <= set(released(h)), str(released(h)))
n = len(pressed(h))
h.set(A.vec(["w", "f"]))
h.tap("x")
check("B2 after halt() nothing more is pressed", len(pressed(h)) == n, str(pressed(h)[n:]))
check("B2 Hands listens for F10 itself (works while the loop hangs)", hasattr(A.Hands, "_on_key"))

# B3: whitelist
h = hands()
for k in ("t", "1", "g", "c", "tab", "k", "l", "h", "p", "esc"):
    h.tap(k)
    h._do(k, True)
check("B3 keys outside the whitelist are refused", pressed(h) == [], f"pressed {pressed(h)}")
for k in ("w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "mouse_left", "mouse_right"):
    h._do(k, True)
check("B3 every whitelisted key still works", len(pressed(h)) == 12, f"pressed {pressed(h)}")
check("B3 whitelist matches design 9", A.ALLOWED_KEYS == frozenset(
    {"w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "mouse_left", "mouse_right"}))
check("B3 whitelist and NEVER_PRESS don't overlap", not (A.ALLOWED_KEYS & A.NEVER_PRESS))

# B4: focus guard
check("B4 title rule: exact 'Roblox' only",
      A.is_game_title("Roblox") and not any(A.is_game_title(t) for t in (
          "Untitled Game - Roblox Studio", "Roblox - Google Chrome", "roblox_notes.txt - Notepad", "")))
if sys.platform == "win32":
    import ctypes
    real = ctypes.windll

    class Boom:
        def __getattr__(self, _):
            raise OSError("no user32")
    ctypes.windll = Boom()
    try:
        check("B4 focus guard says no when it can't read the window", A.roblox_in_front() is False)
    finally:
        ctypes.windll = real

# B10: tap() releases even when interrupted; release_all covers X
h = hands()
orig = A.time.sleep


def interrupted(_):
    raise KeyboardInterrupt
A.time.sleep = interrupted
try:
    try:
        h.tap("x")
    except KeyboardInterrupt:
        pass
finally:
    A.time.sleep = orig
check("B10 tap() releases X when the hold is interrupted", "x" in released(h), str(h.kb.log))
h = hands()
h.release_all()
check("B10 release_all() releases X too", "x" in released(h))
check("B10 release_all() presses nothing", pressed(h) == [])

print(f"\nt41 bot input safety: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
