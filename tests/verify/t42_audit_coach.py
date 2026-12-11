#!/usr/bin/env python3
"""Test 42 (code audit 11 Dec 2026, reports/code_audit_20261211.md): coach logic fixes.

C1  Live advice (NEXT/WRONG best move, rule tips, threat radar / sword line) is practice-only: off unless
    the practice switch (--overlay) is on. The "collecting data" status line is not advice and stays.
C2  session_stats: a manual F8 GOOD mark counts +0.5 reward (it counted -0.5), F9 BAD -0.5.
C3  rule_findings: hits taken are not counted as deaths when a session has no death screen.
C4  retrain's held-out split: no training target reaches into the held-out tail (gap >= RET_TICKS).
C5  an unreadable coach model is never trained over (and the old file is backed up before a retrain
    replaces it, see the coach's _backup_model).
C8/C9 advice_log.json and model saves go through a temporary file (fsync'd) and a rename.
No GPU, no game, no model files touched (temporary folders only).
"""
import json
import os
import pathlib
import sys
import tempfile

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_coach as C  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def section(name, fn):
    global fails
    try:
        fn()
    except Exception as e:  # noqa: BLE001  (a crash in one section is that section's failure)
        fails += 1
        print(f"FAIL {name} crashed: {type(e).__name__}: {e}")


# C1 -------------------------------------------------------------------------------------------
def _s1():
    global fails
    def fake_session(live_help, net=True):
        s = object.__new__(C.Session)
        s.live_help = live_help
        s.net = object() if net else None
        s.events, s.counts = [(30, -1, "took a hit")] * 3, {"good": 0, "bad": 3}
        s._advise = lambda *a, **k: a[3]("NEXT: dash left")
        s.sword_line = lambda v: "SWORD: enemies locked on from: behind-left (close)"
        return s


    acts = [np.zeros(C.K, np.float32) for _ in range(60)]
    vision = [np.zeros(C.VIS.VIS_DIM if C.VIS else 1, np.float32) for _ in range(60)]
    for live in (False, True):
        out = []
        fake_session(live).live_advice(acts, acts, list(range(60)), out.append, 0, vision)
        advice = [t for t in out if t.startswith(("NEXT", "RULE", "SWORD"))]
        if live:
            check("C1 practice switch on: live advice is posted", len(advice) >= 2, str(out))
        else:
            check("C1 practice switch off: no live advice", advice == [], str(out))
    out = []
    fake_session(False, net=False).live_advice(acts, acts, list(range(60)), out.append, 0, vision)
    check("C1 the 'collecting data' status still shows with the switch off",
          any(t.startswith("[collecting data") for t in out), str(out))
    check("C1 a new Session starts with live help off", "self.live_help = False" in
          (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8"))


section('C1', _s1)

# C2 -------------------------------------------------------------------------------------------
def _s2():
    global fails
    a = np.zeros((240, C.K), np.float32)
    good = C.session_stats(a, [(100, "manual good")], 1.0)["reward_per_min"]
    bad = C.session_stats(a, [(100, "manual bad")], 1.0)["reward_per_min"]
    check("C2 a manual GOOD mark is +0.5 reward per minute", abs(good - 0.5) < 1e-6, f"got {good}")
    check("C2 a manual BAD mark is -0.5 reward per minute", abs(bad + 0.5) < 1e-6, f"got {bad}")
    kill = C.session_stats(a, [(100, "landed: kill")], 1.0)["reward_per_min"]
    check("C2 other kinds unchanged (kill = +1.0)", abs(kill - 1.0) < 1e-6, f"got {kill}")


section('C2', _s2)

# C3 -------------------------------------------------------------------------------------------
def _s3():
    global fails
    a = np.zeros((400, C.K), np.float32)
    a[:, C.KEYS.index("w")] = 1
    ev = [(50, -1, "took a hit"), (150, -1, "took a hit"), (250, -1, "took a hit")]
    txt = " ".join(C.rule_findings(a, ev, vision=None))
    check("C3 hits taken are not called deaths", "death" not in txt or "0 death" in txt, txt[:200])
    ev2 = ev + [(300, -1, "manual")]
    txt2 = " ".join(C.rule_findings(a, ev2, vision=None))
    check("C3 old sessions: a manual BAD mark still stands in for a death", "1 death" in txt2, txt2[:200])


section('C3', _s3)

# C4 -------------------------------------------------------------------------------------------
def _s4():
    global fails
    bounds = [1200, 800]
    tr, va = C.holdout_masks(bounds)
    o, leak = 0, 0
    for L in bounds:
        va_ix = np.nonzero(va[o:o + L])[0]
        tr_ix = np.nonzero(tr[o:o + L])[0]
        if len(va_ix):
            # a training target at i covers rewards i .. i + RET_TICKS - 1 and labels from i + HTICKS;
            # the model also sees the next frame (i + 1)
            reach = max(C.RET_TICKS - 1, C.HTICKS, 1)
            leak += int((tr_ix + reach >= va_ix.min()).sum())
        o += L
    check("C4 no training target reaches the held-out tail", leak == 0, f"{leak} leaking ticks")
    check("C4 held-out is still the last 10% of each session", int(va.sum()) == (1200 - 1080) + (800 - 720))


section('C4', _s4)

# C5 -------------------------------------------------------------------------------------------
def _s5():
    global fails
    with tempfile.TemporaryDirectory() as td:
        bad_model = pathlib.Path(td) / "model.pt"
        bad_model.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
        old_path = C.MODEL_PATH
        C.MODEL_PATH = bad_model
        try:
            s = object.__new__(C.Session)
            s.laptop, s.device, s.net = False, "cpu", None
            msgs = []
            C.print = lambda *x, **k: msgs.append(" ".join(map(str, x)))
            try:
                s.load_model()
            finally:
                del C.print
            check("C5 an unreadable model is reported, not silently dropped", any("model.pt" in m for m in msgs), str(msgs))
            check("C5 an unreadable model blocks retraining over it", getattr(s, "model_unreadable", None) is not None)
            posted = []
            s.retrain(posted.append)
            check("C5 retrain refuses and says why", any("not retrain" in p.lower() or "won't retrain" in p.lower()
                                                         for p in posted), str(posted))
            check("C5 the unreadable file is left as it was", bad_model.read_bytes().startswith(b"version https://git-lfs"))
        finally:
            C.MODEL_PATH = old_path


section('C5', _s5)

# C8 / C9 ----------------------------------------------------------------------------------------
def _s6():
    global fails
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "x.pt"
        import torch
        C._atomic_save({"a": torch.zeros(2)}, p)
        check("C9 _atomic_save leaves no .saving file", p.exists() and not pathlib.Path(f"{p}.saving").exists())
    src = (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8")
    check("C9 _atomic_save fsyncs before the rename", "os.fsync" in src.split("def _atomic_save", 1)[1].split("\ndef ", 1)[0])
    with tempfile.TemporaryDirectory() as td:
        log = pathlib.Path(td) / "advice_log.json"
        old = C.ADVICE_LOG if hasattr(C, "ADVICE_LOG") else None
        if old is None:
            check("C8 advice log path is a module setting", False)
        else:
            C.ADVICE_LOG = log
            try:
                C._save_advice({"sessions": [1]})
                check("C8 advice log written", json.loads(log.read_text())["sessions"] == [1])
                log.write_text("{broken")
                msgs = []
                C.print = lambda *x, **k: msgs.append(" ".join(map(str, x)))
                try:
                    got = C._load_advice()
                finally:
                    del C.print
                check("C8 a broken advice log is reported and kept aside, not silently replaced",
                      any("advice" in m.lower() for m in msgs) and any(log.parent.glob("advice_log*.bad*")), str(msgs))
            finally:
                C.ADVICE_LOG = old


section('C8 / C9', _s6)


print(f"\nt42 coach logic: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
