#!/usr/bin/env python3
"""Test 47 (code audit 11 Dec 2026, reports/code_audit_20261211.md): anticipation data and the stagger check.

X-M1 a held-out session given as a relative path (--heldout data/sessions/x) is left out of training.
X-M2 a clip with a missing JPEG: the cached frames line up with the label rows (no extra rows at the end).
X-M3 two sessions joined: swing 0 of each stays two swings (the miss verdict is per swing).
X-M5 the stagger check measures onset and length in real seconds (the recorder's times.npy), not frames / 30.
Writes only to a temporary folder. Needs OpenCV.
"""
import os
import pathlib
import shutil
import sys
import tempfile

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT / "tools"), str(ROOT / "bench" / "parry_theory"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def section(name, fn):
    global fails
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"FAIL {name} crashed: {type(e).__name__}: {e}")


TMP = pathlib.Path(tempfile.mkdtemp(prefix="t47_"))


def x_m1():
    from anticip import train as T
    from anticip.common import SESSIONS
    tr = [SESSIONS / "20261212_1", SESSIONS / "20261212_2"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        kept = T.drop_heldout(tr, [pathlib.Path("data/sessions/20261212_2")])
    finally:
        os.chdir(cwd)
    check("X-M1 a relative --heldout path is left out of training", [s.name for s in kept] == ["20261212_1"],
          [s.name for s in kept])


def x_m2_m3():
    import cv2
    from anticip import dataset as D
    from anticip.common import PATH_STEPS
    D.CACHE = TMP / "cache"

    def make(name, n=20, missing=()):
        s = TMP / name
        s.mkdir()
        t = np.arange(n) * 33
        np.savez(s / "states.npz", t_ms=t, key_names=np.array(["w"]), keys=np.zeros((n, 1), np.uint8),
                 vis=np.zeros((n, 2), np.float32), vis_cols=np.array(["a", "b"]))
        sw = np.zeros(n, bool)
        sw[5:10] = True
        np.savez(s / "labels.npz", t_ms=t, swing=sw, zone=np.where(sw, 2, 0).astype(np.int8),
                 tti_s=np.where(sw, 0.1, np.nan).astype(np.float32), miss=np.zeros(n, bool), mask=sw,
                 attack=sw, path=np.zeros((n, PATH_STEPS, 2), np.float32))
        jp = {}
        for r in range(n):
            if r not in missing:            # pixel value = row * 10 (+7 in session B): alignment is visible
                img = np.full((96, 96, 3), (r * 10 + (7 if name == "sB" else 0)) % 256, np.uint8)
                jp[r] = cv2.imencode(".png", img)[1].tobytes()
        return s, [({"frames": list(range(n)), "boxes": [[0, 0, 430]] * n}, jp)]
    sa, ca = make("sA", missing=(3,))
    sb, cb = make("sB")
    clips = {sa.name: ca, sb.name: cb}
    D.read_clips = lambda s: clips[pathlib.Path(s).name]
    da = D.build_session(sa, post=lambda *_: None)
    db = D.build_session(sb, post=lambda *_: None)
    check("X-M2 frames and label rows have the same length", len(da["frames"]) == len(da["row"]),
          f"{len(da['frames'])} frames, {len(da['row'])} rows")
    d = D.concat([da, db])
    i0 = len(da["row"])
    px = int(np.asarray(d["frames"][i0])[0, 0, 0])
    check("X-M2 after concat, session B's first label row shows session B's first frame", px == 7, f"pixel {px}")
    ids = np.unique(d["swing_id"][d["swing_id"] >= 0])
    check("X-M3 one swing in each session = two swing ids after concat", len(ids) == 2, list(ids))
    check("X-M3 no-swing rows stay -1", int((d["swing_id"] == -1).sum()) ==
          int((da["swing_id"] == -1).sum() + (db["swing_id"] == -1).sum()))


def x_m5():
    import stagger_check as SC
    tt = np.r_[np.arange(0, 1.0, 1 / 30), 1.0 + np.arange(0, 2.0, 1 / 15)]   # 30/s, then frames dropped to 15/s
    f = 40                                                                   # a contact in the 15/s part
    f0, f1 = SC.window(tt, f, 0.5, 1.0)
    check("X-M5 the 1.0 s after-window covers 1.0 s of real time, not 30 frames",
          abs((tt[f1 - 1] - tt[f]) - 1.0) < 0.07, f"{tt[f1 - 1] - tt[f]:.2f} s")
    check("X-M5 a 15/s frame lasts 1/15 s", abs(SC.frame_len(tt, f) - 1 / 15) < 1e-6, f"{SC.frame_len(tt, f):.4f}")
    v = TMP / "clip.mp4"
    np.save(TMP / "clip.times.npy", tt + 100.0)
    t2 = SC.frame_times(v, 30.0)
    check("X-M5 frame times come from times.npy (from 0)", abs(t2[f] - tt[f]) < 1e-9, f"{t2[f]:.3f}")


for name, fn in (("X-M1", x_m1), ("X-M2/3", x_m2_m3), ("X-M5", x_m5)):
    section(name, fn)
shutil.rmtree(TMP, ignore_errors=True)
print(f"\nt47 anticipation data and stagger check: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
