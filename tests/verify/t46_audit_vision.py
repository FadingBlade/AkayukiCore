#!/usr/bin/env python3
"""Test 46 (code audit 11 Dec 2026, reports/code_audit_20261211.md): vision and screen capture.

V1 your blade's turn speed / tip speed are divided by the real time since the blade was last seen (one missed
   reading doubled them, a longer gap pushed a slow drift over SWING_TURN).
V2 when the screen grabber dies after some frames, the vision stops with its error, and latest() hands out
   no frame (the coach and the bot then grab the screen themselves) instead of a frozen picture.
V3 DXcam returning no frame doesn't spin a core: it waits, and after 2 s without frames falls back to mss.
V5 a Roblox window on another monitor (outside the DXcam monitor) is grabbed with mss, never as an empty crop.
V4 HDR capture: access lost (lock screen, UAC) and the re-open refused for a while doesn't end the capture; it
   comes back once the desktop is back (V6: at the new size if the display mode changed).
V8 your blade (live dojo minute, 11 Dec): a same-angle look-alike whose hilt jumps 0.4 for one reading is held
   off (it flickered in and out every reading), and a "blade" with its hilt where your hands can't be (ceiling
   beams, the menu panel) is not yours.
V7 raw mouse input: WM_INPUT is passed on to DefWindowProc (Microsoft's WM_INPUT docs: needed for cleanup).
No GPU, no screen capture (fake cameras and fake mss).
"""
import math
import os
import pathlib
import sys
import threading
import time

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_vision as V  # noqa: E402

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


def reading(angle):
    r = {"hit": 0.0, "death": 0.0, "feed": [], "threats": [], "names": [], "enemies": [], "status": None, "hud": None}
    r["own"] = None if angle is None else {"hilt": (0.5, 0.8), "tip": (0.5 + 0.2 * math.cos(angle),
                                                                      0.8 + 0.2 * math.sin(angle)),
                                           "angle": angle, "len": 0.2}
    return r


def v1():
    dt = 1 / 30
    tr = V.Tracker()
    for i in range(4):
        tr.feed(i * dt, reading(-1.6 + 4.5 * i * dt))
    seen = tr.current()["own_turn"]
    tr = V.Tracker()
    for i in range(4):
        tr.feed(i * dt, reading(None if i == 2 else -1.6 + 4.5 * i * dt))
    missed = tr.current()["own_turn"]
    check("V1 seen every reading: 4.5 rad/s", abs(seen - 4.5) < 0.05, f"{seen:.2f}")
    check("V1 one missed reading: still 4.5 rad/s (was 9.0)", abs(missed - 4.5) < 0.05, f"{missed:.2f}")
    peak = float(tr.snapshot()[V.VI["own_turn_peak"]])
    check("V1 ...so a slow turn is not a swing", peak < V.SWING_TURN, f"peak {peak:.2f}")


class FakeSource:
    """ScreenSource's wait_new / latest with a grabber that dies after 5 frames"""

    def __init__(self):
        self.cond, self.halt = threading.Condition(), threading.Event()
        self.seq, self.t, self.frame, self.rect, self.error = 0, 0.0, None, {"width": 64, "height": 36}, None
        self._alive = True

    wait_new = V.ScreenSource.wait_new
    latest = V.ScreenSource.latest

    def is_alive(self):
        return self._alive

    def run(self):
        for _ in range(5):
            with self.cond:
                self.frame = np.zeros((36, 64, 4), np.uint8)
                self.seq += 1
                self.t = time.perf_counter()
                self.cond.notify_all()
            time.sleep(0.03)
        self.error = RuntimeError("AcquireNextFrame: access lost")
        self._alive = False
        with self.cond:
            self.cond.notify_all()

    def stop(self):
        self.halt.set()


def v2():
    class Reader:
        _small = None

        def read(self, frame, bgra=None, t=None):
            return {"names": [], "death": 0.0}

    class Track:
        def __init__(self):
            self.ts, self.frame_row, self.latest = [], None, {}

        def feed(self, t, r):
            self.ts.append(t)
    src = FakeSource()
    vt = V.VisionTrack.__new__(V.VisionTrack)
    threading.Thread.__init__(vt, daemon=True)
    vt.timer, vt.hz, vt.video, vt.collect_dir, vt.own_source = None, 30, None, None, False
    vt.source, vt.halt, vt.reader, vt.track = src, threading.Event(), Reader(), Track()
    vt.recorder = vt.helper = vt.error = vt.rect = None
    vt.fps, vt._prev_arr, vt._prev_t = 0.0, None, None
    threading.Thread(target=src.run, daemon=True).start()
    vt.start()
    vt.join(3.0)
    vt.halt.set()
    check("V2 the vision stops with the grabber's error", vt.error is not None, repr(vt.error))
    check("V2 a frozen frame is not read again and again", len(vt.track.ts) <= 6, f"{len(vt.track.ts)} readings")
    check("V2 latest() gives no frame from a dead grabber", src.latest()[2] is None)


class FakeSct:
    def __init__(self, mons):
        self.monitors = mons
        self.grabs = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def grab(self, rect):
        self.grabs.append(dict(rect))

        class Shot:
            width, height = rect["width"], rect["height"]
            bgra = bytes(rect["width"] * rect["height"] * 4)
        return Shot()


def run_source(cam, rect_fn, mons, seconds):
    sct = FakeSct(mons)
    old = (V.MSS, V.roblox_rect, V.ScreenSource._open_dxcam)
    V.MSS = lambda: sct
    V.roblox_rect = rect_fn
    V.ScreenSource._open_dxcam = lambda self, s: (setattr(self, "backend", "dxcam-test"), cam)[1]
    try:
        src = V.ScreenSource(1)
        src.want = "auto"
        src.start()
        time.sleep(seconds)
        src.stop()
        src.join(3)
    finally:
        V.MSS, V.roblox_rect, V.ScreenSource._open_dxcam = old
    return src, sct


def v3():
    class NoneCam:
        calls = 0

        def get_latest_frame(self):
            NoneCam.calls += 1
            return None

        def stop(self):
            pass

        def release(self):
            pass
    mons = [{}, {"left": 0, "top": 0, "width": 320, "height": 200}]
    src, sct = run_source(NoneCam(), lambda: None, mons, 3.0)
    check("V3 no busy spin on a camera that returns nothing", NoneCam.calls < 5000, f"{NoneCam.calls} calls in 3 s")
    check("V3 falls back to mss after 2 s without frames", src.backend == "mss" and len(sct.grabs) > 0,
          f"backend {src.backend}, mss grabs {len(sct.grabs)}")


def v5():
    class Cam:
        def get_latest_frame(self):
            time.sleep(0.01)
            return np.zeros((200, 320, 4), np.uint8)

        def stop(self):
            pass

        def release(self):
            pass
    mons = [{}, {"left": 0, "top": 0, "width": 320, "height": 200}, {"left": 320, "top": 0, "width": 320, "height": 200}]
    other = {"left": 340, "top": 10, "width": 200, "height": 150}
    src, sct = run_source(Cam(), lambda: other, mons, 0.6)
    w = src.rect["width"] if src.rect else None
    check("V5 a window on another monitor is grabbed whole (mss), not as an empty crop",
          src.frame is not None and src.frame.shape[1] == 200 and w == 200,
          f"frame {None if src.frame is None else src.frame.shape}, rect width {w}")


def v4_v6():
    import akayuki_hdrcap as HC
    state = {"opens": 0, "lost": True}

    class FakeDup:
        def __init__(self, left, top):
            state["opens"] += 1
            if 1 < state["opens"] <= 3:            # secure desktop still up: DuplicateOutput1 refused twice
                raise HC.HdrError("E_ACCESSDENIED")
            big = state["opens"] > 3               # back at a new display size
            self.width, self.height, self.device_name = (16, 8, "D1") if big else (8, 4, "D1")

        def acquire(self, dst, timeout_ms=50):
            if state["opens"] == 1:
                raise HC.HdrError("AcquireNextFrame: 0x887A0026")      # DXGI_ERROR_ACCESS_LOST
            dst[:] = 1
            return True

        def release(self):
            pass

    class Conv:
        def buffer(self, h, w):
            self.b = np.zeros((h, w, 4), np.uint16)
            return self.b

        def __call__(self, raw=None):
            return self.b.astype(np.uint8)
    old = HC.Fp16Duplication
    HC.Fp16Duplication = FakeDup
    try:
        cam = HC.HdrCamera.__new__(HC.HdrCamera)
        cam.left = cam.top = 0
        cam.dup = FakeDup(0, 0)
        cam.conv = Conv()
        cam.buf = cam.conv.buffer(4, 8)
        cam.shape = (4, 8, 4)
        cam.last, cam.lock, cam.period, cam._due = None, threading.Lock(), 1 / 60, 0.0
        cam._white_t, cam.white = 1e18, 200.0
        got, err = [], None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3 and not (got and got[-1] is not None):
            try:
                got.append(cam.get_latest_frame())
            except Exception as e:  # noqa: BLE001
                err = e
                break
            time.sleep(0.05)
        check("V4 a refused re-open doesn't end the capture", err is None, repr(err))
        f = got[-1] if got else None
        check("V4 frames come back once the desktop is back", f is not None, f"{state['opens']} opens")
        check("V6 at the new display size", f is not None and f.shape[:2] == (8, 16),
              None if f is None else f.shape)
        cam.release()
        check("V4 a released camera stays closed", cam.get_latest_frame() is None and cam.dup is None)
    finally:
        HC.Fp16Duplication = old


def v7():
    src = (ROOT / "tools" / "akayuki_mouse_raw.py").read_text(encoding="utf-8")
    body = src.split("if msg == WM_INPUT:", 1)[1].split("self._proc = WNDPROC", 1)[0]
    check("V7 WM_INPUT goes on to DefWindowProc", "return 0" not in body and "DefWindowProcW" in body)


def v8():
    def own(hx, hy, ang=-1.0):
        r = reading(None)
        r["own"] = {"hilt": (hx, hy), "tip": (hx + 0.2 * math.cos(ang), hy + 0.2 * math.sin(ang)), "angle": ang, "len": 0.2}
        return r
    tr = V.Tracker()
    seq = [own(0.56, 0.56), own(0.56, 0.56), own(0.56, 0.95, -1.05), own(0.56, 0.56), own(0.56, 0.95, -1.05), own(0.56, 0.56)]
    got = []
    for i, r in enumerate(seq):
        tr.feed(i / 20, r)
        got.append(round(tr.current()["own"]["hilt"][1], 2))
    check("V8 one-reading hilt jumps (same angle) are held off", got == [0.56] * 6, got)
    tr = V.Tracker()
    tr.feed(0.0, own(0.26, 0.28))
    check("V8 a hilt up by the ceiling is not your blade", tr.current()["own"] is None)
    tr = V.Tracker()
    tr.feed(0.0, own(0.56, 0.56)); tr.feed(0.05, own(0.2, 0.7)); tr.feed(0.10, own(0.2, 0.7))
    check("V8 a real move seen twice is accepted", tr.current()["own"]["hilt"][0] == 0.2)


for name, fn in (("V8", v8), ("V1", v1), ("V2", v2), ("V3", v3), ("V5", v5), ("V4/V6", v4_v6), ("V7", v7)):
    section(name, fn)
print(f"\nt46 vision and capture: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
