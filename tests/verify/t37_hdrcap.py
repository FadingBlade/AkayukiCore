"""Test 37: HDR capture (tools/akayuki_hdrcap.py) and its place in the coach's screen capture.

1. the lookup table undoes what Windows HDR does to an SDR app: every 8-bit value, turned into
   scRGB the way Windows does (sRGB decode x SDR white / 80 nits, stored as a half float), comes
   back as the same 8-bit value, at SDR white levels 80-480 nits
2. negative / NaN / huge half floats don't crash and clip to 0 / 255
3. the converter gives BGRA with alpha 255, the same on the GPU and the CPU
4. the calibration file (assets/hdr_capture.json) is read, and a broken one falls back to gain 1, sRGB
5. the vision's capture tries the HDR camera first only when it's allowed (AKAYUKI_HDR_CAPTURE)
6. nothing here sends input
7. LIVE (only when Windows HDR is on here): a grab matches normal capture (ratio within 6%,
   90%+ of still pixels identical) and the coach's ScreenSource picks "dxcam-hdr"
"""
import json
import os
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_hdrcap as HC  # noqa: E402

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def srgb_decode(v):
    x = np.asarray(v, np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# 1. round trip
v = np.arange(256)
for white in (80, 160, 203, 240, 250, 320, 480):
    sc = (srgb_decode(v) * white / 80.0).astype(np.float16)
    back = HC.make_lut(white)[sc.view(np.uint16)]
    err = np.abs(back.astype(int) - v)
    check(err.max() == 0, f"SDR white {white} nits: all 256 values come back exactly (max error {err.max()})")

# 2. odd half floats
odd = np.array([-1.0, -0.0, np.nan, np.inf, 65504.0, 1e-7], np.float16)
got = HC.make_lut(240)[odd.view(np.uint16)]
check(list(got[:3]) == [0, 0, 0] and got[3] == 255 and got[4] == 255 and got[5] == 0,
      f"negative / NaN -> 0, inf / huge -> 255, tiny -> 0 ({list(got)})")

# 3. converter
rng = np.random.default_rng(1)
H, W = 90, 160
vals = rng.integers(0, 256, (H, W, 3))
rgba = np.concatenate([(srgb_decode(vals) * 3.0).astype(np.float16), np.ones((H, W, 1), np.float16)], 2)
want = np.dstack([vals[..., 2], vals[..., 1], vals[..., 0], np.full((H, W), 255)]).astype(np.uint8)
outs = {}
for dev in ("cpu", None):
    c = HC.Converter(HC.make_lut(240), dev)
    if dev is None and c.device == "cpu":
        print("SKIP GPU converter (no CUDA here)")
        continue
    buf = c.buffer(H, W)
    buf[...] = rgba.view(np.uint16)
    outs[c.device] = c()
    check(np.array_equal(outs[c.device], want), f"{c.device} converter: BGRA, alpha 255, exact")
if len(outs) == 2:
    check(np.array_equal(outs["cpu"], outs["cuda"]), "GPU and CPU converters agree")

# 4. calibration file
real = HC.CALIB
tmp = ROOT / "tests" / "verify" / "_t37_calib.json"
try:
    tmp.write_text(json.dumps({"gain": 1.02, "curve": "gamma22"}), encoding="utf-8")
    HC.CALIB = tmp
    check(HC.load_calibration() == {"gain": 1.02, "curve": "gamma22"}, "calibration file is read")
    tmp.write_text("{broken", encoding="utf-8")
    check(HC.load_calibration() == {"gain": 1.0, "curve": "srgb"}, "a broken calibration falls back to gain 1, sRGB")
finally:
    HC.CALIB = real
    tmp.unlink(missing_ok=True)
if real.exists():
    cal = json.loads(real.read_text(encoding="utf-8"))
    check(cal.get("curve") in HC.CURVES and 0.8 < cal.get("gain", 0) < 1.25,
          f"assets/hdr_capture.json: curve {cal.get('curve')}, gain {cal.get('gain')}")

# 5. vision wiring
vis = (ROOT / "tools" / "akayuki_vision.py").read_text(encoding="utf-8")
i_hdr, i_dxgi = vis.find("HC.HdrCamera("), vis.find('for kind in ("dxgi", "winrt")')
check(0 < i_hdr < i_dxgi and "if HDR_CAPTURE:" in vis[:i_hdr] and '"dxcam-hdr"' in vis,
      "ScreenSource tries the HDR camera before DXGI / WinRT, behind HDR_CAPTURE")
check('"AKAYUKI_HDR_CAPTURE"' in vis, "AKAYUKI_HDR_CAPTURE can turn it off")

# 6. no input
src = (ROOT / "tools" / "akayuki_hdrcap.py").read_text(encoding="utf-8")
check(not re.search(r"SendInput|keybd_event|mouse_event|pynput|pyautogui|pydirectinput", src), "sends no input")

# 7. live
d = HC.displays() if sys.platform == "win32" else {}
if not any(x.get("hdr") for x in d.values()):
    print("SKIP live checks: Windows HDR is off here")
else:
    r = HC.check()
    check(abs(r["ratio"] - 1) <= 0.06 and r["exact"] >= 0.90 and r["clipped_extra"] < 0.02,
          f"live: HDR grab vs normal capture ratio {r['ratio']:.3f}, {r['exact'] * 100:.1f}% identical, "
          f"mean error {r['mean_abs']:.2f} (SDR white {r['white_nits']:.0f} nits, {r['converter']})")
    import akayuki_vision as V
    os.environ.pop("AKAYUKI_HDR_CAPTURE", None)
    V.HDR_CAPTURE = True
    s = V.ScreenSource(1)
    s.start()
    t0 = time.time()
    while s.backend == "starting" and time.time() - t0 < 15:
        time.sleep(0.1)
    time.sleep(1.0)
    seq = s.seq
    s.stop()
    s.join(3)
    check(s.backend == "dxcam-hdr" and seq > 10, f"live: ScreenSource uses {s.backend} ({seq} frames in ~1 s; {s.note})")

print(f"\nt37 HDR capture: {'PASS' if not fails else 'FAIL'} ({len(fails)} failed)")
sys.exit(1 if fails else 0)
