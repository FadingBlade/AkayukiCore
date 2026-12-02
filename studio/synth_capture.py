#!/usr/bin/env python3
"""Capture the Roblox Studio recreation and keep only frames whose label barcode decodes (design 13.5,
Prompt 9). Runs on Python 3.13 (.venv-live) and 3.15 (.venv-lab); live capture needs Windows + DXcam.

Three modes:
  --locate        Studio in Play mode with workspace attribute SynthTestPattern = true. Grabs the whole
                  screen, finds the barcode, checks the fixed known label decodes exactly (13.7 check 1:
                  barcode round trip) over --locate-frames grabs, and saves where the 3D viewport is
                  to data/synth/capture.json.
  (default)       capture: Studio in Play mode, SynthTestPattern off. Saves frames + labels to a new
                  run folder data/synth/<date>_<n>/ until --target frames or Ctrl+C.
  --from-images   decode screenshots you saved yourself (PNG/JPG, whole viewport) into a run folder,
                  same output. Also what the self-test (tests/verify/t22_synth_pipeline.py) uses.

Run folder:
  raw/<clip>_<frame>.jpg   the viewport, barcode overwritten with noise (no model can learn from it)
  labels.jsonl             one decoded label per saved image (+ "img"), pixel coordinates of the image
  meta.json                capture settings, counts, CRC rejection rate, fixed settings (CLAUDE.md)
synth_dataset.py turns a run into the YOLO pose layout of pose/ (data/synth/<run>/yolo/).

A frame number is saved once: dropped or repeated frames can never pair an image with the wrong labels.
The all-black barcode SynthDriver draws on the frame a new clip is spawned is counted as a clip switch,
not as a CRC rejection. The 13.7 target: CRC rejections under 1% of decoded frames.

    python studio/synth_capture.py --locate
    python studio/synth_capture.py --target 50000
    python studio/synth_capture.py --from-images D:/shots --run test_shots
"""
import argparse
import json
import os
import pathlib
import platform
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import framecode as F  # noqa: E402

SYNTH = ROOT / "data" / "synth"
CAPTURE_JSON = SYNTH / "capture.json"
TOL = 30            # a barcode pixel is within this of a level on every channel


def find_codes(bgr, limit=50):
    """top-left (x, y) of windows that look like a barcode, best first: every pixel near one of the 4
    levels, flat inside each 6 px square and changing between squares (vectorised: a whole screen
    grab takes well under a second)"""
    img = bgr.astype(np.int16)
    H, W = img.shape[:2]
    h, w = F.CODE_H, F.CODE_W
    if H < h or W < w:
        return []
    near = np.ones((H, W), bool)
    for c in range(3):
        near &= np.abs(img[..., c, None] - F.LEVELS[None, None, :]).min(-1) <= TOL

    def box_sum(a, bh, bw):                  # sums of every bh x bw window (top-left index)
        ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.int64)
        ii[1:, 1:] = a.cumsum(0).cumsum(1)
        return ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
    full = box_sum(near.astype(np.int32), h, w) >= 0.97 * h * w      # (H-h+1, W-w+1); allows noise
    E = np.zeros((H, W), np.int32)
    E[:, :-1] = np.abs(np.diff(img, axis=1)).sum(2)                   # change to the next pixel
    xs = np.arange(W)
    total = box_sum(E, h, w - 1)[:, :W - w + 1]                       # columns x0 .. x0+286
    bnd = np.zeros_like(total)
    for r in range(SQ_PHASES):
        Er = np.where((xs % 6) == (r + 5) % 6, E, 0)
        br = box_sum(Er, h, w - 1)[:, :W - w + 1]
        sel = (np.arange(W - w + 1) % 6) == r
        bnd[:, sel] = br[:, sel]
    nb = (F.COLS - 1) * h                                             # boundary pixels in a window
    ni = (w - 1 - (F.COLS - 1)) * h
    inside, edge = (total - bnd) / ni, bnd / nb
    ok = full & (edge > 2 * inside + 20)
    ys, xs0 = np.nonzero(ok)
    order = np.argsort(-(edge[ys, xs0] - 4 * inside[ys, xs0]))[:limit]
    return [(int(xs0[i]), int(ys[i])) for i in order]


SQ_PHASES = 6


def locate_in(bgr):
    """-> (label, (x, y)) of a decodable barcode in a whole-screen grab, or (None, None)"""
    for x, y in find_codes(bgr):
        lbl = F.decode(bgr[y:y + F.CODE_H, x:x + F.CODE_W])
        if lbl is not None:
            return lbl, (x, y)
    return None, None


def is_switch(code):
    """the all-black barcode SynthDriver shows on the frame a new clip is spawned"""
    return code.shape[0] >= F.CODE_H and float(code[:F.CODE_H, :F.CODE_W].max()) < 40


def new_run(name=None):
    SYNTH.mkdir(parents=True, exist_ok=True)
    if name:
        d = SYNTH / name
        if d.exists():
            sys.exit(f"{d} exists already: pick another --run name (nothing is overwritten)")
    else:
        stamp, k = time.strftime("%Y%m%d"), 1
        while (SYNTH / f"{stamp}_{k}").exists():
            k += 1
        d = SYNTH / f"{stamp}_{k}"
    (d / "raw").mkdir(parents=True)
    return d


class Writer:
    """dedupe by (clip, frame), noise over the barcode, save jpg + label line, count everything"""

    def __init__(self, run, code_xy, source, settings):
        import cv2
        self.cv2, self.run, self.code_xy = cv2, run, code_xy
        self.rng = np.random.default_rng(0)
        self.seen = set()
        self.n = {"grabbed": 0, "saved": 0, "repeated": 0, "crc_rejected": 0, "clip_switch": 0,
                  "test_pattern": 0}
        self.meta = {"made": time.strftime("%Y-%m-%d %H:%M"), "source": source, "code_xy": code_xy,
                     "barcode_version": F.VERSION, "settings": settings, "counts": self.n,
                     "env": {"python": platform.python_version(), "numpy": np.__version__,
                             "opencv": cv2.__version__}}
        self.labels = open(run / "labels.jsonl", "a", encoding="utf-8")

    def add(self, frame):
        self.n["grabbed"] += 1
        x, y = self.code_xy
        code = frame[y:y + F.CODE_H, x:x + F.CODE_W]
        lbl = F.decode(code)
        if lbl is None:
            self.n["clip_switch" if is_switch(code) else "crc_rejected"] += 1
            return None
        if lbl["clip"] == F.TEST_CLIP:
            self.n["test_pattern"] += 1
            return None
        key = (lbl["clip"], lbl["frame"])
        if key in self.seen:
            self.n["repeated"] += 1
            return None
        self.seen.add(key)
        f = frame.copy()
        f[y:y + F.CODE_H, x:x + F.CODE_W] = self.rng.integers(0, 256, (F.CODE_H, F.CODE_W, 3), dtype=np.uint8)
        name = f"{lbl['clip']:05d}_{lbl['frame']:07d}.jpg"
        self.cv2.imwrite(str(self.run / "raw" / name), f, [self.cv2.IMWRITE_JPEG_QUALITY, 92])
        rec = F.to_json(lbl)
        rec["img"] = name
        rec["wh"] = [int(f.shape[1]), int(f.shape[0])]
        self.labels.write(json.dumps(rec) + "\n")
        self.n["saved"] += 1
        return lbl

    def close(self):
        self.labels.close()
        decoded = self.n["saved"] + self.n["repeated"] + self.n["crc_rejected"]
        rate = self.n["crc_rejected"] / decoded if decoded else 0.0
        self.meta["crc_rejection_rate"] = round(rate, 5)
        self.meta["crc_check_13_7"] = "pass (< 1%)" if rate < 0.01 else "FAIL (>= 1%): see studio/CHECKLIST.md"
        (self.run / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")
        return rate


def fixed_settings():
    return {"windows_display_scaling": "100% (required, design 13.1)", "studio_fps_cap": 60,
            "studio_window": "maximised, capture = 3D viewport only",
            "note": "synthetic Studio frames: no game version / control mode; aim dot and HUD absent"}


def grab_dxcam(region=None):
    import dxcam
    cam = dxcam.create(output_color="BGR")
    if cam is None:
        sys.exit("DXcam found no output (is the Studio window on the main monitor?)")
    return cam


def locate(a):
    cam = grab_dxcam()
    ok = bad = 0
    found = None
    t_end = time.time() + 30
    while ok + bad < a.locate_frames and time.time() < t_end:
        f = cam.grab()
        if f is None:
            time.sleep(0.01)
            continue
        lbl, xy = locate_in(f)
        if lbl is None:
            bad += 1
            continue
        if not F.is_test_pattern(lbl):
            sys.exit("found a barcode, but not the test pattern: set workspace attribute SynthTestPattern = true")
        ok += 1
        found = (lbl, xy, f.shape)
    del cam
    if not found:
        sys.exit("no barcode found on screen: is Studio in Play mode, the viewport visible, display scaling 100%?")
    lbl, (bx, by), shape = found
    vw, vh, cx, cy = lbl["me"]["box"]
    region = [bx - cx, by - cy, bx - cx + vw, by - cy + vh]
    if region[0] < 0 or region[1] < 0 or region[2] > shape[1] or region[3] > shape[0]:
        sys.exit(f"viewport {region} is not inside the screen {shape[1]}x{shape[0]}: display scaling not 100%?")
    doc = {"region": region, "code_xy": [cx, cy], "viewport": [vw, vh], "screen": [shape[1], shape[0]],
           "made": time.strftime("%Y-%m-%d %H:%M"),
           "round_trip": {"grabs": ok + bad, "exact": ok, "not_found": bad}}
    SYNTH.mkdir(parents=True, exist_ok=True)
    CAPTURE_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"barcode round trip (13.7 check 1): {ok} of {ok + bad} grabs decoded to the known label exactly")
    print(f"viewport on screen: {region} ({vw}x{vh}), barcode at {cx},{cy} in it -> {CAPTURE_JSON}")
    return 0 if bad == 0 else 1


def capture(a):
    if not CAPTURE_JSON.exists():
        sys.exit(f"{CAPTURE_JSON} missing: run --locate first (Studio in Play mode, SynthTestPattern on)")
    cfg = json.loads(CAPTURE_JSON.read_text(encoding="utf-8"))
    import dxcam
    run = new_run(a.run)
    w = Writer(run, tuple(cfg["code_xy"]), f"dxcam region {cfg['region']}", fixed_settings())
    cam = dxcam.create(output_color="BGR")
    cam.start(region=tuple(cfg["region"]), target_fps=a.fps)
    t0, last = time.time(), 0
    print(f"capturing to {run} (Ctrl+C stops)")
    try:
        while w.n["saved"] < a.target:
            f = cam.get_latest_frame()
            if f is None:
                continue
            w.add(f)
            if time.time() - last > 5:
                last = time.time()
                print(f"  saved {w.n['saved']}, CRC rejected {w.n['crc_rejected']}, "
                      f"clip switches {w.n['clip_switch']}, repeats {w.n['repeated']}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        w.meta["seconds"] = round(time.time() - t0, 1)
        rate = w.close()
    print(f"saved {w.n['saved']} frames to {run}; CRC rejected {w.n['crc_rejected']} ({rate:.2%}); "
          f"clip switches {w.n['clip_switch']}; test-pattern frames {w.n['test_pattern']}")
    return 0


def from_images(a):
    import cv2
    src = pathlib.Path(a.from_images)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    if not files:
        sys.exit(f"no images in {src}")
    code_xy = None
    if CAPTURE_JSON.exists() and not a.search:
        code_xy = tuple(json.loads(CAPTURE_JSON.read_text(encoding="utf-8"))["code_xy"])
    run = new_run(a.run)
    w = None
    for p in files:
        f = cv2.imread(str(p))
        if f is None:
            continue
        xy = code_xy
        if xy is None:
            _, xy = locate_in(f)
            if xy is None:                       # not even findable: corner as in SynthDriver (BL)
                xy = (0, f.shape[0] - F.CODE_H)
        if w is None:
            w = Writer(run, xy, f"images from {src}", fixed_settings())
        w.code_xy = xy
        w.add(f)
    rate = w.close()
    print(f"{len(files)} images -> {w.n['saved']} saved to {run}; CRC rejected {w.n['crc_rejected']} "
          f"({rate:.2%}), clip switches {w.n['clip_switch']}, repeats {w.n['repeated']}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locate", action="store_true")
    ap.add_argument("--locate-frames", type=int, default=60)
    ap.add_argument("--from-images", metavar="DIR")
    ap.add_argument("--search", action="store_true", help="--from-images: find the barcode in every image")
    ap.add_argument("--run", help="run folder name under data/synth (default <date>_<n>)")
    ap.add_argument("--target", type=int, default=50_000)
    ap.add_argument("--fps", type=int, default=60)
    a = ap.parse_args()
    if a.locate:
        return locate(a)
    if a.from_images:
        return from_images(a)
    if os.name != "nt":
        sys.exit("live capture needs Windows (DXcam)")
    return capture(a)


if __name__ == "__main__":
    raise SystemExit(main())
