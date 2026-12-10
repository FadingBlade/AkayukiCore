"""YOLO sword finder (tools/akayuki_swordyolo.py) and the vision's sword-finder switch.

    .venv-live\\Scripts\\python tests\\verify\\t36_swordyolo.py      (TensorRT engine checks too)
    .venv-lab\\Scripts\\python  tests\\verify\\t36_swordyolo.py      (PyTorch backend checks too)

No game. Checks: the letterbox and the output decoding (640-input pixels -> fractions of the working
image, thresholds, your blade = the surest my_sword, enemies best first, length as a share of the
width); the model folder and its metrics; the detector has every attribute the vision uses; the
vision picks YOLO by default, falls back to BladeNet when YOLO can't load, and skips it on the CPU;
with a GPU: the backend this env has (engine in live, PyTorch in lab) finds blades on a held-out frame.
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_swordyolo as Y  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


# letterbox: a 640x360 working image sits in the middle of 640x640, unscaled
img = torch.zeros(3, 360, 640)
img[:, 0, 0] = 255.0
x, place = Y.letterbox_t(img)
check(tuple(x.shape) == (1, 3, 640, 640) and place == (0, 140, 640, 360), f"letterbox 640x360 -> {place}")
check(abs(float(x[0, 0, 0, 0]) - Y.PAD) < 1e-6 and float(x[0, 0, 140, 0]) == 1.0, "grey bars, image at row 140")
x2, place2 = Y.letterbox_t(torch.zeros(3, 540, 960))
check(place2 == (0, 140, 640, 360), f"960x540 is shrunk to 640x360 first {place2}")

# decode: rows x1 y1 x2 y2 score class hx hy hv tx ty tv in 640-input pixels
rows = np.array([
    [0, 0, 1, 1, 0.9, 1, 320, 320, 1, 384, 320, 1],     # enemy: hilt at the centre, tip 64 px right
    [0, 0, 1, 1, 0.7, 1, 0, 140, 1, 0, 500, 1],          # enemy, weaker: from the top-left down the whole height
    [0, 0, 1, 1, 0.4, 1, 10, 150, 1, 20, 160, 1],        # enemy below the threshold
    [0, 0, 1, 1, 0.3, 0, 100, 400, 1, 200, 300, 1],      # my_sword, weak
    [0, 0, 1, 1, 0.8, 0, 300, 480, 1, 330, 400, 1],      # my_sword, sure
], np.float32)
en, own = Y.decode(rows, (0, 140, 640, 360), thr=0.5, own_thr=0.25, min_len=0.0)
check(len(en) == 2 and en[0]["conf"] == np.float32(0.9) and en[0]["conf"] > en[1]["conf"], "2 enemies above 0.5, best first")
check(np.allclose(en[0]["hilt"], (0.5, 0.5)) and np.allclose(en[0]["tip"], (0.6, 0.5)), f"enemy ends in fractions {en[0]['hilt']} {en[0]['tip']}")
check(abs(en[0]["len"] - 0.1) < 1e-6, f"len = share of the width ({en[0]['len']:.3f})")
check(abs(en[1]["len"] - 1.0 * 360 / 640) < 1e-6, f"a full-height blade: len 360/640 of the width ({en[1]['len']:.3f})")
check(own is not None and own["conf"] == np.float32(0.8) and np.allclose(own["hilt"], (300 / 640, 340 / 360)),
      "your blade = the surest my_sword")
en, own = Y.decode(rows, (0, 140, 640, 360), thr=0.5, own_thr=0.9, min_len=0.0)
check(own is None, "no my_sword above its threshold -> None")
en, _ = Y.decode(rows, (0, 140, 640, 360), thr=0.5, own_thr=0.25, min_len=0.2)
check(len(en) == 1, "min_len drops short enemy blades (when set)")

# the model folder
d = Y.MODEL_DIR
m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
check((d / "best.pt").exists() and (d / "best.onnx").exists(), "models/sword_yolo_v1 has best.pt and best.onnx")
check(m["classes"] == ["my_sword", "enemy_sword"] and m["keypoints"] == ["hilt", "tip"], "classes and keypoints")
rc = m.get("read_like_coach", {})
check(all(k in rc.get(b, {}) for b in ("engine", "torch") for k in ("thr", "f1", "own")),
      "held-out score + threshold for both backends")

# the vision's switch
import akayuki_vision as V  # noqa: E402
check(V.SWORD_FINDER in ("yolo", "bladenet"), f"SWORD_FINDER = {V.SWORD_FINDER}")
gpu = torch.cuda.is_available()
det = None
if gpu:
    try:
        det = Y.YoloSwordDetector()
    except Exception as e:
        print(f"note: no YOLO backend in this env ({e})")
if det is not None:
    need = ("usable", "own_usable", "info", "crops", "n_in", "last_own", "f1", "own_score", "thr", "has_near", "net")
    check(all(hasattr(det, a) for a in need) and callable(det.find_tensor), f"detector has what the vision uses ({det.backend})")
    check(det.thr == rc[det.backend]["thr"] and det.f1 == rc[det.backend]["f1"], "the backend's own threshold and score")
    check(det.usable and det.own_usable, "usable for enemies and your blade")
    import akayuki_bladenet as B
    val, _ = B.split(B.dataset())
    from PIL import Image
    reader = V.FrameReader()
    found = own_found = 0
    inside = True
    for p, bl, ow, _ in val[:30]:
        en = det.find_tensor(reader._prep(np.asarray(Image.open(p).convert("RGB")))[0])
        found += len(en)
        own_found += det.last_own is not None
        inside = inside and all(-0.05 <= v <= 1.05 for e in en for v in (*e["hilt"], *e["tip"]))
    check(inside, "every blade end inside the frame")
    check(found > 0 and own_found >= 20, f"finds blades on 30 held-out frames ({found} enemy, your blade in {own_found})")
    check(type(reader.blade_det).__name__ == ("YoloSwordDetector" if V.SWORD_FINDER == "yolo" else "BladeDetector"),
          f"FrameReader uses the {V.SWORD_FINDER} finder: {reader.steel_mode}")

    # fallback: YOLO can't load -> BladeNet, with a note
    real = Y.YoloSwordDetector

    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("test: no engine")
    Y.YoloSwordDetector = Broken
    old = V.SWORD_FINDER
    V.SWORD_FINDER = "yolo"
    try:
        r2 = V.FrameReader()
        check(type(r2.blade_det).__name__ == "BladeDetector" and r2.sword_note and "BladeNet used" in r2.sword_note,
              "YOLO unavailable -> BladeNet, with a note")
    finally:
        Y.YoloSwordDetector = real
        V.SWORD_FINDER = old
else:
    print("no GPU / no YOLO backend here: skipped the live checks")

print(f"\n{len(FAILS)} FAILED" if FAILS else "\nall passed", f" (Python {sys.version.split()[0]})")
sys.exit(1 if FAILS else 0)
