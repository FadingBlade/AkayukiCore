#!/usr/bin/env python3
"""
AKAYUKI sword finder, YOLO version: a YOLO26n-pose model with 2 classes (0 my_sword, 1 enemy_sword)
and 2 keypoints (hilt, tip), in models/sword_yolo_v1/. Stands in for akayuki_bladenet.BladeDetector
(same attributes and find_tensor), so the vision uses it unchanged (akayuki_vision.SWORD_FINDER).

Measured 9 Dec 2026 on BladeNet's own held-out frames (bench/sword_model_compare.py): enemy F1 0.66
vs BladeNet 0.41 (0.50 with its close-ups), your blade 97% vs 90%.

Backends, picked automatically:
  engine  TensorRT FP16 (models/sword_yolo_v1/best_fp16.engine, .venv-live; build it with
          python pose/export.py onnx --model models/sword_yolo_v1/best.pt      (.venv-lab)
          python pose/export.py engine --model models/sword_yolo_v1/best.onnx  (.venv-live))
  torch   Ultralytics + best.pt (.venv-lab, where TensorRT isn't installed)

    python tools/akayuki_swordyolo.py check [--backend engine|torch]   held-out score read like the coach
    python tools/akayuki_swordyolo.py show FRAME.jpg                     draw what it finds
"""
import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

MODEL_DIR = P.MODELS / "sword_yolo_v1"
IMGSZ = 640                     # the ONNX / engine input is 640x640 (letterboxed, like pose/export.py)
PAD = 114 / 255                 # Ultralytics' letterbox grey
MY, ENEMY = 0, 1
ENGINE = "best_fp16.engine"         # TensorRT engine file in the model folder (FP16 build of best.onnx)


def _trt():
    try:
        import tensorrt as trt
    except ImportError:
        try:
            import tensorrt_bindings as trt
        except ImportError:
            return None
    return trt


def _export_module():
    """pose/export.py (its Engine class), loaded by path: 'export' is too common a module name"""
    spec = importlib.util.spec_from_file_location("akayuki_pose_export", P.ROOT / "pose" / "export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def letterbox_t(img_t, size=IMGSZ):
    """float [3, h, w] 0..255 (any device) -> ([1, 3, size, size] 0..1, (x0, y0, nw, nh)):
    the same centred letterbox as pose/export.py / Ultralytics"""
    h, w = img_t.shape[-2:]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    x = img_t[None] / 255.0
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=r < 1)
    out = torch.full((1, 3, size, size), PAD, dtype=x.dtype, device=x.device)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[:, :, y0:y0 + nh, x0:x0 + nw] = x
    return out, (x0, y0, nw, nh)


def decode(rows, place, thr, own_thr, min_len):
    """rows: numpy [N, 12] x1 y1 x2 y2 score class hx hy hv tx ty tv (640 input pixels); place: the
    letterbox (x0, y0, nw, nh) -> (enemy blades best first, your blade or None), each
    {"hilt": (x, y), "tip": (x, y), "conf": c, "len": l} in fractions of the image (len: of its width)"""
    x0, y0, nw, nh = place
    en, mine = [], []
    for r in rows:
        s, c = float(r[4]), int(round(float(r[5])))
        if s < min(thr, own_thr):
            continue
        hx, hy = (float(r[6]) - x0) / nw, (float(r[7]) - y0) / nh
        tx, ty = (float(r[9]) - x0) / nw, (float(r[10]) - y0) / nh
        ln = math.hypot(tx - hx, (ty - hy) * nh / nw)
        b = {"hilt": (hx, hy), "tip": (tx, ty), "conf": s, "len": ln}
        if c == ENEMY and s >= thr and ln >= min_len:
            en.append(b)
        elif c == MY and s >= own_thr:
            mine.append(b)
    en.sort(key=lambda b: -b["conf"])
    own = max(mine, key=lambda b: b["conf"]) if mine else None
    return en, own


class YoloSwordDetector:
    """Stands in for akayuki_bladenet.BladeDetector (same attributes and find_tensor)."""

    def __init__(self, folder=MODEL_DIR, backend="auto", device="cuda", engine=ENGINE):
        import akayuki_bladenet as B
        folder = pathlib.Path(folder)
        meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        held = meta["heldout"]
        self.thr = float(meta.get("thr", 0.5))
        self.own_thr = float(meta.get("own_thr", 0.25))
        self.f1 = float(held["f1"])
        self.own_score = float(held["own"])
        self.usable = self.f1 >= B.MIN_F1
        self.own_usable = self.own_score >= B.MIN_OWN
        # no shortest-blade cut: BladeNet has one because its blobs can't form short lines; YOLO finds
        # short, far blades fine (with BladeNet's MIN_LEN it lost a third of its held-out hits, 9 Dec)
        self.min_len = 0.0
        self.crops = False                       # reads the whole working image only
        self.n_in = 3
        self.in_size = (IMGSZ, IMGSZ)
        self.has_near = False
        self.net = None
        self.last_own = None
        self.dev = device
        self.backend = None
        self.half = True                 # torch backend: FP16 on the GPU
        errors = []
        if backend in ("auto", "engine"):
            eng_p = folder / engine
            trt = _trt()
            if trt is None:
                errors.append("no TensorRT in this env")
            elif not eng_p.exists():
                errors.append(f"no {eng_p.name} (pose/export.py engine)")
            else:
                try:
                    log = trt.Logger(trt.Logger.ERROR)
                    self._eng = _export_module().Engine(trt, eng_p.read_bytes(), log)
                    if self._eng.eng is None:
                        raise RuntimeError("the engine doesn't load (other GPU / TensorRT version: rebuild it)")
                    self.backend = "engine"
                except Exception as e:
                    errors.append(f"engine: {e}")
        if self.backend is None and backend in ("auto", "torch"):
            if str(P.ROOT / "pose") not in sys.path:
                sys.path.insert(0, str(P.ROOT / "pose"))
            try:
                import common as C           # pose/common.py: Ultralytics analytics off
                from ultralytics import YOLO
                C.quiet_ultralytics()
                self._fp16 = {on: C.fp16_arg(on) for on in (True, False)}   # half= / quantize= by version
                self._yolo = YOLO(str(folder / "best.pt"))
                self.backend = "torch"
            except Exception as e:
                errors.append(f"torch: {e}")
        if self.backend is None:
            raise RuntimeError("YOLO sword finder unavailable: " + "; ".join(errors))
        # the backend's own held-out score and threshold, read the way the coach reads (the engine
        # scores a little lower than PyTorch: models/sword_yolo_v1/metrics.json "read_like_coach")
        rc = (meta.get("read_like_coach") or {}).get(self.backend)
        if rc:
            self.thr, self.f1, self.own_score = float(rc["thr"]), float(rc["f1"]), float(rc["own"])
            self.usable = self.f1 >= B.MIN_F1
            self.own_usable = self.own_score >= B.MIN_OWN
        self.info = (f"YOLO sword finder {folder.name} ({'TensorRT FP16' if self.backend == 'engine' else 'PyTorch'}; "
                     f"held-out F1 {self.f1:.2f}, your blade {self.own_score * 100:.0f}%)")

    @torch.no_grad()
    def rows(self, x):
        """x [1, 3, 640, 640] 0..1 on the GPU -> numpy [N, 12] detections (640 input pixels)"""
        if self.backend == "engine":
            out = self._eng(x)
            out = out[out[:, 4] >= min(self.thr, self.own_thr)]
            return out.cpu().numpy()
        r = self._yolo.predict(x, imgsz=IMGSZ, conf=min(self.thr, self.own_thr), max_det=300,
                               verbose=False, **self._fp16[bool(x.is_cuda and self.half)])[0]
        if not len(r.boxes):
            return np.zeros((0, 12), np.float32)
        return np.concatenate([r.boxes.data.cpu().numpy(),
                               r.keypoints.data.cpu().numpy().reshape(len(r.boxes), -1)], 1)

    @torch.no_grad()
    def find_tensor(self, img_t, crops=None, motion=None):
        """img_t: float [3, h, w] 0..255 on the device (the vision's working image). crops and
        motion are ignored (this model reads the whole image at 640).
        -> enemy blades; your blade is left in self.last_own"""
        x, place = letterbox_t(img_t.to(self.dev).float())
        en, self.last_own = decode(self.rows(x), place, self.thr, self.own_thr, self.min_len)
        return en


# --------------------------------------------------------------------------------------- checks
def check(backend="auto", labels=None):
    """held-out score read the way the coach reads live (the vision's working image), on BladeNet's
    held-out frames, with BladeNet's matching rules. labels: a labels.json to use instead."""
    import akayuki_bladenet as B
    import akayuki_vision as V
    from PIL import Image
    if labels:
        B.LABELS = pathlib.Path(labels)
    det = YoloSwordDetector(backend=backend)
    reader = V.FrameReader()
    val, _ = B.split(B.dataset())
    tp = n_pred = n_lab = ori = own_ok = own_n = 0
    times = []
    for p, bl, own, _ in val:
        f = np.asarray(Image.open(p).convert("RGB"))
        img, h, w = reader._prep(f)
        torch.cuda.synchronize()
        t = time.perf_counter()
        en = det.find_tensor(img)
        times.append(time.perf_counter() - t)
        a, o, n, k = B._match(en, bl)
        tp, ori, n_pred, n_lab = tp + a, ori + o, n_pred + k, n_lab + n
        if own and math.hypot(own[2] - own[0], own[3] - own[1]) >= B.MIN_LEN:
            own_n += 1
            if det.last_own is not None:
                d, flip = B._seg_err(det.last_own, own)
                own_ok += d <= 0.1 and not flip
    pr, rc = tp / max(n_pred, 1), tp / max(n_lab, 1)
    ts = sorted(times[5:])
    res = {"backend": det.backend, "frames": len(val), "f1": 2 * pr * rc / max(pr + rc, 1e-9), "recall": rc,
           "precision": pr, "orient": ori / max(tp, 1), "own": own_ok / max(own_n, 1), "n": n_lab,
           "find_tensor_p50_ms": ts[len(ts) // 2] * 1000, "find_tensor_p95_ms": ts[int(len(ts) * 0.95)] * 1000}
    return res


def show(frame):
    import akayuki_vision as V
    from PIL import Image, ImageDraw
    det = YoloSwordDetector()
    reader = V.FrameReader()
    im = Image.open(frame).convert("RGB")
    img, h, w = reader._prep(np.asarray(im))
    en = det.find_tensor(img)
    d = ImageDraw.Draw(im)
    W, H = im.size
    for b, col in [(e, (170, 80, 255)) for e in en] + ([(det.last_own, (60, 220, 90))] if det.last_own else []):
        (hx, hy), (tx, ty) = b["hilt"], b["tip"]
        d.line([(hx * W, hy * H), (tx * W, ty * H)], fill=col, width=3)
        d.ellipse([hx * W - 5, hy * H - 5, hx * W + 5, hy * H + 5], outline=col, width=2)
    out = P.debug_file("swordyolo_check.png")
    im.save(out)
    print(f"{len(en)} enemy blades, your blade {'found' if det.last_own else 'not found'} ({det.backend}): {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--backend", default="auto", choices=("auto", "engine", "torch"))
    c.add_argument("--labels", default=None, help="labels.json to score on (default data/blade_frames)")
    s = sub.add_parser("show")
    s.add_argument("frame")
    a = ap.parse_args()
    if a.cmd == "check":
        r = check(a.backend, a.labels)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, indent=1))
    else:
        show(a.frame)


if __name__ == "__main__":
    main()
