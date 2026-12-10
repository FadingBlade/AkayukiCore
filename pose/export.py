#!/usr/bin/env python3
"""FP16 TensorRT engine of the fighter pose model for the live coach (Prompt 3, task 3b).

Two steps, one per env (TensorRT's Python bindings exist only for 3.13; Ultralytics lives in lab):

  1. .venv-lab  (3.15):  python pose/export.py onnx   [--model models/fighter_v1/best.pt]
     -> best.onnx next to the model, in FP16 (TensorRT 11 has no FP16 builder flag: networks
        are strongly typed, so the precision comes from the ONNX). NMS-free YOLO26 head [1, 300, 27] =
        x1 y1 x2 y2 score class + 7 x (x y visibility), in 640x640 input pixels), and
        export_check.npz: 8 letterboxed frames + the PyTorch model's detections on them.
  2. .venv-live (3.13):  python pose/export.py engine [--model models/fighter_v1/best.onnx]
     -> best_fp16.engine (built for THIS GPU and TensorRT version; rebuild after a driver or
        TensorRT change) and best_fp16.engine.json: TensorRT version, build time, latency
        p50/p95 at batch 1 and how far the engine's detections are from PyTorch's.
        An existing engine is never overwritten (--force replaces it).

The live loop calls the engine directly (design 14.1): letterbox the 640 crop / frame, RGB,
float 0..1, NCHW; read output0; keep rows with score >= 0.30; classes 0-6 = fighter.
"""
import argparse
import glob
import json
import pathlib
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402

IMGSZ = 640
N_CHECK = 8
MIN_CMP = 0.10                # PyTorch detections at least this sure are compared with the engine


def letterbox(bgr, size=IMGSZ):
    import cv2
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    return out


def newest(pattern):
    hits = sorted(glob.glob(str(C.MODELS / pattern)), key=lambda p: pathlib.Path(p).stat().st_mtime)
    return pathlib.Path(hits[-1]) if hits else None


# ------------------------------------------------------------------ step 1: lab
def to_onnx(a):
    import cv2
    import torch
    from ultralytics import YOLO
    C.quiet_ultralytics()
    pt = pathlib.Path(a.model) if a.model else newest("fighter_v*/best.pt")
    if pt is None or not pt.exists():
        sys.exit("no model: train one with pose/train.py, or pass --model")
    model = YOLO(str(pt))
    if not torch.cuda.is_available():
        sys.exit("the FP16 ONNX export needs the GPU (CUDA)")
    # FP16 weights in the ONNX itself: TensorRT 11 builds strongly typed networks only (the
    # FP16 builder flag is gone), so the precision comes from the file
    # --fp32: written next to the FP16 file, never over it (Ultralytics always writes <stem>.onnx, so an
    # existing FP16 file is moved aside for the export and put back)
    fp16_p = pt.with_suffix(".onnx")
    aside = fp16_p.with_name(fp16_p.stem + "_fp16_aside.onnx") if a.fp32 and fp16_p.exists() else None
    if aside:
        fp16_p.replace(aside)
    try:
        onnx_p = pathlib.Path(model.export(format="onnx", imgsz=IMGSZ, nms=False, dynamic=False,
                                           simplify=False, device=0,
                                           **C.fp16_arg(not a.fp32)))
        if a.fp32:
            onnx_p = onnx_p.replace(onnx_p.with_name(onnx_p.stem + "_fp32.onnx"))
    finally:
        if aside:
            aside.replace(fp16_p)
    frames = sorted(pathlib.Path(a.frames).glob("*.jpg"))[:N_CHECK]
    if not frames:
        sys.exit(f"no check frames in {a.frames}")
    inputs = np.stack([letterbox(cv2.imread(str(f))) for f in frames])        # BGR uint8
    nk = int(model.model.kpt_shape[0])                  # 7 for the fighter model
    ref = np.zeros((len(frames), 300, 6 + 3 * nk), np.float32)
    count = np.zeros(len(frames), np.int32)
    for i, r in enumerate(model.predict(list(inputs), imgsz=IMGSZ, conf=0.001, max_det=300, verbose=False)):
        b = r.boxes.data.cpu().numpy()
        k = r.keypoints.data.cpu().numpy().reshape(len(b), -1)
        n = len(b)
        ref[i, :n, :6], ref[i, :n, 6:] = b, k
        count[i] = n
    check_p = onnx_p.parent / ("export_check_fp32.npz" if a.fp32 else "export_check.npz")
    np.savez_compressed(check_p, inputs=inputs, ref=ref, count=count,
                        frames=np.array([f.name for f in frames]))
    print(f"ONNX ({'FP32' if a.fp32 else 'FP16'}): {onnx_p} ({onnx_p.stat().st_size / 1e6:.1f} MB)\ncheck data: {check_p} "
          f"({len(frames)} frames)\nnext, in .venv-live:  python pose/export.py engine --model {onnx_p}")


# ------------------------------------------------------------------ step 2: live
def build_engine(trt, onnx_p, log, fp32=False):
    builder = trt.Builder(log)
    strong = hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strong else 0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_p)):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        sys.exit(f"TensorRT could not parse {onnx_p}:\n{errs}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if strong:
        if network.get_input(0).dtype != trt.DataType.HALF and not fp32:
            sys.exit(f"{onnx_p.name} is FP32: re-export it with 'python pose/export.py onnx' (FP16)")
    elif not fp32:
        cfg.set_flag(trt.BuilderFlag.FP16)     # older TensorRT: FP16 by builder flag
    t0 = time.perf_counter()
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        sys.exit("TensorRT engine build failed (see the log above)")
    return bytes(ser), time.perf_counter() - t0


class Engine:
    """TensorRT 10+/11 API with PyTorch CUDA buffers (design 14.1)"""

    def __init__(self, trt, blob, log):
        import torch
        self.torch = torch
        self.rt = trt.Runtime(log)
        self.eng = self.rt.deserialize_cuda_engine(blob)
        self.ctx = self.eng.create_execution_context()
        self.bufs, self.inp, self.out = {}, None, None
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            shape = tuple(self.eng.get_tensor_shape(n))
            dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[self.eng.get_tensor_dtype(n)]
            t = torch.empty(shape, dtype=dt, device="cuda")
            self.bufs[n] = t
            self.ctx.set_tensor_address(n, t.data_ptr())
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inp = n
            else:
                self.out = n
        self.stream = torch.cuda.Stream()

    def __call__(self, x):
        """x: float tensor [1, 3, 640, 640] 0..1 on the GPU -> [300, 27] float32 (GPU)"""
        # the copy and the engine run on ONE stream: with the engine on a stream of its own, it
        # could start before the copy finished and read the previous frame (seen 1 Dec: two
        # different frames gave identical outputs)
        self.stream.wait_stream(self.torch.cuda.current_stream())     # x itself must be ready
        with self.torch.cuda.stream(self.stream):
            self.bufs[self.inp].copy_(x)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.bufs[self.out][0].float()


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def compare(ref, n_ref, got):
    """PyTorch detections with score >= MIN_CMP vs the engine's (same class, IoU >= 0.5; of
    those the engine's surest, as the live loop would pick it):
    matched count, score / box / keypoint differences (keypoints PyTorch calls visible)"""
    r = ref[:n_ref][ref[:n_ref, 4] >= MIN_CMP]
    g = got
    nk = (ref.shape[1] - 6) // 3
    used, ds, db, dk, hit = set(), [], [], [], 0
    for row in r:
        best, bi = -1.0, None
        for j, q in enumerate(g):
            if j in used or int(q[5]) != int(row[5]) or iou(row[:4], q[:4]) < 0.5:
                continue
            v = float(q[4])
            if v > best:
                best, bi = v, j
        if bi is None:
            continue
        used.add(bi)
        hit += 1
        q = g[bi]
        ds.append(abs(float(q[4] - row[4])))
        db.append(float(np.abs(q[:4] - row[:4]).max()))
        kr, kq = row[6:].reshape(nk, 3), q[6:].reshape(nk, 3)
        vis = kr[:, 2] >= 0.5
        if vis.any():
            dk.append(float(np.abs(kq[vis, :2] - kr[vis, :2]).max()))
    return hit, len(r), ds, db, dk


def to_engine(a):
    import torch
    try:
        import tensorrt as trt
    except ImportError:
        try:
            import tensorrt_bindings as trt        # pip tensorrt_cu13_bindings installs it under this name
        except ImportError:
            trt = None
    if trt is None:
        sys.exit("TensorRT bindings are missing in this env: pip install "
                 "tensorrt_cu13_bindings==11.5.0.63 tensorrt_cu13_libs==11.5.0.63")
    onnx_p = pathlib.Path(a.model) if a.model else newest("fighter_v*/best.onnx")
    if onnx_p is None or not onnx_p.exists():
        sys.exit("no ONNX file: run 'python pose/export.py onnx' in .venv-lab first")
    fp32 = onnx_p.stem.endswith("_fp32")
    eng_p = onnx_p.with_name(onnx_p.stem + ("_engine.engine" if fp32 else "_fp16.engine"))
    if eng_p.exists() and not a.force:
        sys.exit(f"{eng_p} exists: never overwritten (use --force to rebuild it)")
    log = trt.Logger(trt.Logger.WARNING)
    blob, build_s = build_engine(trt, onnx_p, log, fp32)
    eng_p.write_bytes(blob)
    print(f"engine: {eng_p} ({len(blob) / 1e6:.1f} MB, built in {build_s:.0f} s, TensorRT {trt.__version__})")

    eng = Engine(trt, blob, log)
    info = {"onnx": str(onnx_p), "engine": str(eng_p), "precision": "FP32" if fp32 else "FP16",
            "tensorrt": trt.__version__, "python": platform.python_version(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "build_seconds": round(build_s, 1),
            "made": time.strftime("%Y-%m-%d %H:%M"),
            "io": {n: [list(t.shape), str(t.dtype)] for n, t in eng.bufs.items()}}
    check_p = onnx_p.parent / ("export_check_fp32.npz" if fp32 else "export_check.npz")
    x = torch.rand(1, 3, IMGSZ, IMGSZ, device="cuda")
    if check_p.exists():
        d = np.load(check_p)
        hits = tot = 0
        ds, db, dk = [], [], []
        for img, ref, n in zip(d["inputs"], d["ref"], d["count"]):
            rgb = np.ascontiguousarray(img[..., ::-1])
            x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255.0
            got = eng(x).cpu().numpy()
            h, t, s1, s2, s3 = compare(ref, int(n), got)
            hits, tot = hits + h, tot + t
            ds, db, dk = ds + s1, db + s2, dk + s3
        info["vs_pytorch"] = {
            "frames": len(d["inputs"]), "pytorch_detections_score_ge_0.1": tot, "matched_iou_0.5": hits,
            "score_diff_max": round(max(ds), 4) if ds else None,
            "box_px_diff_max": round(max(db), 2) if db else None,
            "keypoint_px_diff_max": round(max(dk), 2) if dk else None,
            "keypoint_px_diff_p95": round(float(np.percentile(dk, 95)), 2) if dk else None}
        print(f"vs PyTorch on {len(d['inputs'])} frames: {hits}/{tot} detections (score >= {MIN_CMP}) matched; "
              f"max diff: score {info['vs_pytorch']['score_diff_max']}, box "
              f"{info['vs_pytorch']['box_px_diff_max']} px, keypoints "
              f"{info['vs_pytorch']['keypoint_px_diff_max']} px (640 input pixels)")
    else:
        print(f"no {check_p.name} next to the ONNX: skipped the comparison with PyTorch")
    # latency at batch 1 (input already on the GPU, output left on the GPU)
    for _ in range(20):
        eng(x)
    ts = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        eng(x)
        ts.append((time.perf_counter() - t0) * 1000)
    info["latency_ms"] = {"runs": a.runs, "p50": round(float(np.percentile(ts, 50)), 3),
                          "p95": round(float(np.percentile(ts, 95)), 3)}
    print(f"latency (batch 1, {a.runs} runs): p50 {info['latency_ms']['p50']} ms, "
          f"p95 {info['latency_ms']['p95']} ms")
    C.save_json(eng_p.with_suffix(".engine.json"), info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("onnx", "engine"))
    ap.add_argument("--model", help="onnx: a .pt; engine: a .onnx (default: newest models/fighter_v*)")
    ap.add_argument("--frames", default=str(C.DATA / "frames"), help="onnx: frames for the check")
    ap.add_argument("--runs", type=int, default=300, help="engine: latency runs")
    ap.add_argument("--force", action="store_true", help="engine: replace an existing engine")
    ap.add_argument("--fp32", action="store_true",
                    help="onnx: FP32 export (<name>_fp32.onnx; its engine is <name>_fp32_engine.engine). "
                         "For models that lose accuracy in FP16 (the sword finder, 9 Dec)")
    a = ap.parse_args()
    (to_onnx if a.step == "onnx" else to_engine)(a)


if __name__ == "__main__":
    main()
