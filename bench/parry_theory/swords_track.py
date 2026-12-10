"""Per-frame YOLO sword readings for a list of videos -> <out>/<stem>.swords.npz (scratch, analysis only).
Coach-safe: reads frames only. Run with .venv-live (TensorRT engine) from the project folder."""
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(r"C:\Users\korpf\Downloads\Akayuki AI")
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_swordyolo as SY  # noqa: E402
import akayuki_videoread as VR  # noqa: E402
import hud as H  # noqa: E402

out_dir = pathlib.Path(sys.argv[1])
vids = sys.argv[2:]
det = SY.YoloSwordDetector(backend="auto")
print(det.info, det.backend, "thr", det.thr, "own_thr", det.own_thr, flush=True)
MAXE = 4
for v in vids:
    v = pathlib.Path(v)
    dst = out_dir / (v.stem + ".swords.npz")
    if dst.exists():
        print("skip", v.name, flush=True)
        continue
    cap = VR.open_video(v, post=lambda *a: None)
    times = H.video_times(v)
    n = len(times)
    own = np.full((n, 5), np.nan, np.float32)          # hx hy tx ty conf
    en = np.full((n, MAXE, 5), np.nan, np.float32)
    ok_rows = np.zeros(n, bool)
    shape = None
    w0 = time.perf_counter()
    i = 0
    while i < n:
        ok, f = cap.read()
        if not ok:
            break
        shape = f.shape[:2]
        img = torch.from_numpy(np.ascontiguousarray(f[..., ::-1])).cuda().permute(2, 0, 1).float()
        es = det.find_tensor(img)
        o = det.last_own
        if o is not None:
            own[i] = (*o["hilt"], *o["tip"], o["conf"])
        for k, e in enumerate(es[:MAXE]):
            en[i, k] = (*e["hilt"], *e["tip"], e["conf"])
        ok_rows[i] = True
        i += 1
        if i % 5000 == 0:
            print(f"  {v.name} {i}/{n} {i / (time.perf_counter() - w0):.0f} fps", flush=True)
    np.savez_compressed(dst, t=times[:n], own=own, en=en, ok=ok_rows, hw=np.array(shape))
    print("done", v.name, i, "frames", f"{time.perf_counter() - w0:.0f}s", flush=True)
