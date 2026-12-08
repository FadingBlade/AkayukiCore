#!/usr/bin/env python3
"""Train the YOLO26n-pose 'fighter' model (Prompt 3, task 3b; full training is 3c). Env: .venv-lab.

  1. builds the dataset from your corrected labels (pose/build_dataset.py);
  2. fine-tunes weights/yolo26n-pose.pt at 640 (the live detector runs on 640 crops, design 4.3);
  3. saves models/fighter_v<k>/ (a NEW folder each time, nothing is overwritten): best.pt,
     dataset.yaml, metrics.json (box + pose mAP on val, label counts, game versions, args,
     package versions). BladeNet and models/blade_net.pt are not touched.

    python pose/train.py                                  # data/pose -> models/fighter_v<k>/
    python pose/train.py data/pose_trial --dry-run        # 20-frame check: 1 epoch, pre-labels,
                                                          # output in data/pose_trial/runs (not models/)

Flip augmentation swaps left/right hand through flip_idx. Mosaic, HSV and scale augmentation
are Ultralytics defaults (hue jitter 0.015). Blade skins come in many colours (assets/cosmetics.json)
and the class is the blade TYPE, never its colour: --hsv-h 0.5 turns colours anywhere round the wheel
so the model can't lean on colour. Off until measured against the default on held-out frames. --plots draws label/curve images (Ultralytics downloads its Arial.ttf
font once for that, about 0.8 MB), so it is off by default.
"""
import argparse
import json
import pathlib
import platform
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402
import build_dataset  # noqa: E402


def next_version(base="fighter"):
    k = 1
    while (C.MODELS / f"{base}_v{k}").exists():
        k += 1
    return C.MODELS / f"{base}_v{k}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(C.DATA))
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--crops", type=int, default=2, help="native 640 crops per frame")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--hsv-h", type=float, default=None,
                    help="hue jitter (0-0.5, share of the colour wheel); default: Ultralytics' 0.015")
    ap.add_argument("--dry-run", action="store_true", help="1 epoch on pre-labels, not saved to models/")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO, __version__ as ul_version
    C.quiet_ultralytics()

    root = pathlib.Path(a.dir)
    if a.dry_run:
        a.epochs, a.batch, a.workers = 1, 4, 0
    yaml_p, counts = build_dataset.build(root, crops=a.crops, include_unreviewed=a.dry_run)
    if counts["frames"] == 0:
        sys.exit("no labelled frames yet: correct the pre-labels in X-AnyLabeling first "
                 "(docs/pose_labelling.md)")
    runs = root / "runs"
    name = time.strftime("%Y%m%d_%H%M%S")
    model = YOLO(str(C.weight("yolo26n-pose.pt")))
    t0 = time.perf_counter()
    model.train(data=str(yaml_p), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                patience=a.patience, device=0 if torch.cuda.is_available() else "cpu",
                project=str(runs.resolve()), name=name, exist_ok=False, seed=0, deterministic=True,
                plots=a.plots, fliplr=0.5, verbose=True,
                **({} if a.hsv_h is None else {"hsv_h": a.hsv_h}))
    train_s = time.perf_counter() - t0
    run_dir = runs / name
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        best = run_dir / "weights" / "last.pt"
    val = YOLO(str(best)).val(data=str(yaml_p), imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                              plots=False, verbose=False, project=str(runs.resolve()), name=name + "_val")
    rd = {k: float(v) for k, v in val.results_dict.items()}

    # game versions / control modes of the frames used (CLAUDE.md: tag everything)
    versions = {}
    sample_p = root / "sample.json"
    if sample_p.exists():
        for f in json.loads(sample_p.read_text(encoding="utf-8"))["frames"]:
            key = f"{f.get('game_version')} / {f.get('control_mode')}"
            versions[key] = versions.get(key, 0) + 1
    metrics = {
        "model": "YOLO26n-pose fighter (design 4.2)", "dry_run": a.dry_run,
        "made": time.strftime("%Y-%m-%d %H:%M"), "data": str(root), "dataset": counts,
        "val": rd, "train_seconds": round(train_s, 1), "args": vars(a),
        "frames_by_game_version_and_mode": versions,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "ultralytics": ul_version,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "note": ("pre-labels, 1 epoch: checks that the scripts run, the numbers mean nothing"
                 if a.dry_run else "val = 1 in 5 recording blocks; the held-out test is task 3c"),
    }
    if a.dry_run:
        out = run_dir
    else:
        out = next_version()
        out.mkdir(parents=True)
        shutil.copy2(best, out / "best.pt")
        shutil.copy2(yaml_p, out / "dataset.yaml")
    C.save_json(out / "metrics.json", metrics)
    print(f"\ntrained {a.epochs} epoch(s) in {train_s:.0f} s -> {out}")
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(P)", "metrics/mAP50-95(P)"):
        if k in rd:
            print(f"  {k}: {rd[k]:.3f}")
    if a.dry_run:
        print("  (dry run: pre-labels only, these numbers say nothing about the model)")


if __name__ == "__main__":
    main()
