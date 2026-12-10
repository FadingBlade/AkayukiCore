#!/usr/bin/env python3
"""
Does a YOLO pose model (2 classes my_sword / enemy_sword, 2 keypoints hilt / tip) find swords better
than BladeNet? Both are trained on the same hand-labelled frames (data/blade_frames/labels.json,
frozen into a snapshot first) and scored on the same held-out frames with BladeNet's own rules
(akayuki_bladenet.split / _match / evaluate: a find counts when both ends are within 0.1 of the frame
width; hilt/tip orientation; your blade right when within 0.1 and not flipped). Thresholds are tuned
on the held-out frames for both, the way BladeNet's training does it (optimistic for both alike).

    python bench/sword_model_compare.py snapshot            freeze labels.json -> data/sword_compare/
    python bench/sword_model_compare.py bladenet [--hue P] [--no-pseudo] [--tag NAME]
    python bench/sword_model_compare.py yolo-data           build the YOLO dataset (your labels only)
    python bench/sword_model_compare.py yolo-train [--epochs N] [--imgsz S]
    python bench/sword_model_compare.py yolo-eval [--imgsz S]
    python bench/sword_model_compare.py report              -> bench/sword_compare.json

Run the GPU steps one at a time (bladenet, yolo-train): see docs/DEVELOPMENT_NOTES.md (GPU crashes).
Nothing in models/ is written: everything goes to data/sword_compare/.
Self-trained ('pseudo') frames: BladeNet uses them by default (only near its sure finds, half weight);
YOLO can't (an unlabelled blade would teach it "no blade there"), so --no-pseudo gives the same-data run.
"""
import argparse
import json
import math
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pose"))
import akayuki_bladenet as B  # noqa: E402

OUT = ROOT / "data" / "sword_compare"
SNAP = OUT / "labels_snapshot.json"
RESULTS = OUT / "results.json"
YDATA = OUT / "yolo"
PAD = (0.012, 0.02)            # box padding round the hilt-tip line (fraction of width, height)


def use_snapshot():
    if not SNAP.exists():
        sys.exit("run `snapshot` first")
    B.LABELS = SNAP


def items():
    use_snapshot()
    val, tr = B.split(B.dataset())
    return val, tr


def save_result(key, value):
    r = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    r[key] = value
    RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")


def pct(v):
    v = sorted(v)
    return {"p50_ms": round(v[len(v) // 2] * 1000, 2), "p95_ms": round(v[int(len(v) * 0.95)] * 1000, 2)}


# ---------------------------------------------------------------------------------------- BladeNet
def bladenet(hue, pseudo, tag, epochs):
    import torch
    from PIL import Image
    val, tr = items()
    path = OUT / f"bladenet_{tag}.pt"
    t0 = time.time()
    B.train(epochs, use_pseudo=pseudo, hue=hue, path=path)
    train_s = time.time() - t0
    det = B.BladeDetector(str(path))
    ck = torch.load(path, map_location="cpu")
    m = B.evaluate(det.net, val, thr=ck["thr"])
    # latency: one frame, network + blade extraction (what the vision does per reading, no close-ups)
    x = B.to_input(Image.open(val[0][0]).convert("RGB"))[None].to(B.DEV)
    times = []
    for i in range(230):
        if B.DEV == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        B.predict_all(det.net, x, ck["thr"])
        if B.DEV == "cuda":
            torch.cuda.synchronize()
        if i >= 30:
            times.append(time.perf_counter() - t)
    res = {"model": "BladeNet", "hue": hue, "pseudo": pseudo, "epochs": epochs, "thr": ck["thr"],
           "train_s": round(train_s), "n_val": len(val), "n_train_frames": len(tr), **_round(m),
           "latency_eager_fp16": pct(times), "input": f"{B.IN_W}x{B.IN_H}"}
    save_result(f"bladenet_{tag}", res)
    print(json.dumps(res, indent=1))


def _round(m):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}


# -------------------------------------------------------------------------------------------- YOLO
def yolo_data():
    from PIL import Image
    val, tr = items()
    if YDATA.exists():
        shutil.rmtree(YDATA)
    n = {"train": [0, 0, 0], "val": [0, 0, 0]}
    for split, its in (("train", tr), ("val", val)):
        (YDATA / "images" / split).mkdir(parents=True)
        (YDATA / "labels" / split).mkdir(parents=True)
        seen = set()
        for p, blades, own, _kind in its:
            if p.name in seen:
                continue
            seen.add(p.name)
            dst = YDATA / "images" / split / p.name
            try:
                dst.hardlink_to(p)
            except OSError:
                shutil.copy2(p, dst)
            rows = []
            for cls, segs in ((0, [own] if own else []), (1, blades)):
                for s in segs:
                    hx, hy, tx, ty = (min(max(float(v), 0.0), 1.0) for v in s[:4])
                    x0, x1 = max(0.0, min(hx, tx) - PAD[0]), min(1.0, max(hx, tx) + PAD[0])
                    y0, y1 = max(0.0, min(hy, ty) - PAD[1]), min(1.0, max(hy, ty) + PAD[1])
                    rows.append(f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f} "
                                f"{hx:.6f} {hy:.6f} 2 {tx:.6f} {ty:.6f} 2")
                    n[split][cls] += 1
            n[split][2] += 1
            (YDATA / "labels" / split / (p.stem + ".txt")).write_text("\n".join(rows) + ("\n" if rows else ""),
                                                                       encoding="utf-8")
    yaml = (f"path: {YDATA.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
            "kpt_shape: [2, 3]\nflip_idx: [0, 1]\nnames:\n  0: my_sword\n  1: enemy_sword\n")
    (YDATA / "data.yaml").write_text(yaml, encoding="utf-8")
    info = {s: {"frames": v[2], "my_sword": v[0], "enemy_sword": v[1]} for s, v in n.items()}
    save_result("yolo_data", info)
    print(info)


def yolo_train(epochs, imgsz, batch, model_name):
    import torch
    import common as C
    from ultralytics import YOLO
    C.quiet_ultralytics()
    if not (YDATA / "data.yaml").exists():
        sys.exit("run `yolo-data` first")
    name = f"{pathlib.Path(model_name).stem}_{imgsz}"
    t0 = time.time()
    YOLO(str(C.weight(model_name))).train(
        data=str(YDATA / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, workers=4,
        patience=40, device=0 if torch.cuda.is_available() else "cpu", project=str((OUT / "runs").resolve()),
        name=name, exist_ok=True, seed=0, deterministic=True, plots=False, fliplr=0.5, verbose=False)
    save_result(f"yolo_train_{name}", {"epochs": epochs, "imgsz": imgsz, "train_s": round(time.time() - t0)})


def yolo_eval(imgsz, model_name):
    import numpy as np
    import torch
    import common as C
    from PIL import Image
    from ultralytics import YOLO
    C.quiet_ultralytics()
    val, _tr = items()
    name = f"{pathlib.Path(model_name).stem}_{imgsz}"
    w = OUT / "runs" / name / "weights" / "best.pt"
    model = YOLO(str(w))
    dev = 0 if torch.cuda.is_available() else "cpu"
    preds = []                                   # per frame: [(cls, conf, hilt, tip)]
    for p, *_ in val:
        im = Image.open(p).convert("RGB")
        r = model.predict(im, imgsz=imgsz, conf=0.05, device=dev, verbose=False, **C.fp16_arg(dev == 0))[0]
        W, H = im.size
        out = []
        if r.keypoints is not None and len(r.boxes):
            kp = r.keypoints.xy.cpu().numpy()
            for k in range(len(r.boxes)):
                out.append((int(r.boxes.cls[k]), float(r.boxes.conf[k]),
                            (kp[k, 0, 0] / W, kp[k, 0, 1] / H), (kp[k, 1, 0] / W, kp[k, 1, 1] / H)))
        preds.append(out)

    def score(thr):
        tp = n_pred = n_lab = ori = own_ok = own_n = 0
        for (p, labs, own, _k), out in zip(val, preds):
            en = [{"hilt": h, "tip": t, "conf": c} for cl, c, h, t in out if cl == 1 and c >= thr]
            mine = [o for o in out if o[0] == 0 and o[1] >= 0.25]
            h, o, nl, npred = B._match(en, labs)
            tp, ori, n_lab, n_pred = tp + h, ori + o, n_lab + nl, n_pred + npred
            if own and math.hypot(own[2] - own[0], own[3] - own[1]) >= B.MIN_LEN:
                own_n += 1
                if mine:
                    best = max(mine, key=lambda o: o[1])
                    d, flip = B._seg_err({"hilt": best[2], "tip": best[3]}, own)
                    own_ok += d <= 0.1 and not flip
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_lab if n_lab else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "orient": ori / tp if tp else 0.0,
                "own": own_ok / own_n if own_n else 0.0, "n_lab": n_lab, "n_pred": n_pred}
    best = max(((t, score(t)) for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)), key=lambda x: x[1]["f1"])
    # latency: one frame through Ultralytics (pre + inference + post), FP16 on the GPU
    im = Image.open(val[0][0]).convert("RGB")
    times = []
    for i in range(230):
        r = model.predict(im, imgsz=imgsz, conf=best[0], device=dev, verbose=False, **C.fp16_arg(dev == 0))[0]
        if i >= 30:
            times.append(sum(r.speed.values()) / 1000)
    res = {"model": f"YOLO {name}", "thr": best[0], "n_val": len(val), **_round(best[1]),
           "latency_ultralytics_fp16": pct(times)}
    save_result(f"yolo_{name}", res)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot")
    b = sub.add_parser("bladenet")
    b.add_argument("--hue", type=float, default=0.0)
    b.add_argument("--no-pseudo", action="store_true")
    b.add_argument("--tag", default=None)
    b.add_argument("--epochs", type=int, default=120)
    sub.add_parser("yolo-data")
    for c in ("yolo-train", "yolo-eval"):
        y = sub.add_parser(c)
        y.add_argument("--imgsz", type=int, default=640)
        y.add_argument("--model", default="yolo26n-pose.pt")
        if c == "yolo-train":
            y.add_argument("--epochs", type=int, default=150)
            y.add_argument("--batch", type=int, default=16)
    sub.add_parser("report")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "snapshot":
        shutil.copy2(B.LABELS, SNAP)
        use_snapshot()
        val, tr = B.split(B.dataset())
        info = {"from": str(B.FRAMES / "labels.json"), "taken": time.strftime("%Y-%m-%d %H:%M"),
                "frames": len(val) + len(tr), "val": len(val), "val_enemy_blades": sum(len(i[1]) for i in val),
                "val_own": sum(1 for i in val if i[2]), "pseudo_frames": len(B.pseudo_dataset())}
        save_result("snapshot", info)
        print(info)
    elif a.cmd == "bladenet":
        tag = a.tag or f"hue{int(a.hue * 100)}{'_nopseudo' if a.no_pseudo else ''}"
        bladenet(a.hue, not a.no_pseudo, tag, a.epochs)
    elif a.cmd == "yolo-data":
        yolo_data()
    elif a.cmd == "yolo-train":
        yolo_train(a.epochs, a.imgsz, a.batch, a.model)
    elif a.cmd == "yolo-eval":
        yolo_eval(a.imgsz, a.model)
    else:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
        (ROOT / "bench" / "sword_compare.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        for k, v in r.items():
            if "f1" in v:
                lat = v.get("latency_eager_fp16") or v.get("latency_ultralytics_fp16")
                print(f"{k:28s} F1 {v['f1']:.3f} (found {v['recall'] * 100:.0f}%, real {v['precision'] * 100:.0f}%, "
                      f"hilt/tip {v['orient'] * 100:.0f}%)  your blade {v['own'] * 100:.0f}%  "
                      f"latency p50 {lat['p50_ms']} / p95 {lat['p95_ms']} ms")


if __name__ == "__main__":
    main()
