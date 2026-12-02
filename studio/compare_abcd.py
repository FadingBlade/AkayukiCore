#!/usr/bin/env python3
"""Does the Studio recreation help? The A/B/C/D comparison of design 13.6 (Prompt 9). Env: .venv-lab
(training needs ultralytics + a GPU); --plan also runs on .venv-live (3.13) without ultralytics.

    run  training data                                   start weights
    A    300 real frames                                  yolo26n-pose.pt   baseline
    B    the synthetic set only                           yolo26n-pose.pt   size of the Studio -> game gap
    C    the same 300 real frames                         B's best.pt       keep the recreation if C beats A
                                                                            by >= 5 points tip accuracy
    D    those 300 + 100 more real frames                 B's best.pt       are more real labels still worth it?

All four are scored on ONE hand-labelled test set of 200 real frames from raw sessions (not the
montage) that is never trained on: data/pose_test/frames/*.json, labelled with the same tool and
format as data/pose (docs/pose_labelling.md). Score = blade-tip accuracy: the share of labelled tips
(fighter boxes, tip labelled) that the model finds within 10 px at the test frame's own resolution
(a missed fighter counts as a miss). Also: every keypoint within 10 px, box recall, blade-type accuracy.

Real frames: the reviewed frames of --real (default data/pose), picked with a fixed seed; D's 400
contain A's 300. The test frames must not be among them (checked by name and by 20 s recording block).
Output: models/synth_compare_v<k>/ (a new folder each time; nothing is overwritten): A..D/best.pt,
metrics.json, report.md. The anticipation-net half of 13.6 needs the Prompt 6 trainer, which does not
exist yet: it is listed as not run.

    python studio/compare_abcd.py --plan                      # check the inputs, print the plan
    python studio/compare_abcd.py --synth data/synth/20261202_1/yolo
    python studio/compare_abcd.py --runs AB ...               # only some runs (C and D need B)
    python studio/compare_abcd.py --smoke --synth <yolo dir>  # CPU, 1 epoch, tiny: checks the code runs

GPU: your PC froze 3x on 30 Nov (NVIDIA driver 617.42). Roll the driver back and run the GPU log
from studio/CHECKLIST.md before the long runs.
"""
import argparse
import json
import os
import pathlib
import platform
import random
import shutil
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pose"))
import common as C  # noqa: E402
import build_dataset as B  # noqa: E402

TEST = C.DATA.parent / "pose_test"
TIP = C.KPTS.index("tip")
PX = 10.0
KEEP_MARGIN = 0.05


# ---------------------------------------------------------------- inputs
def labelled_frames(root, include_unreviewed=False):
    """reviewed frames of a pose folder: [(name, json_path, block)]"""
    root = pathlib.Path(root)
    fdir = root / "frames"
    if not fdir.exists():
        return []
    state = {}
    if (root / "prelabel.json").exists():
        state = json.loads((root / "prelabel.json").read_text(encoding="utf-8"))["frames"]
    sample = {}
    if (root / "sample.json").exists():
        sample = {f["name"]: f for f in json.loads((root / "sample.json").read_text(encoding="utf-8"))["frames"]}
    out = []
    for jp in sorted(fdir.glob("*.json")):
        name = jp.stem + ".jpg"
        if not (fdir / name).exists() or C.is_heldout(name):
            continue
        if not include_unreviewed and not C.reviewed(jp, state.get(name)):
            continue
        out.append((name, jp, B.block_of(sample.get(name), name)))
    return out


def pick_real(frames, n_a, n_more, seed=0):
    f = sorted(frames)
    random.Random(seed).shuffle(f)
    return f[:n_a], f[:n_a + n_more]


def synth_yaml(path):
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "dataset.yaml"
    return p if p.exists() else None


def newest_synth():
    c = sorted((C.DATA.parent / "synth").glob("*/yolo/dataset.yaml"), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


def count_images(yaml_p):
    d = yaml_p.parent
    return {sp: len(list((d / "images" / sp).glob("*.jpg"))) for sp in ("train", "val")}


def subset_root(frames, src_root, dst_root):
    """a pose folder with only these frames (hard links), so pose/build_dataset.build can use it"""
    dst_root = pathlib.Path(dst_root)
    (dst_root / "frames").mkdir(parents=True, exist_ok=True)
    for name, jp, _ in frames:
        for p in (jp, jp.with_suffix(".jpg")):
            B.place(p, dst_root / "frames" / p.name)
    for extra in ("prelabel.json", "sample.json"):
        if (pathlib.Path(src_root) / extra).exists():
            shutil.copy2(pathlib.Path(src_root) / extra, dst_root / extra)
    return dst_root


# ---------------------------------------------------------------- scoring
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def score(gt_frames, pred_frames, px=PX, kp_conf=0.5):
    """gt_frames / pred_frames: per test frame, lists of (cls, x1, y1, x2, y2, kpts[7,3]); for
    predictions kpts[:, 2] is the keypoint confidence and an extra 7th item is the box confidence.
    Fighters only (classes 0-6). Greedy one-to-one matching by confidence at IoU >= 0.5."""
    n_gt = n_found = 0
    kp_tot = np.zeros(len(C.KPTS))
    kp_hit = np.zeros(len(C.KPTS))
    cls_tot = cls_hit = 0
    for gts, preds in zip(gt_frames, pred_frames):
        gts = [g for g in gts if g[0] in C.FIGHTER_IDS]
        preds = sorted((p for p in preds if p[0] in C.FIGHTER_IDS), key=lambda p: -p[6])
        used = set()
        match = {}
        for pi, p in enumerate(preds):
            best, bi = 0.5, None
            for gi, g in enumerate(gts):
                if gi in used:
                    continue
                v = iou(p[1:5], g[1:5])
                if v >= best:
                    best, bi = v, gi
            if bi is not None:
                used.add(bi)
                match[bi] = p
        for gi, g in enumerate(gts):
            n_gt += 1
            p = match.get(gi)
            n_found += p is not None
            if p is not None and g[0] in range(6):
                cls_tot += 1
                cls_hit += p[0] == g[0]
            for j in range(len(C.KPTS)):
                if g[5][j, 2] <= 0:
                    continue
                kp_tot[j] += 1
                if p is not None and p[5][j, 2] >= kp_conf:
                    kp_hit[j] += np.hypot(*(p[5][j, :2] - g[5][j, :2])) <= px
    acc = {k: (float(kp_hit[j] / kp_tot[j]) if kp_tot[j] else None) for j, k in enumerate(C.KPTS)}
    return {"tip_acc_10px": acc["tip"], "tips_labelled": int(kp_tot[TIP]),
            "kp_acc_10px": acc, "kp_labelled": {k: int(kp_tot[j]) for j, k in enumerate(C.KPTS)},
            "box_recall_iou50": n_found / n_gt if n_gt else None, "fighters_labelled": n_gt,
            "blade_type_acc": cls_hit / cls_tot if cls_tot else None, "blade_type_scored": cls_tot}


def load_test(test_frames, warn):
    gts, paths = [], []
    for name, jp, _ in test_frames:
        doc = json.loads(jp.read_text(encoding="utf-8"))
        gts.append(B.parse(doc, name, warn))
        paths.append(jp.with_suffix(".jpg"))
    return gts, paths


def predict(weights, paths, imgsz, device):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out = []
    for p in paths:
        r = model.predict(str(p), imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        preds = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else np.zeros((len(cls), 7, 2))
            kc = (r.keypoints.conf.cpu().numpy() if r.keypoints is not None and r.keypoints.conf is not None
                  else np.ones((len(cls), 7)))
            for i in range(len(cls)):
                k = np.concatenate([kxy[i], kc[i][:, None]], 1)
                preds.append((int(cls[i]), *map(float, xyxy[i]), k, float(conf[i])))
        out.append(preds)
    return out


def train(weights, yaml_p, epochs, name, a, project):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.train(data=str(yaml_p), epochs=epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                patience=a.patience, device=a.device, project=str(project), name=name, exist_ok=False,
                seed=0, deterministic=True, plots=False, fliplr=0.5, verbose=False)
    wdir = pathlib.Path(project) / name / "weights"
    best = wdir / "best.pt"
    return best if best.exists() else wdir / "last.pt"


# ---------------------------------------------------------------- main
def plan(a, post=print):
    real = labelled_frames(a.real, a.smoke)
    test = labelled_frames(a.test, a.smoke)
    syn = synth_yaml(a.synth) if a.synth else newest_synth()
    problems = []
    need = a.n_real + a.n_more
    post(f"real frames (reviewed) in {a.real}: {len(real)} (A uses {a.n_real}, D {need})")
    if len(real) < need:
        problems.append(f"need {need} reviewed real frames in {a.real}, have {len(real)}")
    post(f"test frames in {a.test}: {len(test)} (design: 200 hand-labelled frames from raw sessions)")
    if len(test) < (5 if a.smoke else 200):
        problems.append(f"need 200 labelled test frames in {a.test}/frames, have {len(test)}")
    if syn:
        post(f"synthetic set: {syn.parent} {count_images(syn)}")
    else:
        problems.append("no synthetic dataset: run studio/synth_capture.py, then studio/synth_dataset.py")
    a_set, d_set = pick_real([r for r in real], a.n_real, a.n_more)
    test_names = {n for n, _, _ in test}
    test_blocks = {b for *_, b in test}
    clash = [n for n, _, b in d_set if n in test_names or b in test_blocks]
    if clash and not a.smoke:
        problems.append(f"{len(clash)} training frames share a frame or 20 s block with the test set "
                        f"(e.g. {clash[0]}): the test set must stay unseen")
    elif clash:
        post(f"  smoke: {len(clash)} frames overlap the test set (allowed only in --smoke)")
    post("runs: A real->yolo26n | B synth->yolo26n | C real(A)->B | D real(A+more)->B; "
         f"keep the recreation if C - A >= {KEEP_MARGIN:.0%} tip accuracy within {PX:.0f} px")
    post("anticipation net (13.6, second half): not run here - needs the Prompt 6 trainer")
    for p in problems:
        post("  MISSING: " + p)
    return problems, real, test, syn, a_set, d_set


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default=str(C.DATA))
    ap.add_argument("--test", default=str(TEST))
    ap.add_argument("--synth", help="synthetic yolo folder or its dataset.yaml (default: newest data/synth/*/yolo)")
    ap.add_argument("--runs", default="ABCD")
    ap.add_argument("--n-real", type=int, default=300)
    ap.add_argument("--n-more", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=150, help="A, C, D")
    ap.add_argument("--epochs-synth", type=int, default=60, help="B")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--device", default=None, help="default: GPU 0 if there is one")
    ap.add_argument("--plan", action="store_true", help="only check the inputs")
    ap.add_argument("--smoke", action="store_true",
                    help="CPU, 1 epoch, imgsz 320, tiny sets, pre-labels allowed; output in debug/, not models/")
    a = ap.parse_args()
    if a.smoke:
        a.epochs = a.epochs_synth = 1
        a.imgsz, a.batch, a.workers, a.device = 320, 4, 0, "cpu"
        a.n_real, a.n_more = min(a.n_real, 6), min(a.n_more, 3)
    problems, real, test, syn, a_set, d_set = plan(a)
    if a.plan:
        return 1 if problems else 0
    if problems:
        sys.exit("cannot run yet (see MISSING above)")
    runs = a.runs.upper()
    if ("C" in runs or "D" in runs) and "B" not in runs:
        sys.exit("C and D start from B's weights: include B in --runs")

    import torch
    from ultralytics import __version__ as ul_version
    from ultralytics import YOLO  # noqa: F401
    C.quiet_ultralytics()
    if a.device is None:
        a.device = 0 if torch.cuda.is_available() else "cpu"
    if a.smoke:
        out = ROOT / "debug" / "compare_smoke" / time.strftime("%Y%m%d_%H%M%S")
    else:
        k = 1
        while (C.MODELS / f"synth_compare_v{k}").exists():
            k += 1
        out = C.MODELS / f"synth_compare_v{k}"
    out.mkdir(parents=True)
    work = out / "work"
    warns = []
    # datasets
    sets = {}
    for tag, frames in (("real_A", a_set), ("real_D", d_set)):
        root = subset_root(frames, a.real, work / tag)
        sets[tag], _ = B.build(root, crops=a.crops, include_unreviewed=a.smoke, post=lambda m: print("  " + m))
    gts, paths = load_test(test, warns.append)
    base = C.weight("yolo26n-pose.pt")
    results, weights, times = {}, {}, {}
    plan_runs = {"A": (base, sets["real_A"], a.epochs), "B": (base, syn, a.epochs_synth),
                 "C": (None, sets["real_A"], a.epochs), "D": (None, sets["real_D"], a.epochs)}
    for r in "ABCD":
        if r not in runs:
            continue
        w0, yaml_p, ep = plan_runs[r]
        if w0 is None:
            w0 = weights["B"]
        print(f"\n== run {r}: {pathlib.Path(yaml_p).parent.name} from {pathlib.Path(w0).name}, {ep} epochs ==")
        t0 = time.perf_counter()
        best = train(w0, yaml_p, ep, r, a, work / "runs")
        times[r] = round(time.perf_counter() - t0, 1)
        (out / r).mkdir()
        shutil.copy2(best, out / r / "best.pt")
        weights[r] = out / r / "best.pt"
        results[r] = score(gts, predict(weights[r], paths, a.imgsz, a.device))
        print(f"   tip within {PX:.0f} px: {results[r]['tip_acc_10px']}")
    verdict = None
    if "A" in results and "C" in results and results["A"]["tip_acc_10px"] is not None:
        diff = results["C"]["tip_acc_10px"] - results["A"]["tip_acc_10px"]
        verdict = {"C_minus_A": round(diff, 4), "keep_recreation": diff >= KEEP_MARGIN,
                   "rule": f"keep if C beats A by >= {KEEP_MARGIN:.0%} tip accuracy within {PX:.0f} px (design 13.6)"}
    metrics = {"made": time.strftime("%Y-%m-%d %H:%M"), "smoke": a.smoke, "args": vars(a),
               "real": str(a.real), "test": str(a.test), "synth": str(syn),
               "test_frames": len(test), "real_frames": {"A": len(a_set), "D": len(d_set)},
               "results": results, "train_seconds": times, "verdict": verdict,
               "anticipation_net": "not run: needs the Prompt 6 anticipation-net trainer (design 13.6, 2nd half)",
               "test_warnings": warns[:50],
               "env": {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ul_version,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
               "note": "smoke run: 1 epoch on tiny sets, the numbers mean nothing" if a.smoke else ""}
    C.save_json(out / "metrics.json", metrics)
    lines = [f"# Synthetic data A/B/C/D comparison ({metrics['made']})", "",
             f"Test set: {len(test)} frames in {a.test}. Real: A {len(a_set)}, D {len(d_set)} frames. Synthetic: {syn}.", "",
             "| run | tip within 10 px | all keypoints within 10 px (head..tip) | box recall | blade type | train s |",
             "| --- | --- | --- | --- | --- | --- |"]
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for r, m in results.items():
        kp = " / ".join(fmt(m["kp_acc_10px"][k]) for k in C.KPTS)
        lines.append(f"| {r} | {fmt(m['tip_acc_10px'])} | {kp} | {fmt(m['box_recall_iou50'])} | "
                     f"{fmt(m['blade_type_acc'])} | {times[r]} |")
    lines += ["", f"Verdict: {verdict}", "", "Anticipation net: not run (needs the Prompt 6 trainer)."]
    if a.smoke:
        lines.append("\nSMOKE RUN: 1 epoch on tiny sets; checks the code path only.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not a.smoke:
        shutil.rmtree(work / "runs", ignore_errors=True)       # best.pt copied; Ultralytics run dirs are big
    print("\n" + "\n".join(lines))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
