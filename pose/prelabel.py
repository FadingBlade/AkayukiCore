#!/usr/bin/env python3
"""Pre-label sampled frames so you only correct them (Prompt 3, task 3a). Env: .venv-lab.

For every frame in <dir>/frames/ it writes <name>.json next to the image, in the LabelMe JSON
format that X-AnyLabeling (and labelme) open directly:
  * hilt + tip of every blade:
      - frames that came from data/blade_frames: YOUR clicks from labels.json;
      - all other frames: BladeNet, read the way the coach reads live (whole frame + close-ups
        around name tags), your own blade included;
  * body points (head, chest, hips, hands) + a fighter box from a large COCO pose model
    (yolo26x-pose), where it finds anything. Checked 1 Dec 2026: on Akayuki's R15 avatars it
    finds very few fighters (see docs/pose_labelling.md), so most bodies are hand-labelled.
    COCO -> ours: head = nose (or eyes/ears), chest = mid-shoulders, hips = mid-hips,
    hands = wrists.
  * a blade is put in the fighter group whose box holds its hilt; blades with no box get a group
    of their own: draw that fighter's box and body points by hand.
Pre-labelled boxes are all 'fighter_unknown': set the blade type when you check the frame.

Frames you have already corrected (their .json changed since pre-labelling) are never
overwritten. Drawings for checking by eye go to debug/pose_prelabel/<dir name>/.

    python pose/prelabel.py                       # data/pose
    python pose/prelabel.py data/pose_trial
    python pose/prelabel.py data/pose_trial --no-pose
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402

import cv2  # noqa: E402

shapes_hash = C.shapes_hash

POSE_CONF = 0.25          # pose-model boxes kept from this confidence
KPT_CONF = 0.5            # COCO keypoints used from this confidence
OWN_GROUP = 99            # group id of your own fighter (bottom centre)
COLORS = {"head": (255, 255, 0), "chest": (255, 128, 0), "hips": (255, 0, 255),
          "left_hand": (0, 255, 0), "right_hand": (0, 160, 255), "hilt": (255, 255, 255), "tip": (0, 0, 255)}




def point(label, x, y, group, src):
    return {"label": label, "points": [[round(float(x), 1), round(float(y), 1)]], "group_id": group,
            "shape_type": "point", "description": src, "difficult": False, "flags": {}}


def rect(label, x0, y0, x1, y1, group, src):
    return {"label": label, "points": [[round(float(x0), 1), round(float(y0), 1)],
                                       [round(float(x1), 1), round(float(y1), 1)]],
            "group_id": group, "shape_type": "rectangle", "description": src, "difficult": False,
            "flags": {}}


class PoseModel:
    def __init__(self, imgsz):
        from ultralytics import YOLO
        C.quiet_ultralytics()
        self.m = YOLO(str(C.weight("yolo26x-pose.pt")))
        self.imgsz = imgsz

    def __call__(self, bgr):
        r = self.m.predict(bgr, imgsz=self.imgsz if bgr.shape[1] > 1200 else 960, conf=POSE_CONF,
                           verbose=False, device=0 if C_cuda() else "cpu")[0]
        out = []
        if r.boxes is None or not len(r.boxes):
            return out
        xy = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
        for b, c, p, q in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), xy, kc):
            def avg(ids):
                ok = [i for i in ids if q[i] >= KPT_CONF]
                return p[ok].mean(0) if ok else None
            body = {"head": avg([0]) if q[0] >= KPT_CONF else avg([1, 2, 3, 4]),
                    "chest": avg([5, 6]) if q[5] >= KPT_CONF and q[6] >= KPT_CONF else None,
                    "hips": avg([11, 12]) if q[11] >= KPT_CONF and q[12] >= KPT_CONF else None,
                    "left_hand": avg([9]), "right_hand": avg([10])}
            out.append({"box": b, "conf": float(c), "body": body})
        return out


def C_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def blades_for(name, rgb, reader, labels):
    """-> (enemy blades [(hilt_xy, tip_xy, source)], own blade or None, name tags seen), in pixels"""
    h, w = rgb.shape[:2]
    r = reader.read(np.ascontiguousarray(rgb))
    tags = len(r.get("names") or [])
    if name.startswith("bf_") and name[3:] in labels:
        lab = labels[name[3:]]
        en = [((b[0] * w, b[1] * h), (b[2] * w, b[3] * h), "labels.json (you)") for b in lab.get("blades", [])]
        o = lab.get("own")
        own = ((o[0] * w, o[1] * h), (o[2] * w, o[3] * h), "labels.json (you)") if o else None
        return en, own, tags
    en = [((e["hilt"][0] * w, e["hilt"][1] * h), (e["tip"][0] * w, e["tip"][1] * h),
           f"BladeNet {e['conf']:.2f}") for e in (r.get("enemies") or [])]
    o = r.get("own")
    own = ((o["hilt"][0] * w, o["hilt"][1] * h), (o["tip"][0] * w, o["tip"][1] * h), "BladeNet (your blade)") if o else None
    return en, own, tags


def build_shapes(people, enemies, own, w, h):
    shapes, g = [], 0
    boxes = []
    for p in people:
        g += 1
        x0, y0, x1, y1 = p["box"]
        boxes.append((g, x0, y0, x1, y1))
        src = f"pose model {p['conf']:.2f}"
        shapes.append(rect("fighter_unknown", x0, y0, x1, y1, g, src))
        for k, v in p["body"].items():
            if v is not None:
                shapes.append(point(k, v[0], v[1], g, src))
    for hilt, tip, src in enemies:
        best, best_d = None, 1e9
        for gid, x0, y0, x1, y1 in boxes:
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            if x0 - mx <= hilt[0] <= x1 + mx and y0 - my <= hilt[1] <= y1 + my:
                d = abs(hilt[0] - (x0 + x1) / 2) + abs(hilt[1] - (y0 + y1) / 2)
                if d < best_d:
                    best, best_d = gid, d
        if best is None or any(s["group_id"] == best and s["label"] == "hilt" for s in shapes):
            g += 1
            best = g
        shapes.append(point("hilt", *hilt, best, src))
        shapes.append(point("tip", *tip, best, src))
    if own is not None:
        shapes.append(point("hilt", *own[0], OWN_GROUP, own[2]))
        shapes.append(point("tip", *own[1], OWN_GROUP, own[2]))
    return shapes


def draw(bgr, shapes, path):
    im = bgr.copy()
    s = 1280 / im.shape[1] if im.shape[1] > 1280 else 1.0
    if s != 1.0:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    groups = {}
    for sh in shapes:
        groups.setdefault(sh["group_id"], []).append(sh)
    for gid, ss in groups.items():
        pts = {x["label"]: (int(x["points"][0][0] * s), int(x["points"][0][1] * s)) for x in ss if x["shape_type"] == "point"}
        for x in ss:
            if x["shape_type"] == "rectangle":
                (a, b), (c, d) = x["points"]
                cv2.rectangle(im, (int(a * s), int(b * s)), (int(c * s), int(d * s)), (0, 255, 255), 2)
                cv2.putText(im, x["description"], (int(a * s), int(b * s) - 4), 0, 0.45, (0, 255, 255), 1)
        if "hilt" in pts and "tip" in pts:
            cv2.line(im, pts["hilt"], pts["tip"], (0, 0, 255) if gid != OWN_GROUP else (0, 200, 0), 2)
        for k, (x, y) in pts.items():
            cv2.circle(im, (x, y), 4, COLORS.get(k, (255, 255, 255)), -1)
        if "hilt" in pts:
            src = next(x["description"] for x in ss if x["label"] == "hilt")
            cv2.putText(im, src, (pts["hilt"][0] + 6, pts["hilt"][1] + 14), 0, 0.4, (255, 255, 255), 1)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default=str(C.DATA))
    ap.add_argument("--no-pose", action="store_true", help="skip the COCO pose model (blades only)")
    ap.add_argument("--imgsz", type=int, default=1280, help="pose-model input size for raw frames")
    a = ap.parse_args()

    root = pathlib.Path(a.dir)
    fdir = root / "frames"
    imgs = sorted(fdir.glob("*.jpg"))
    if not imgs:
        sys.exit(f"no frames in {fdir}: run pose/sample_frames.py first")
    state_p = root / "prelabel.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {"frames": {}}
    labels = json.loads((C.P.FRAMES / "labels.json").read_text(encoding="utf-8"))["frames"]
    import akayuki_vision as V
    reader = V.FrameReader()
    pose = None if a.no_pose else PoseModel(a.imgsz)
    dbg = C.P.DEBUG / "pose_prelabel" / root.name
    dbg.mkdir(parents=True, exist_ok=True)
    n_done = n_skip = n_people = n_blades = n_tags = 0
    thumbs = []
    t0 = time.perf_counter()
    for p in imgs:
        jp = p.with_suffix(".json")
        old = state["frames"].get(p.name)
        if jp.exists() and C.reviewed(jp, old):
            n_skip += 1                         # you've worked on it: leave it alone
            continue
        if C.is_heldout(p.name):
            continue
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = bgr.shape[:2]
        enemies, own, tags = blades_for(p.name, rgb, reader, labels)
        people = pose(bgr) if pose else []
        shapes = build_shapes(people, enemies, own, w, h)
        doc = {"version": "5.4.1", "flags": {"checked": False}, "shapes": shapes, "imagePath": p.name,
               "imageData": None, "imageHeight": h, "imageWidth": w}
        C.save_json(jp, doc)
        state["frames"][p.name] = {"hash": shapes_hash(shapes), "mtime_ns": jp.stat().st_mtime_ns,
                                   "people_from_pose_model": len(people),
                                   "enemy_blades": len(enemies), "own_blade": own is not None,
                                   "name_tags": tags, "when": time.strftime("%Y-%m-%d %H:%M")}
        n_done += 1
        n_people += len(people)
        n_blades += len(enemies)
        n_tags += tags
        im = draw(bgr, shapes, dbg / p.name)
        th = cv2.resize(im, (480, round(480 * im.shape[0] / im.shape[1])))
        cv2.putText(th, p.name[:40], (4, 14), 0, 0.4, (0, 255, 255), 1)
        thumbs.append(th)
    C.save_json(state_p, state)
    if thumbs:
        hh = max(t.shape[0] for t in thumbs)
        thumbs = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs]
        while len(thumbs) % 4:
            thumbs.append(np.zeros_like(thumbs[0]))
        sheet = np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)])
        cv2.imwrite(str(dbg / "_contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"pre-labelled {n_done} frames, left {n_skip} you've already worked on "
          f"({time.perf_counter() - t0:.0f} s)")
    print(f"  enemy blades (BladeNet / your labels): {n_blades}; name tags seen: {n_tags}; "
          f"fighters from the pose model: {n_people}")
    print(f"  drawings: {dbg} (contact sheet: _contact_sheet.jpg)")


if __name__ == "__main__":
    main()
