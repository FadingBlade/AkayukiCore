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
    python pose/prelabel.py --rules v1            # the output before 11 Dec (no gating, no sanity rules)
    python pose/prelabel.py --rules v2            # gating + sanity rules, chest at mid-shoulders
    python pose/prelabel.py --out <scratch dir>   # write the jsons elsewhere, every frame, for
                                                  # scoring with pose/prelabel_score.py --pred

Rules v3 (default since 12 Dec 2026) = v2 with the chest moved down to where you put it
(TORSO_OFFSET: 0.13 fighter-box heights below the COCO shoulder midpoint).
Rules v2: a body point is written only when the pose model is sure
of it (GATE, stricter for the head) and it fits an R15 avatar (SANE: head above chest above
hips, sensible head-chest / chest-hips distances, hands within reach of the chest, points in
or near the fighter box); only the offending point is dropped, never the whole fighter.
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
            out.append(coco_to_body(b, c, p, q))
        return out


def coco_to_body(box, conf, p, q):
    """One COCO person (17 keypoints p [17, 2], confidences q [17]) -> our body points, each with
    the confidence it rests on (body_conf): head = nose (or the mean of the eyes / ears seen),
    chest = mid-shoulders and hips = mid-hips (the weaker of the two), hands = wrists."""
    def avg(ids):
        ok = [i for i in ids if q[i] >= KPT_CONF]
        return (p[ok].mean(0), float(np.mean([q[i] for i in ok]))) if ok else (None, 0.0)

    def both(i, j):
        return ((p[i] + p[j]) / 2, float(min(q[i], q[j]))) if q[i] >= KPT_CONF and q[j] >= KPT_CONF else (None, 0.0)
    parts = {"head": avg([0]) if q[0] >= KPT_CONF else avg([1, 2, 3, 4]),
             "chest": both(5, 6), "hips": both(11, 12),
             "left_hand": avg([9]), "right_hand": avg([10])}
    return {"box": np.asarray(box, float), "conf": float(conf),
            "body": {k: v[0] for k, v in parts.items()},
            "body_conf": {k: v[1] for k, v in parts.items()}}


# ---- rules v2 (11 Dec 2026): confidence gating + R15 sanity rules ---------------------------
# A missing point costs you one click; a wrong one costs a find, a drag or a delete. So v2 only
# writes a point the models are sure of and that fits an R15 avatar. --rules v1 = the old output.
# Defaults chosen 12 Dec 2026 on the 84 frames you really labelled (checked in X-AnyLabeling or
# edited after pre-labelling), against a re-run of the models (pose/prelabel_score.py). On them
# v2 cut the wrong pre-label points (moved 15 px or more, or deleted) from 139 to 83 and kept
# 199 of the 209 points v1 got right. Own blade: its score didn't separate right from wrong, so
# no gate. Small sample: re-check with pose/prelabel_score.py when you have labelled more.
GATE = {"head": 0.70, "chest": 0.90, "hips": 0.90, "left_hand": 0.65, "right_hand": 0.65,
        "blade": 0.70, "own": 0.0}
# Geometry, all as fractions of the fighter box height (screen y grows downwards). Ranges sit
# just outside what you labelled yourself (they reject 4 of your 993 body points):
SANE = {"order_tol": 0.06,            # head above chest above hips, with this much slack
        "head_chest": (0.10, 0.55),   # head-chest distance (yours: 0.17-0.52)
        "chest_hips": (0.08, 0.60),   # chest-hips distance (yours: 0.12-0.49)
        "hand_reach": 0.60,           # hand at most this far from the chest (yours: 99% < 0.53)
        "box_margin": 0.15}           # points at most this far outside their fighter box
BODY = ("head", "chest", "hips", "left_hand", "right_hand")


# Rules v3 (12 Dec 2026): where you put the chest and hips, measured from where COCO puts them,
# in fighter-box heights (+ = down). On your 84 labelled frames the chest sits a median 0.13
# below the shoulder midpoint (leave-one-frame-out: median error 33 -> 12 px, chest kept 10 ->
# 17 of 33). Your hips sit a median 0.06 above COCO's mid-hips, but too unevenly for one
# offset: applying it made them worse (median error 16 -> 19 px), so hips stay at 0.
TORSO_OFFSET = {"chest": 0.13, "hips": 0.0}


def offset_torso(people, off=TORSO_OFFSET):
    """Move chest / hips by their offset (fractions of the fighter box height, straight down on
    screen). In place, -> people. Run before the gates and sanity rules (their ranges were
    measured on your labels, i.e. on your chest)."""
    for p in people:
        bh = float(p["box"][3] - p["box"][1])
        for k in ("chest", "hips"):
            v = p["body"].get(k)
            if v is not None and off.get(k):
                p["body"][k] = np.array([v[0], v[1] + off[k] * bh], float)
    return people


def gate_people(people, gate=GATE):
    """Drop body points whose confidence is below their gate (in place, -> people)."""
    for p in people:
        bc = p.get("body_conf") or {}
        for k in BODY:
            if p["body"].get(k) is not None and bc.get(k, 1.0) < gate.get(k, 0.0):
                p["body"][k] = None
    return people


def gate_blades(enemies, own, gate=GATE):
    """Drop blades (hilt + tip together: the network scores the blade) below their gate.
    Blades you clicked yourself (labels.json: conf None) always stay."""
    enemies = [e for e in enemies if len(e) < 4 or e[3] is None or e[3] >= gate["blade"]]
    if own is not None and len(own) >= 4 and own[3] is not None and own[3] < gate["own"]:
        own = None
    return enemies, own


def sane_body(body, box, sane=SANE):
    """body {label: (x, y) or None}, box (x0, y0, x1, y1) -> (body with the points that break an
    R15 rule set to None, [(label, rule)] dropped). Only the offending point goes, never the
    whole fighter. When two points disagree, the less reliable one goes (head, then hands,
    then hips; the chest is the anchor)."""
    body = dict(body)
    dropped = []
    x0, y0, x1, y1 = [float(v) for v in box]
    bh = max(y1 - y0, 1.0)
    bw = max(x1 - x0, 1.0)

    def drop(k, why):
        if body.get(k) is not None:
            body[k] = None
            dropped.append((k, why))

    def dist(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1])) / bh
    m = sane["box_margin"]
    for k in BODY:                                   # inside or near the fighter box
        v = body.get(k)
        if v is not None and not (x0 - m * bw <= v[0] <= x1 + m * bw and y0 - m * bh <= v[1] <= y1 + m * bh):
            drop(k, "outside box")
    tol = sane["order_tol"] * bh
    h, c, hp = body.get("head"), body.get("chest"), body.get("hips")
    if h is not None and c is not None and not (h[1] < c[1] + tol):
        drop("head", "head not above chest")
    if c is not None and hp is not None and not (c[1] < hp[1] + tol):
        drop("hips", "hips not below chest")
    h, hp = body.get("head"), body.get("hips")
    if h is not None and hp is not None and c is None and not (h[1] < hp[1] + tol):
        drop("head", "head not above hips")
    c = body.get("chest")
    lo, hi = sane["head_chest"]
    if body.get("head") is not None and c is not None and not lo <= dist(body["head"], c) <= hi:
        drop("head", "head-chest distance")
    lo, hi = sane["chest_hips"]
    if body.get("hips") is not None and c is not None and not lo <= dist(c, body["hips"]) <= hi:
        drop("hips", "chest-hips distance")
    anchor = c if c is not None else ((x0 + x1) / 2, (y0 + y1) / 2)
    for k in ("left_hand", "right_hand"):
        if body.get(k) is not None and dist(body[k], anchor) > sane["hand_reach"]:
            drop(k, "hand out of reach")
    return body, dropped


def sane_shapes(shapes, sane=SANE):
    """sane_body on LabelMe shapes (any pre-label, e.g. a pre-fill): every group with a fighter
    box has its body points checked. -> (shapes without the offending points, [(group, label,
    rule)])."""
    groups = {}
    for s in shapes:
        groups.setdefault(s.get("group_id"), []).append(s)
    drop, dropped = set(), []
    for gid, ss in groups.items():
        box = next((s for s in ss if s.get("shape_type") == "rectangle"
                    and str(s.get("label", "")).startswith("fighter")), None)
        if box is None:
            continue
        xs = [q[0] for q in box["points"]]
        ys = [q[1] for q in box["points"]]
        pts = {}
        for s in ss:
            if s.get("shape_type") == "point" and s.get("label") in BODY and s["label"] not in pts:
                pts[s["label"]] = s
        body = {k: tuple(s["points"][0][:2]) for k, s in pts.items()}
        _, d = sane_body(body, (min(xs), min(ys), max(xs), max(ys)), sane)
        for k, why in d:
            drop.add(id(pts[k]))
            dropped.append((gid, k, why))
    return [s for s in shapes if id(s) not in drop], dropped


def sane_people(people, sane=SANE):
    """sane_body on every fighter (in place, -> number of points dropped)."""
    n = 0
    for p in people:
        p["body"], d = sane_body(p["body"], p["box"], sane)
        n += len(d)
    return n


def C_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def blades_for(name, rgb, reader, labels):
    """-> (enemy blades [(hilt_xy, tip_xy, source, conf)], own blade or None, name tags seen), in
    pixels. conf = the network's score of the blade (None for your own clicks)."""
    h, w = rgb.shape[:2]
    r = reader.read(np.ascontiguousarray(rgb))
    tags = len(r.get("names") or [])
    if name.startswith("bf_") and name[3:] in labels:
        lab = labels[name[3:]]
        en = [((b[0] * w, b[1] * h), (b[2] * w, b[3] * h), "labels.json (you)", None) for b in lab.get("blades", [])]
        o = lab.get("own")
        own = ((o[0] * w, o[1] * h), (o[2] * w, o[3] * h), "labels.json (you)", None) if o else None
        return en, own, tags
    en = [((e["hilt"][0] * w, e["hilt"][1] * h), (e["tip"][0] * w, e["tip"][1] * h),
           f"BladeNet {e['conf']:.2f}", float(e["conf"])) for e in (r.get("enemies") or [])]
    o = r.get("own")
    lo = getattr(getattr(reader, "blade_det", None), "last_own", None)    # the network's own-blade score
    oc = float(lo["conf"]) if isinstance(lo, dict) and lo.get("conf") is not None else None
    own = ((o["hilt"][0] * w, o["hilt"][1] * h), (o["tip"][0] * w, o["tip"][1] * h),
           "BladeNet (your blade)", oc) if o else None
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
    for hilt, tip, src, *_ in enemies:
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
    ap.add_argument("--rules", choices=("v1", "v2", "v3"), default="v3",
                    help="v3 (default): v2 + chest moved to where you put it; v2: confidence gating "
                         "+ R15 sanity rules; v1: as before 11 Dec")
    ap.add_argument("--out", help="write the jsons (and prelabel.json, drawings) to this folder "
                                  "instead of next to the frames; every frame is pre-labelled, your "
                                  "corrected files are not read or touched")
    a = ap.parse_args()

    root = pathlib.Path(a.dir)
    fdir = root / "frames"
    imgs = sorted(fdir.glob("*.jpg"))
    if not imgs:
        sys.exit(f"no frames in {fdir}: run pose/sample_frames.py first")
    out = pathlib.Path(a.out) if a.out else None
    if out is not None and out.resolve() == fdir.resolve():
        sys.exit("--out must not be the frames folder")
    state_p = (out or root) / "prelabel.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {"frames": {}}
    labels = json.loads((C.P.FRAMES / "labels.json").read_text(encoding="utf-8"))["frames"]
    import akayuki_vision as V
    reader = V.FrameReader()
    pose = None if a.no_pose else PoseModel(a.imgsz)
    dbg = (out / "debug") if out is not None else C.P.DEBUG / "pose_prelabel" / root.name
    dbg.mkdir(parents=True, exist_ok=True)
    n_done = n_skip = n_people = n_blades = n_tags = n_gated = n_insane = 0
    thumbs = []
    t0 = time.perf_counter()
    for p in imgs:
        jp = (out / p.with_suffix(".json").name) if out is not None else p.with_suffix(".json")
        old = state["frames"].get(p.name)
        if out is None and jp.exists() and C.reviewed(jp, old):
            n_skip += 1                         # you've worked on it: leave it alone
            continue
        if C.is_heldout(p.name):
            continue
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = bgr.shape[:2]
        enemies, own, tags = blades_for(p.name, rgb, reader, labels)
        people = pose(bgr) if pose else []
        if a.rules == "v3":
            offset_torso(people)
        if a.rules in ("v2", "v3"):
            before = sum(v is not None for q in people for v in q["body"].values()) + 2 * len(enemies) + 2 * (own is not None)
            gate_people(people)
            enemies, own = gate_blades(enemies, own)
            n_gated += before - sum(v is not None for q in people for v in q["body"].values()) \
                - 2 * len(enemies) - 2 * (own is not None)
            n_insane += sane_people(people)
        shapes = build_shapes(people, enemies, own, w, h)
        doc = {"version": "5.4.1", "flags": {"checked": False}, "shapes": shapes, "imagePath": p.name,
               "imageData": None, "imageHeight": h, "imageWidth": w}
        C.save_json(jp, doc)
        state["frames"][p.name] = {"rules": a.rules, "hash": shapes_hash(shapes), "mtime_ns": jp.stat().st_mtime_ns,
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
    if a.rules in ("v2", "v3"):
        print(f"  rules {a.rules}: {n_gated} points below their confidence gate and {n_insane} that broke "
              f"an R15 rule were left out (--rules v1 keeps them)")
    print(f"  drawings: {dbg} (contact sheet: _contact_sheet.jpg)")


if __name__ == "__main__":
    main()
