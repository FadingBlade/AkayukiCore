"""Test 60: pose/prelabel.py rules v2/v3 (confidence gating, R15 sanity rules, chest offset) and pose/prelabel_score.py.

Checks, on hand-made fighters (no GPU, no game, no model files; needs NumPy + OpenCV):
  * COCO -> body points carry the confidence they rest on (head = nose, else eyes/ears;
    chest / hips = the weaker of the pair; hands = wrists), and the points match the v1 rule;
  * gating drops only the points under their gate, with a stricter gate for the head; blades
    are gated as a whole, your own clicks (conf None) are never gated;
  * each sanity rule drops only the offending point, never the whole fighter, and a normal R15
    fighter loses nothing; sane_shapes does the same on LabelMe shapes, group by group;
  * rules v3 moves the chest down by its offset and leaves the hips alone;
  * rules v1 (no gating, no sanity) writes exactly what it wrote before;
  * prelabel_score counts kept / moved / deleted / added with the greedy nearest rule.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pose"))

import prelabel as PL  # noqa: E402
import prelabel_score as S  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


BOX = (100.0, 100.0, 200.0, 300.0)        # 100 wide, 200 tall (box height = 200 px)
GOOD = {"head": (150.0, 120.0), "chest": (150.0, 170.0), "hips": (150.0, 230.0),
        "left_hand": (180.0, 200.0), "right_hand": (120.0, 200.0)}


def coco(conf=0.95, **over):
    """17 COCO keypoints for the GOOD fighter, all at conf; over: index -> conf."""
    p = np.zeros((17, 2), float)
    q = np.full(17, conf, float)
    p[0] = GOOD["head"]
    p[1:5] = GOOD["head"]
    p[5], p[6] = (130, 170), (170, 170)
    p[11], p[12] = (140, 230), (160, 230)
    p[9], p[10] = GOOD["left_hand"], GOOD["right_hand"]
    for i, c in over.items():
        q[int(i[1:])] = c
    return p, q


# ---- COCO -> body with confidences ----------------------------------------------------------
p, q = coco(k0=0.9, k5=0.8, k6=0.6, k11=0.97, k12=0.7, k9=0.55, k10=0.4)
b = PL.coco_to_body(BOX, 0.9, p, q)
check(np.allclose(b["body"]["chest"], (150, 170)) and abs(b["body_conf"]["chest"] - 0.6) < 1e-9,
      "chest = mid-shoulders, conf = the weaker shoulder")
check(abs(b["body_conf"]["hips"] - 0.7) < 1e-9, "hips conf = the weaker hip")
check(abs(b["body_conf"]["head"] - 0.9) < 1e-9, "head conf = nose conf when the nose is seen")
check(b["body"]["right_hand"] is None and b["body_conf"]["right_hand"] == 0.0,
      "a wrist under KPT_CONF (0.5) gives no hand, as in v1")
p, q = coco(k0=0.3, k1=0.8, k2=0.6, k3=0.2, k4=0.2)
b = PL.coco_to_body(BOX, 0.9, p, q)
check(b["body"]["head"] is not None and abs(b["body_conf"]["head"] - 0.7) < 1e-9,
      "no nose: head from the eyes seen, conf = their mean")

# ---- gating ---------------------------------------------------------------------------------
check(PL.GATE["head"] > max(PL.GATE[k] for k in ("left_hand", "right_hand")),
      f"head gate ({PL.GATE['head']}) is stricter than the hand gates")
p, q = coco(k0=PL.GATE["head"] - 0.05, k9=PL.GATE["left_hand"] + 0.05)
people = [PL.coco_to_body(BOX, 0.9, p, q)]
PL.gate_people(people)
bd = people[0]["body"]
check(bd["head"] is None, "head under its gate is dropped")
check(bd["left_hand"] is not None and bd["chest"] is not None and bd["hips"] is not None,
      "points over their gates stay")
gate = dict(PL.GATE, blade=0.7, own=0.5)
en = [((1, 1), (2, 2), "BladeNet 0.69", 0.69), ((3, 3), (4, 4), "BladeNet 0.71", 0.71),
      ((5, 5), (6, 6), "labels.json (you)", None)]
en2, own2 = PL.gate_blades(en, ((7, 7), (8, 8), "BladeNet (your blade)", 0.4), gate)
check([e[2] for e in en2] == ["BladeNet 0.71", "labels.json (you)"],
      "enemy blades under the blade gate go (hilt + tip together); your clicks always stay")
check(own2 is None, "own blade under the own gate goes")
_, own3 = PL.gate_blades([], ((7, 7), (8, 8), "labels.json (you)", None), gate)
check(own3 is not None, "your own clicked blade is never gated")

# ---- sanity rules ---------------------------------------------------------------------------
body, dropped = PL.sane_body(GOOD, BOX)
check(dropped == [] and all(body[k] is not None for k in GOOD), "a normal R15 fighter keeps every point")


def only(bad, label, rule_word):
    body, dropped = PL.sane_body(dict(GOOD, **bad), BOX)
    gone = [k for k, v in body.items() if v is None]
    ok = gone == [label] and len(dropped) == 1 and rule_word in dropped[0][1]
    check(ok, f"{rule_word}: only {label} is dropped (got {gone}, {dropped})")


only({"head": (150.0, 200.0)}, "head", "head not above chest")             # head under the chest
only({"hips": (150.0, 150.0)}, "hips", "hips not below chest")             # hips over the chest
only({"head": (150.0, 165.0)}, "head", "head-chest distance")              # head on top of the chest
only({"head": (150.0, 40.0)}, "head", "outside box")                       # far above the box
only({"hips": (150.0, 296.0)}, "hips", "chest-hips distance")              # 0.63 box heights down
only({"left_hand": (195.0, 295.0)}, "left_hand", "hand out of reach")      # in the box, 0.67 away
only({"right_hand": (20.0, 200.0)}, "right_hand", "outside box")
body, dropped = PL.sane_body(dict(GOOD, head=(190.0, 175.0)), BOX)       # 5 px under the chest, to the side
check(body["head"] is not None, f"order rule has slack ({PL.SANE['order_tol']} box heights)")
body, _ = PL.sane_body(dict(GOOD, chest=None, head=(150.0, 260.0)), BOX)
check(body["head"] is None and body["hips"] is not None, "no chest: head must still be above the hips")
body, _ = PL.sane_body(dict(GOOD, chest=None, left_hand=(150.0, 200.0)), BOX)
check(body["left_hand"] is not None, "no chest: hands are measured from the box centre")

shapes = PL.build_shapes([{"box": np.array(BOX), "conf": 0.9, "body": dict(GOOD, head=(150.0, 200.0))},
                          {"box": np.array((300.0, 100.0, 400.0, 300.0)), "conf": 0.8,
                           "body": {k: (v[0] + 200, v[1]) for k, v in GOOD.items()}}],
                         [((150, 160), (150, 60), "BladeNet 0.80", 0.8)], None, 640, 360)
kept, dropped = PL.sane_shapes(shapes)
check(dropped == [(1, "head", "head not above chest")],
      f"sane_shapes: only fighter 1's bad head is dropped ({dropped})")
check(len(kept) == len(shapes) - 1 and sum(s["label"] == "fighter_unknown" for s in kept) == 2
      and sum(s["label"] in ("hilt", "tip") for s in kept) == 2,
      "sane_shapes keeps both boxes, the other fighter and the blade")

# ---- rules v3: torso offset -----------------------------------------------------------------
people = [{"box": np.array(BOX), "conf": 0.9, "body": dict(GOOD, head=None)}]
PL.offset_torso(people, {"chest": 0.13, "hips": 0.0})
bd = people[0]["body"]
check(np.allclose(bd["chest"], (150.0, 170.0 + 0.13 * 200)), "v3 moves the chest 0.13 box heights down")
check(np.allclose(bd["hips"], GOOD["hips"]) and bd["head"] is None, "hips (offset 0) and missing points are left alone")
check(PL.TORSO_OFFSET["chest"] > 0 and PL.TORSO_OFFSET["hips"] == 0.0, "default offsets: chest down, hips unchanged")
body, dropped = PL.sane_body(bd, BOX)
check(dropped == [], "a v3 chest still passes the sanity rules on a normal fighter")

# ---- v1 unchanged ---------------------------------------------------------------------------
p, q = coco(k0=0.55, k10=0.52)
v1 = PL.build_shapes([PL.coco_to_body(BOX, 0.9, p, q)], [((1, 1), (2, 2), "BladeNet 0.55", 0.55)],
                     ((3, 3), (4, 4), "BladeNet (your blade)", 0.9), 640, 360)
labels = sorted(s["label"] for s in v1)
check(labels == sorted(["fighter_unknown", "head", "chest", "hips", "left_hand", "right_hand",
                        "hilt", "tip", "hilt", "tip"]),
      "v1 path (no gating, no sanity) writes every point, as before")
check(all(s["description"] in ("pose model 0.90", "BladeNet 0.55", "BladeNet (your blade)") for s in v1),
      "descriptions keep the old format (the label tool reads them)")
check(sum(s["group_id"] == PL.OWN_GROUP for s in v1) == 2, "own blade still goes in group 99")

# ---- scoring --------------------------------------------------------------------------------
check(S.match([(0, 0), (100, 0), (500, 500)], [(5, 0), (130, 0), (900, 900), (0, 50)]) == (1, 2, 0, 1),
      "score: kept < 15 px, moved >= 15 px, the rest added")
check(S.match([(0, 0), (1, 1)], [(0, 0)]) == (1, 0, 1, 0), "score: an unmatched pre point is deleted")
t = S.score({"a": {"shapes": shapes}}, {"a": {"shapes": kept}})
# greedy in file order (the 11 Dec baseline rule): fighter 1's head comes first and takes the
# only head left, 200 px away, so fighter 2's head counts as deleted
check(t["head"]["pre"] == 2 and t["head"]["kept"] == 0 and t["head"]["moved"] == 1
      and t["head"]["deleted"] == 1 and t["chest"]["kept"] == 2, "score: per-label totals, greedy in file order")

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
