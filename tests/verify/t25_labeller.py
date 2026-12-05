"""Test 25: the real labeller (anticip/labeller.py, Prompt 6 task 6a).

Part 1 is the gate: test 9c's checks, run on the real labeller instead of the design's copy.
Part 2: contacts that follow the game (bleed_start, killed_outright, bled_out, clash), zones from
keypoints, miss vs dash masking, on small hand-built recorder-v2 style sessions (30 readings/s).
Runs without the game, the GPU or any model.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from anticip import labeller as L  # noqa: E402
from anticip.common import K, Z  # noqa: E402

# ----------------------------------------------------------------------------- part 1: test 9c, real labeller
n = 300
w = np.zeros(n, bool); imp = np.zeros(n, bool); d = np.zeros(n, bool)
w[10:30] = True; imp[31] = True
w[100:120] = True
w[200:220] = True; d[205:215] = True
tti, miss, mask = L.time_to_impact_labels(w, imp, d)
assert abs(tti[10] - 21 / 60) < 1e-9
assert miss[100:120].all() and not miss[10:30].any()
assert not miss[200:220].any() and not mask[200:220].any()
assert mask[10:30].all() and mask[100:120].all()
# the same with real timestamps (time-based dash window) gives the same labels
tti2, miss2, mask2 = L.time_to_contact_labels(w, imp, d, t_s=np.arange(n) / 60)
assert np.allclose(tti, tti2, equal_nan=True) and (miss == miss2).all() and (mask == mask2).all()
# with a grace window (what label_session uses): same answers here, contact at 31 is 2 frames after the swing
tti3, miss3, mask3 = L.time_to_contact_labels(w, imp, d, t_s=np.arange(n) / 60, grace_s=0.15)
assert abs(tti3[10] - 21 / 60) < 1e-9 and (miss3 == miss).all() and (mask3 == mask).all()
# grace: a contact 0.5 s after a swing does NOT belong to it -> miss (t9c's 1 s horizon would call it a hit)
w4 = np.zeros(n, bool); w4[10:30] = True; imp4 = np.zeros(n, bool); imp4[60] = True
_, m4, _ = L.time_to_contact_labels(w4, imp4, np.zeros(n, bool), t_s=np.arange(n) / 60, grace_s=0.15)
assert m4[10:30].all()
print("part 1 (t9c on the real labeller) passed: attack TTI", round(tti[10] * 1000), "ms; miss frames",
      int(miss.sum()), "; dodged swing frames masked", int((w & ~mask).sum()))

# ----------------------------------------------------------------------------- part 2: game contacts
HZ = 30
ME = np.array([[500, 300, 1], [500, 400, 1], [500, 520, 1], [430, 460, 1], [570, 460, 1],
               [np.nan, np.nan, 0], [np.nan, np.nan, 0]], np.float32)       # your fighter (pixels)
TARGET = {"head": (505, 300), "torso": (505, 460), "left_arm": (440, 455), "right_arm": (565, 455),
          "legs": (505, 640), "near_left_hand": (425, 462),
          "halfway_to_legs": (732, 450)}        # a clash stops the blade here, on its way to your legs


def session(n=90, swings=(), events=(), dash=()):
    """swings: (start, contact_frame, target) - the tip waits, then flies to target over 5 readings"""
    t_ms = np.round(np.arange(n) * 1000 / HZ).astype(np.int64)
    opp = np.tile(np.array([[900, 300, 1], [900, 400, 1], [900, 520, 1], [860, 460, 1], [940, 460, 1],
                            [880, 380, 1], [960, 260, 1]], np.float32), (n, 1, 1))
    for s, c, tgt in swings:
        p0, p1 = np.array([960, 260.0]), np.array(TARGET[tgt], float)
        for i in range(s, n):
            u = min(1.0, (i - s) / max(c - s, 1))
            opp[i, K["tip"], :2] = p0 + u * (p1 - p0) if i <= c + 3 else p1 + (i - c - 3) * np.array([8.0, -4.0])
    keys = np.zeros((n, 15), bool)
    for i in dash:
        keys[i, 4] = True
    st = {"t_ms": t_ms, "vis": np.zeros((n, 0), np.float32), "vis_cols": None, "keys": keys,
          "key_names": ["w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "g", "r", "z",
                        "mouse_left", "mouse_right"], "meta": {}}
    pose = {"t_ms": t_ms, "wh": np.array([2560, 1440]), "me": np.tile(ME, (n, 1, 1)), "opp": opp}
    hud = {"ev_t_ms": np.array([t_ms[i] for i, _ in events], np.int64),
           "ev_kind": np.array([k for _, k in events])}
    return st, pose, hud


def one(lab):
    sw = lab["swings"]
    assert len(sw) == 1, sw
    return sw[0]


# A: head slash, killed outright -> contact on the right reading, zone head, TTI counts down to it
st, pose, hud = session(swings=[(30, 35, "head")], events=[(35, "killed_outright")])
lab = L.label_session(st, pose, hud)
r = one(lab)
assert r["outcome"] == "contact" and r["contact"] == "killed_outright" and r["zone"] == "head", r
assert r["contact_i"] == 35
assert lab["attack"][31:35].all() and abs(lab["tti_s"][31] - (st["t_ms"][35] - st["t_ms"][31]) / 1000) < 1e-6
assert (lab["zone"][r["start"]:36] == Z["head"]).all()
assert r["start"] < 31, "the pull-back before the tip closes in is part of the swing"

# B: killed outright, tip nearest your left hand -> zone forced to head / torso (a limb slash can't kill)
st, pose, hud = session(swings=[(30, 35, "near_left_hand")], events=[(35, "killed_outright")])
r = one(L.label_session(st, pose, hud))
assert r["zone"] in ("head", "torso"), r
# ... the same point as a bleed start is the left arm
st, pose, hud = session(swings=[(30, 35, "near_left_hand")], events=[(35, "bleed_start")])
r = one(L.label_session(st, pose, hud))
assert r["contact"] == "bleed_start" and r["zone"] == "left_arm", r

# C: each zone from keypoints, as bleed starts
for tgt in ("torso", "left_arm", "right_arm", "legs", "head"):
    st, pose, hud = session(swings=[(30, 35, tgt)], events=[(35, "bleed_start")])
    r = one(L.label_session(st, pose, hud))
    assert r["zone"] == tgt, (tgt, r)

# D: event 1 reading late (snapped within 50 ms) still lands on its reading, inside the grace window
st, pose, hud = session(swings=[(30, 35, "right_arm")], events=[(37, "bleed_start")])
hud["ev_t_ms"] = hud["ev_t_ms"] + 10
r = one(L.label_session(st, pose, hud))
assert r["outcome"] == "contact" and r["contact_i"] == 37, r

# E: bled out while their swing was in the air, no contact -> masked, not a miss
st, pose, hud = session(swings=[(30, 35, "torso")], events=[(36, "bled_out")])
lab = L.label_session(st, pose, hud)
r = one(lab)
assert r["outcome"] == "masked" and not lab["miss"].any() and not lab["mask"][r["start"]:r["end"]].any(), r

# F: swing with no contact and no dash -> miss
st, pose, hud = session(swings=[(30, 35, "torso")])
lab = L.label_session(st, pose, hud)
r = one(lab)
assert r["outcome"] == "miss" and lab["miss"][r["start"]:r["end"]].all() and not lab["attack"].any(), r

# G: swing with no contact, you dashed -> the whole swing masked (t9c logic), incl. the frames before the dash
st, pose, hud = session(swings=[(30, 35, "torso")], dash=[36, 37])
lab = L.label_session(st, pose, hud)
r = one(lab)
assert r["outcome"] == "masked" and r["why"] == "dash" and not lab["mask"][r["start"]:r["end"]].any(), r

# H: clash -> a contact; zone = where the blade was heading
st, pose, hud = session(swings=[(30, 35, "left_arm")], events=[(35, "clash")])
r = one(L.label_session(st, pose, hud))
assert r["contact"] == "clash" and r["zone"] == "left_arm", r

# H2: a clash stops the blade halfway: the zone is where it was heading (legs), not the zone nearest
# the point where it stopped (your right arm, which is what a bleed start at that point would give)
st, pose, hud = session(swings=[(30, 35, "halfway_to_legs")], events=[(35, "clash")])
r = one(L.label_session(st, pose, hud))
assert r["contact"] == "clash" and r["zone"] == "legs", r
st, pose, hud = session(swings=[(30, 35, "halfway_to_legs")], events=[(35, "bleed_start")])
r = one(L.label_session(st, pose, hud))
assert r["zone"] == "right_arm", r

# I: killed outright and a bleed start on the same reading -> killed outright wins
st, pose, hud = session(swings=[(30, 35, "head")], events=[(35, "bleed_start"), (35, "killed_outright")])
r = one(L.label_session(st, pose, hud))
assert r["contact"] == "killed_outright", r

# J: a hit with you dashing too: the contact stands (masking is only for swings with no contact)
st, pose, hud = session(swings=[(30, 35, "legs")], events=[(35, "bleed_start")], dash=[33])
r = one(L.label_session(st, pose, hud))
assert r["outcome"] == "contact" and r["zone"] == "legs", r

# K: two swings, second one misses; tip path targets exist and point at the target
st, pose, hud = session(n=150, swings=[(30, 35, "head"), (90, 95, "legs")], events=[(35, "bleed_start")])
lab = L.label_session(st, pose, hud)
assert [r["outcome"] for r in lab["swings"]] == ["contact", "miss"], lab["swings"]
p = lab["path"][31]
assert np.isfinite(p).all() and p[-1, 0] < p[0, 0], "tip path: moves toward you (left) over 150 ms"
# L: deaths: killed outright -> its swing; bled out -> the last bleed start (the cut you bled from)
st, pose, hud = session(n=200, swings=[(30, 35, "left_arm"), (90, 95, "right_arm"), (150, 155, "head")],
                        events=[(35, "bleed_start"), (95, "bleed_start"), (130, "bled_out"), (155, "killed_outright")])
lab = L.label_session(st, pose, hud)
d = {x["kind"]: x for x in lab["deaths"]}
assert d["bled_out"]["swing"] == 1 and d["bled_out"]["zone"] == "right_arm", lab["deaths"]
assert d["killed_outright"]["swing"] == 2 and d["killed_outright"]["zone"] == "head", lab["deaths"]
assert L.summary(lab)["deaths"] == {"killed_outright": 1, "bled_out": 1}

# M: key bits as the recorder packs them (np.packbits, default bit order): Shift must come back as Shift,
# not D (audit 2026-12-05 section 2: PR 1's labeller read the bits little-endian and took dashes from D)
import tempfile  # noqa: E402
from anticip import interfaces as IF  # noqa: E402
names = ["w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "g", "r", "z", "mouse_left", "mouse_right"]
held = np.zeros((20, len(names)), bool)
held[3:6, names.index("shift")] = True
held[10:13, names.index("d")] = True
with tempfile.TemporaryDirectory() as td:
    np.savez_compressed(pathlib.Path(td) / "states.npz", t_ms=np.arange(20, dtype=np.int32) * 33,
                        t0_pc=np.float64(0), vis=np.zeros((20, 0), np.float16), keys=np.packbits(held, axis=1),
                        key_names=np.array(names), ev_t_ms=np.zeros(0, np.int32), ev_kind=np.zeros(0, "<U16"))
    st_k = IF.load_states(td)
assert (st_k["keys"] == held).all(), "key bits round-trip"
assert np.flatnonzero(IF.dashes_from_states(st_k)).tolist() == [3, 4, 5], "dash = Shift, not D"

print("part 2 (bleed_start / killed_outright / bled_out / clash, zones, miss, dash) passed:",
      L.summary(lab))
print("t25 labeller: PASS")
