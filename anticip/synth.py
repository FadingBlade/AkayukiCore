#!/usr/bin/env python3
"""Synthetic sessions shaped like recorder v2 + Prompt 3c's pose.npz + Prompt 4's hud.npz.

PIPELINE PROOF ONLY. The crops are flat drawings (blocky body, grey blade), not game frames, and
the numbers a model reaches on them say nothing about the real game. They exist so the labeller,
the dataset builder, training and the encoder comparison run end to end before 3c and 4 land.

Per session folder (debug/anticip_synth/<name>/):
    states.npz  meta.json  clips/clips_000.tar + index.json      (recorder v2 layout)
    pose.npz    hud.npz                                           (anticip/interfaces.py layout)
    truth.json  the generator's own swings (zone, outcome, contact reading), to check the labeller

    python -m anticip.synth --sessions 4 --swings 70
    python -m anticip.synth --blades          opponents with different swords + your three styles

--blades (anticip/blades.py proof): each session has 4 opponents in a row (Katana, Tachi, Tanto, Iai), with a
gap of 2.7 s between them, and is tagged with one of your styles (blades.json, like a hand tag). Per sword:
blade length (Tanto 0.6, Katana 1.2, Tachi 1.55 body heights), timing (Tanto quick, Tachi slow), Iai's blade is
sheathed until the cut, and, on purpose, the SAME pull-back means a DIFFERENT zone per sword. That last part
is a stress test, not a game fact: it is the case where one mixed model must blur and a sword-aware one need
not. Without --blades the sessions are exactly the old ones.
"""
import argparse
import io
import json
import pathlib
import sys
import tarfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from anticip.common import CLIP_WIN, CROP, K, SYNTH_DIR, ZONES  # noqa: E402
from anticip.interfaces import save_npz  # noqa: E402

KEY_NAMES = ["w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "g", "r", "z", "mouse_left", "mouse_right"]
VIS_COLS = ["en_seen", "en_turn_peak", "thr_count", "clash", "hit", "death"]
W, H = 2560, 1440
HZ = 30.0
SIDE = int(CLIP_WIN * H)                     # crop window, pixels (432)

# your fighter (left) and the opponent (right), game-area pixels
ME = np.array([[1050, 560], [1050, 680], [1050, 860], [960, 760], [1140, 760], [1180, 700], [1300, 600]], float)
OPP0 = np.array([[1400, 560], [1400, 680], [1400, 860], [1460, 760], [1340, 760], [1330, 720], [1250, 640]], float)
# --blades: per opponent sword (length in head-to-hips heights, pull / arc readings, zone -> pull-back pose used)
SWORDS = {
    "katana": {"len": 1.20, "pull": (4, 10), "arc": (3, 7), "pull_of": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}},
    "tachi": {"len": 1.55, "pull": (7, 13), "arc": (5, 9), "pull_of": {1: 2, 2: 1, 3: 4, 4: 3, 5: 5}},
    "tanto": {"len": 0.60, "pull": (3, 6), "arc": (2, 4), "pull_of": {1: 5, 2: 3, 3: 2, 4: 4, 5: 1}},
    "iai": {"len": 1.20, "pull": (4, 9), "arc": (2, 5), "pull_of": {1: 4, 2: 5, 3: 1, 4: 2, 5: 3}, "sheathed": True},
}
OWN_STYLES = ("katana", "iai", "tachi")
GAP = 80                                       # readings with no opponent between two opponents (2.7 s)
TARGETS = {1: (1055, 560), 2: (1055, 760), 3: (975, 755), 4: (1135, 755), 5: (1060, 1000)}
# where the blade is pulled back to before each zone: the tell the net has to read
PULL = {1: (1470, 470), 2: (1520, 690), 3: (1430, 540), 4: (1500, 860), 5: (1450, 950)}


def _draw(opp, box, bg, rng, blade=True):
    """96x96 RGB crop of the opponent (opp: [7, 2] pixels) inside box (x0, y0, side); blade=False: sheathed"""
    x0, y0, s = box
    k = CROP / s
    img = np.empty((CROP, CROP, 3), np.uint8)
    img[:] = bg
    noise = rng.integers(-12, 13, (CROP, CROP, 1))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    p = lambda q: (int(round((q[0] - x0) * k)), int(round((q[1] - y0) * k)))
    dark = (40, 38, 45)
    cv2.line(img, p(opp[K["chest"]]), p(opp[K["hips"]]), dark, max(1, int(70 * k)))
    cv2.line(img, p(opp[K["hips"]]), p(opp[K["hips"]] + (0, 160)), (30, 30, 60), max(1, int(55 * k)))
    for hand in ("left_hand", "right_hand"):
        cv2.line(img, p(opp[K["chest"]]), p(opp[K["hilt"]] if hand == "left_hand" else opp[K[hand]]),
                 (60, 55, 70), max(1, int(26 * k)))
    cv2.circle(img, p(opp[K["head"]]), max(1, int(30 * k)), (215, 180, 150), -1)
    if blade:
        cv2.line(img, p(opp[K["hilt"]]), p(opp[K["tip"]]), (205, 210, 220), max(1, int(9 * k)))
        cv2.circle(img, p(opp[K["hilt"]]), max(1, int(8 * k)), (90, 20, 20), -1)
    return img


def make_session(folder, n_swings, seed, blades=False):
    """blades: opponents with different swords + an own-style tag (see the module doc)"""
    rng = np.random.default_rng(seed)
    opp_swords = list(SWORDS) if blades else []
    own_style = OWN_STYLES[seed % len(OWN_STYLES)] if blades else None
    folder = pathlib.Path(folder)
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    bg = rng.integers(70, 190, 3)                                      # map lighting differs per session
    # ---- timeline: idle, pull-back, arc, then contact / miss / dodge
    plan = []
    gaps = []                                                          # (first, end) readings with no opponent
    i = 40
    for si in range(n_swings):
        sword = opp_swords[si * len(opp_swords) // n_swings] if blades else None
        if blades and si and sword != plan[-1]["sword"]:
            gaps.append((i, i + GAP))
            i += GAP
        idle = int(rng.integers(12, 40))
        pull = int(rng.integers(*SWORDS[sword]["pull"])) if blades else int(rng.integers(4, 10))  # 130-330 ms
        arc = int(rng.integers(*SWORDS[sword]["arc"])) if blades else int(rng.integers(3, 7))     # 100-230 ms
        zone = int(rng.integers(1, 6))
        r = rng.random()
        outcome = "contact" if r < 0.66 else ("miss" if r < 0.86 else ("dodge" if r < 0.96 else "bled_out"))
        start = i + idle
        plan.append({"pull0": start, "arc0": start + pull, "contact": start + pull + arc, "zone": zone,
                     "outcome": outcome, "sword": sword})
        i = start + pull + arc + 25
    n = i + 40
    t_ms = np.round((np.arange(n) * 1000 / HZ) + rng.normal(0, 2.0, n)).astype(np.int64)
    t_ms = np.maximum.accumulate(np.maximum(t_ms, 0))
    t_ms[0] = 0
    me = np.zeros((n, 7, 3), np.float32)
    me[:, :, :2] = ME + rng.normal(0, 2.0, (n, 7, 2))
    me[:, :, 2] = 0.9
    me[:, 5:, 2] = 0.9
    opp = np.zeros((n, 7, 3), np.float32)
    drift = np.cumsum(rng.normal(0, 1.5, (n, 2)), 0)
    drift -= drift.mean(0)
    drift = np.clip(drift, -60, 60)
    opp[:, :, :2] = OPP0[None] + drift[:, None]
    opp[:, :, 2] = 0.9
    keys = np.zeros((n, len(KEY_NAMES)), bool)
    vis = np.zeros((n, len(VIS_COLS)), np.float32)
    vis[:, 0] = 1
    blood = np.ones(n, np.float32)
    own_poise = np.full(n, 0.3, np.float32)
    opp_poise = np.full(n, 0.3, np.float32)
    opp_stag = np.zeros(n, np.uint8)
    ev = []
    truth = []
    rest_tip = OPP0[K["tip"]]
    for sw in plan:
        z = sw["zone"]
        a, b, c = sw["pull0"], sw["arc0"], sw["contact"]
        pull_pt = np.array(PULL[SWORDS[sw["sword"]]["pull_of"][z] if blades else z], float) + rng.normal(0, 18, 2)
        tgt = np.array(TARGETS[z], float) + rng.normal(0, 10, 2)
        if sw["outcome"] == "miss":                                    # out of range: they swing from too far away
            back = rng.uniform(140, 200)
            ramp = np.clip((np.arange(n) - (a - 12)) / 8, 0, 1) * np.clip(((c + 20) - np.arange(n)) / 8, 0, 1)
            drift[:, 0] += back * ramp                                 # swings never overlap, so this only
            opp[:, :, 0] += (back * ramp)[:, None]                     # moves the opponent around this one
            tgt = tgt + np.array([back, rng.normal(0, 30)])
        elif sw["outcome"] == "dodge":                                 # goes wide while you dash away
            tgt = tgt + np.array([rng.uniform(120, 200), rng.choice([-1, 1]) * rng.uniform(80, 160)])
        for j in range(a, min(n, c + 20)):
            if j < b:
                u = (j - a + 1) / (b - a)
                tip = rest_tip + u * (pull_pt - rest_tip)
            elif j <= c:
                u = (j - b + 1) / (c - b + 1)
                tip = pull_pt + (u ** 1.5) * (tgt - pull_pt)
            else:
                u = (j - c) / 20
                tip = tgt + u * (rest_tip - tgt)
            # the pull-back moves with the opponent; the target is on YOUR body (which doesn't drift)
            w_t = 0.0 if j < b else (u ** 1.5 if j <= c else 1.0 - (j - c) / 20)
            tip = tip + (1.0 - w_t) * drift[j]
            opp[j, K["tip"], :2] = tip
            opp[j, K["hilt"], :2] = opp[j, K["chest"], :2] + 0.35 * (tip - opp[j, K["chest"], :2])
            opp[j, K["left_hand"], :2] = opp[j, K["hilt"], :2]
        vis[a:c + 1, 1] = rng.uniform(6.5, 12)                         # vision's windup sign (fallback only)
        opp_poise[a:] = np.minimum(1, opp_poise[a:] + 0.08)
        t = {"pull0": a, "arc0": b, "contact_i": c, "zone": ZONES[z], "outcome": sw["outcome"]}
        if blades:
            t["opp_blade"] = sw["sword"]
        if sw["outcome"] == "contact":
            r = rng.random()
            if r < 0.15:
                kind = "clash"
                vis[c, 3] = 1                                          # clash only in the vision row (fallback path)
            elif z in (1, 2) and r < 0.6:
                kind = "killed_outright"
                ev.append((t_ms[c], kind))
            else:
                kind = "bleed_start"
                ev.append((t_ms[c], kind))
                blood[c:] = np.maximum(0.05, blood[c:] - 0.02 * np.arange(n - c) / HZ)
            t["contact"] = kind
        elif sw["outcome"] == "dodge":
            keys[b + 1:b + 3, KEY_NAMES.index("shift")] = True
        elif sw["outcome"] == "bled_out":
            ev.append((t_ms[c - 1], "bled_out"))
        truth.append(t)
        if opp_poise[c] >= 1:
            opp_stag[c:c + 30] = 1
            opp_poise[c + 30:] = 0.3
    blade_vis = np.ones(n, bool)
    if blades:
        # every reading's sword: the stretch it falls in (gaps belong to the next opponent)
        sword_at = np.empty(n, object)
        edges = [0] + [g[1] for g in gaps] + [n]
        names = [sw["sword"] for k, sw in enumerate(plan) if k == 0 or sw["sword"] != plan[k - 1]["sword"]]
        for (lo, hi), name in zip(zip(edges[:-1], edges[1:]), names):
            sword_at[lo:hi] = name
        # blade length: hilt = tip - L along (tip - chest); the tip path (and so every label) is unchanged
        height = np.abs(opp[:, K["hips"], 1] - opp[:, K["head"], 1])
        L = np.array([SWORDS[w]["len"] for w in sword_at]) * height
        d = opp[:, K["tip"], :2] - opp[:, K["chest"], :2]
        u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        opp[:, K["hilt"], :2] = opp[:, K["tip"], :2] - u * L[:, None]
        opp[:, K["left_hand"], :2] = opp[:, K["hilt"], :2]
        for w in SWORDS:                                               # Iai: sheathed except during the cut
            if SWORDS[w].get("sheathed"):
                blade_vis[sword_at == w] = False
        for sw in plan:
            if SWORDS[sw["sword"]].get("sheathed"):
                blade_vis[sw["arc0"]:sw["contact"] + 8] = True
        opp[~blade_vis, K["tip"], 2] = 0
        opp[~blade_vis, K["hilt"], 2] = 0
        for lo, hi in gaps:                                            # nobody in view
            opp[lo:hi, :, 2] = 0
            vis[lo:hi, 0] = 0
    # ---- the arrays
    save_npz(folder / "states.npz", t_ms=t_ms.astype(np.int32), t0_pc=np.float64(0), vis=vis.astype(np.float16),
             keys=np.packbits(keys, axis=1), key_names=np.array(KEY_NAMES), mouse=np.zeros((n, 2), np.int32),
             intervention=np.zeros(n, np.uint8), vis_cols=np.array(VIS_COLS),
             ev_t_ms=np.zeros(0, np.int32), ev_kind=np.zeros(0, "<U16"))
    save_npz(folder / "pose.npz", t_ms=t_ms.astype(np.int32), wh=np.array([W, H], np.int32), me=me, opp=opp)
    ev.sort()
    save_npz(folder / "hud.npz", t_ms=t_ms.astype(np.int32), blood=blood, own_poise=own_poise, opp_poise=opp_poise,
             own_stagger=np.zeros(n, np.uint8), opp_stagger=opp_stag,
             ev_t_ms=np.array([e[0] for e in ev], np.int32), ev_kind=np.array([e[1] for e in ev], "<U16"))
    # ---- clips (recorder rule: 30 readings before the swing, 15 after contact / 30 after a no-contact swing)
    index = []
    with tarfile.open(folder / "clips" / "clips_000.tar", "w") as tar:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
        for ci, sw in enumerate(plan):
            f0 = max(0, sw["pull0"] - 30)
            f1 = min(n - 1, sw["contact"] + (15 if sw["outcome"] == "contact" else 30))
            frames, boxes = [], []
            for j in range(f0, f1 + 1):
                cx, cy = (opp[j, K["tip"], :2] + opp[j, K["hilt"], :2]) / 2
                x0 = int(min(max(cx - SIDE / 2, 0), W - SIDE))
                y0 = int(min(max(cy - SIDE / 2, 0), H - SIDE))
                img = _draw(opp[j, :, :2], (x0, y0, SIDE), bg, rng, blade=bool(blade_vis[j]))
                ok, buf = cv2.imencode(".jpg", img[..., ::-1].copy(), [cv2.IMWRITE_JPEG_QUALITY, 90])  # BGR like cv2 capture
                add(f"clip_{ci:06d}/{j:07d}.jpg", buf.tobytes())
                frames.append(j)
                boxes.append([x0, y0, SIDE])
            info = {"clip": ci, "frames": frames, "boxes": boxes, "trigger": sw["pull0"], "trigger_kind": "windup",
                    "contacts": [], "end": "contact" if sw["outcome"] == "contact" else "no_contact", "size": CROP}
            add(f"clip_{ci:06d}.json", json.dumps(info).encode())
            index.append({"clip": ci, "shard": "clips_000.tar", "first": f0, "last": f1})
    (folder / "clips" / "index.json").write_text(json.dumps(index))
    meta = {"recorder": 2, "synthetic": True, "game_version": "synthetic", "control_mode": "synthetic",
            "readings": int(n), "capture": {"game_area": [0, 0, W, H], "vision_hz_target": HZ},
            "note": "anticip/synth.py: flat drawings for the pipeline proof, not game data"}
    if blades:
        meta["own_blade"] = own_style
        lo = [0] + [int(t_ms[g[1]]) for g in gaps]
        hi = lo[1:] + [int(t_ms[-1]) + 1]
        names = [sw["sword"] for k, sw in enumerate(plan) if k == 0 or sw["sword"] != plan[k - 1]["sword"]]
        (folder / "blades.json").write_text(json.dumps({"opp_ranges": [[a_, b_, w] for a_, b_, w in zip(lo, hi, names)]}))
        (folder / "blades_truth.json").write_text(json.dumps({"own": own_style, "opp_ranges": [[a_, b_, w] for a_, b_, w in
                                                                                             zip(lo, hi, names)]}))
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    (folder / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(SYNTH_DIR))
    ap.add_argument("--sessions", type=int, default=4, help="the last one is the held-out session")
    ap.add_argument("--swings", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blades", action="store_true", help="opponents with different swords + your styles")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    for s in range(a.sessions):
        name = "heldout_synth" if s == a.sessions - 1 else f"synth_{s}"
        truth = make_session(out / name, a.swings, a.seed * 100 + s, blades=a.blades)
        print(f"{name}: {len(truth)} swings -> {out / name}")


if __name__ == "__main__":
    main()
