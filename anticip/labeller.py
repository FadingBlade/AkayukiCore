#!/usr/bin/env python3
"""Auto-labeller for the anticipation net (design 5.2, gap report task 6a, Prompt 6).

Per recorder-v2 reading (states.npz row) it writes:
    swing     the opponent's blade is on its way to you (tip closing in fast; + the pull-back before it)
    zone      threatened zone of your fighter (anticip.common.ZONES); 0 = no swing, -1 = unknown
    tti_s     seconds to the contact of this swing (NaN outside attack frames)
    miss      the swing ended with no contact (replaces the old "feint")
    mask      False = leave this frame out of swing-level training (a swing you dashed away from, or one
              cut off by your death from bleeding: what it would have done is unknown)
    path      opponent tip at +0..150 ms (9 points), relative to its chest now, in crop sides
    own_blade / opp_blade   your style and the opponent's sword (anticip/blades.py: tags, else a pose guess);
              every swing and death in swings.json carries both, and the summary is split by sword

Contacts follow the game (docs/game_notes.md): bleed_start, killed_outright (zone forced to head or
torso) and clash end a swing; bled_out is the result of earlier wounds, so a swing it cuts off is
masked, not a miss. Dash masking covers the whole swing (test 9c logic).

    python -m anticip.labeller data/sessions/20261205_1          (needs pose.npz + hud.npz)
    python -m anticip.labeller --all                              all recorder-v2 sessions + held-out

Inputs: anticip/interfaces.py. Output: <session>/labels.npz + swings.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from anticip import blades as BL  # noqa: E402
from anticip import interfaces as I  # noqa: E402
from anticip.common import (CLIP_WIN, CONTACT_KINDS, K, LABELLER_VERSION, LETHAL_ZONES, PATH_MS,  # noqa: E402
                            PATH_STEPS, TERMINAL_KINDS, Z, ZONES, HELDOUT, SESSIONS)

# defaults; every one is a guess until checked against 10 hand-marked contacts (task 6a)
CFG = {
    "approach_body_per_s": 2.0,   # swing = tip closing on your chest faster than this many opponent body heights / s
    "vis_turn": 6.0,              # fallback without pose: enemy blade turn (rad/s), = recorder WINDUP_TURN
    "gap_s": 0.07,                # close gaps up to this inside one swing (2 readings at 30/s)
    "min_s": 0.03,                # drop swings shorter than this
    "pre_s": 0.20,                # label this much pull-back before the tip starts closing in
    "grace_s": 0.15,              # a contact up to this long after the swing still belongs to it
    "dash_after_s": 0.25,         # a dash up to this long after the swing masks it (t9c: 15 frames at 60 fps)
    "horizon_s": 1.0,             # time to contact is only labelled within this horizon
    "contact_snap_s": 0.05,       # an event is put on the nearest reading if within this
    "pose_conf": 0.3,             # keypoints below this confidence count as missing
    "link_s": 120.0,              # a bled_out death is put down to the last bleed start this recent
}


# ----------------------------------------------------------------------------- core (t9c logic)
def time_to_contact_labels(swing, contact, dashed, t_s=None, fps=60, horizon_s=1.0, dash_after_s=0.25,
                           grace_s=None, unknown=None):
    """Per-frame time to contact, miss and mask. Test 9c's logic, generalised to real timestamps.

    swing, contact, dashed: bool [N]. t_s: frame times in seconds (None = i / fps).
    grace_s None: test 9c behaviour (a swing has a contact if any contact follows within the horizon).
    grace_s set:  only a contact inside the swing or up to grace_s after it belongs to the swing, and frames
                  of the swing after its contact get no time to contact.
    unknown: bool [N], e.g. bled_out / lost track: a contact-less swing touching it is masked, not a miss.
    -> tti (s, NaN = none), miss (bool), mask (bool; swing frames to train on)
    """
    swing = np.asarray(swing, bool)
    contact = np.asarray(contact, bool)
    dashed = np.asarray(dashed, bool)
    n = len(contact)
    t = np.arange(n) / fps if t_s is None else np.asarray(t_s, np.float64)
    nxt = np.full(n, np.inf)
    last = np.inf
    for i in range(n - 1, -1, -1):
        if contact[i]:
            last = t[i]
        nxt[i] = last - t[i]
    tti = np.where(nxt <= horizon_s + 1e-9, nxt, np.nan)
    miss = np.zeros(n, bool)
    mask = swing.copy()
    unknown = np.zeros(n, bool) if unknown is None else np.asarray(unknown, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, swing.astype(np.int8), 0]))
    for s, e in zip(edges[::2], edges[1::2]):              # each swing [s, e)
        if t_s is None:
            after = slice(s, min(n, e + int(round(dash_after_s * fps))))
        else:
            after = slice(s, int(np.searchsorted(t, t[e - 1] + dash_after_s, side="right")))
        if grace_s is None:
            hit = not np.isnan(tti[s:e]).all()
        else:
            end = int(np.searchsorted(t, t[e - 1] + grace_s, side="right"))
            ci = np.flatnonzero(contact[s:end])
            hit = len(ci) > 0
            if hit:
                c = s + ci[0]
                tti[c + 1:e] = np.nan                       # after its contact the swing is over
            else:
                tti[s:e] = np.nan                           # a later contact belongs to another swing
        if not hit:
            if dashed[after].any() or unknown[s:max(e, after.stop)].any():
                mask[s:e] = False                            # you dodged / died of bleeding: unknown, skip it
            else:
                miss[s:e] = True                             # a genuine miss
    return tti, miss, mask


def time_to_impact_labels(windup_active, impact, dashed, fps=60, horizon_s=1.0):
    """Test 9c's signature (design 5.2), with 'feint' now called 'miss'."""
    return time_to_contact_labels(windup_active, impact, dashed, fps=fps, horizon_s=horizon_s)


# ----------------------------------------------------------------------------- geometry
def _seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    u = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0, 1))
    return float(np.linalg.norm(p - (a + u * ab)))


def zone_of_point(me, p, allowed=None, conf=0.3):
    """Zone of your fighter (keypoints me [7, 3], pixels) nearest the point p (the opponent's tip).
    allowed: zone ids to choose from (killed_outright -> head / torso). -> zone id, or -1"""
    m = zone_margins(me, p, allowed, conf)
    return min(m, key=m.get) if m else -1


def zone_margins(me, p, allowed=None, conf=0.3):
    """{zone id: distance from p to that zone minus its radius, pixels} (<= 0 = p touches it). Zones as
    segments: head (point), torso chest-hips, arms chest-hand, legs below the hips."""
    ok = np.isfinite(me[:, :2]).all(1) & (np.nan_to_num(me[:, 2], nan=0) >= conf)
    if not (ok[K["chest"]] and ok[K["hips"]]) or not np.isfinite(p).all():
        return {}
    xy = me[:, :2]
    ch, hp = xy[K["chest"]], xy[K["hips"]]
    u = max(float(np.linalg.norm(hp - ch)), 1.0)            # torso length: the body scale
    cand = {Z["torso"]: _seg_dist(p, ch, hp) - 0.30 * u,
            Z["legs"]: _seg_dist(p, hp, hp + 1.6 * (hp - ch)) - 0.20 * u}
    if ok[K["head"]]:
        cand[Z["head"]] = float(np.linalg.norm(p - xy[K["head"]])) - 0.35 * u
    for z, k in ((Z["left_arm"], "left_hand"), (Z["right_arm"], "right_hand")):
        if ok[K[k]]:
            cand[z] = _seg_dist(p, ch, xy[K[k]]) - 0.12 * u
    if allowed is not None:
        cand = {z: d for z, d in cand.items() if z in allowed}
    return cand


# ----------------------------------------------------------------------------- swings
def body_distance(me, p):
    """[N]: distance from points p [N, 2] to your body's midline (head - chest - hips - feet), pixels"""
    ch, hp, hd = me[:, K["chest"], :2], me[:, K["hips"], :2], me[:, K["head"], :2]
    hd = np.where(np.isfinite(hd), hd, ch + (ch - hp) * 0.6)
    feet = hp + 1.6 * (hp - ch)
    best = np.full(len(p), np.inf)
    for a, b in ((hd, ch), (ch, hp), (hp, feet)):
        ab = b - a
        u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)[:, None]
        best = np.minimum(best, np.linalg.norm(p - (a + u * ab), axis=1))
    return best


def _runs(b):
    e = np.flatnonzero(np.diff(np.r_[0, b.astype(np.int8), 0]))
    return list(zip(e[::2], e[1::2]))


def _clean(raw, t, gap_s, min_s):
    b = raw.copy()
    runs = _runs(b)
    for (s0, e0), (s1, _) in zip(runs, runs[1:]):           # close short gaps
        if t[s1] - t[e0 - 1] <= gap_s + 1e-9:
            b[e0:s1] = True
    for s, e in _runs(b):                                   # drop blips
        if t[e - 1] - t[s] + 1e-9 < min_s and e - s < 2:
            b[s:e] = False
    return b


def detect_swings(st, pose, cfg=CFG):
    """bool [N]: the opponent's blade is coming at you. From pose (tip closing on your chest), or from the
    vision row's windup signs (blade turn / threat arrow) where pose is missing."""
    t = st["t_ms"] / 1000.0
    n = len(t)
    raw = np.zeros(n, bool)
    have_pose = np.zeros(n, bool)
    if pose is not None:
        me, opp = pose["me"], pose["opp"]
        good = lambda a, k: np.isfinite(a[:, K[k], :2]).all(1) & (np.nan_to_num(a[:, K[k], 2]) >= cfg["pose_conf"])
        ok = good(me, "chest") & good(me, "hips") & good(opp, "tip") & good(opp, "head") & good(opp, "hips")
        d = body_distance(me, opp[:, K["tip"], :2])
        body = np.linalg.norm(opp[:, K["hips"], :2] - opp[:, K["head"], :2], axis=1) * 2.0
        dd = np.full(n, np.nan)
        ok2 = ok[1:] & ok[:-1]
        dt = np.maximum(np.diff(t), 1e-3)
        dd[1:][ok2] = -(d[1:] - d[:-1])[ok2] / dt[ok2] / np.maximum(body[1:][ok2], 1.0)
        raw |= np.nan_to_num(dd, nan=0) > cfg["approach_body_per_s"]
        have_pose = ok
    cols = st.get("vis_cols") or []
    if "en_turn_peak" in cols:
        v = st["vis"]
        vis_sw = (v[:, cols.index("en_seen")] > 0) & ((v[:, cols.index("en_turn_peak")] > cfg["vis_turn"])
                                                    | (v[:, cols.index("thr_count")] > 0))
        raw |= vis_sw & ~have_pose
    sw = _clean(raw, t, cfg["gap_s"], cfg["min_s"])
    if cfg["pre_s"] > 0:                                    # add the pull-back before each swing
        prev_end = 0
        out = sw.copy()
        for s, e in _runs(sw):
            s2 = max(prev_end, int(np.searchsorted(t, t[s] - cfg["pre_s"], side="left")))
            out[s2:s] = True
            prev_end = e
        sw = out
    return sw


# ----------------------------------------------------------------------------- tip path
def tip_path(t_ms, opp, crop_side_px, steps=PATH_STEPS, horizon_ms=PATH_MS, conf=0.3, max_gap_ms=100):
    """[N, steps, 2]: opponent tip at t + k * horizon/(steps-1), minus its chest at t, / crop side. NaN where unknown."""
    n = len(t_ms)
    out = np.full((n, steps, 2), np.nan, np.float32)
    ok = (np.isfinite(opp[:, K["tip"], :2]).all(1) & (np.nan_to_num(opp[:, K["tip"], 2]) >= conf))
    okc = (np.isfinite(opp[:, K["chest"], :2]).all(1) & (np.nan_to_num(opp[:, K["chest"], 2]) >= conf))
    if ok.sum() < 2:
        return out
    tv = t_ms[ok].astype(np.float64)
    tip = opp[ok, K["tip"], :2].astype(np.float64)
    for k in range(steps):
        tq = t_ms + k * horizon_ms / (steps - 1)
        j = np.clip(np.searchsorted(tv, tq), 1, len(tv) - 1)
        t0, t1 = tv[j - 1], tv[j]
        inside = (tq >= tv[0]) & (tq <= tv[-1]) & (t1 - t0 <= max_gap_ms)
        w = np.clip((tq - t0) / np.maximum(t1 - t0, 1e-6), 0, 1)[:, None]
        p = tip[j - 1] * (1 - w) + tip[j] * w
        rel = (p - opp[:, K["chest"], :2]) / crop_side_px
        good = inside & okc
        out[good, k] = rel[good]
    return out


def clash_zone(me, p0, p1, allowed=None, conf=0.3):
    """Zone a clashed swing was heading for. The blades meet before the tip reaches you, so the tip at the
    clash (p1) is not on your body: follow the ray from the tip at swing start (p0) through p1, take the
    point on it nearest your body midline, and its zone. (Ported from the cloud thread's labeller, PR #1.)"""
    m1 = zone_margins(me, p1, allowed, conf)
    if not m1:
        return -1
    if min(m1.values()) <= 0 or not np.isfinite(p0).all():   # the tip already touches you: that zone
        return min(m1, key=m1.get)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return zone_of_point(me, p1, allowed, conf)
    ch = me[K["chest"], :2]
    reach = 1.5 * float(np.linalg.norm(p1 - ch)) if np.isfinite(ch).all() else 2 * L
    ks = np.linspace(0, max(reach, 1.0), 64)
    pts = p1[None] + ks[:, None] * (d / L)[None]
    dist = body_distance(np.repeat(me[None], len(pts), 0), pts)
    if not np.isfinite(dist).any():
        return zone_of_point(me, p1, allowed, conf)
    return zone_of_point(me, pts[int(np.nanargmin(dist))], allowed, conf)


# ----------------------------------------------------------------------------- one session
def _snap(t_ms, ev_t, snap_ms):
    j = np.clip(np.searchsorted(t_ms, ev_t), 1, len(t_ms) - 1)
    j = np.where(np.abs(t_ms[j - 1] - ev_t) <= np.abs(t_ms[j] - ev_t), j - 1, j)
    return np.where(np.abs(t_ms[j] - ev_t) <= snap_ms, j, -1)


def label_session(st, pose, hud, cfg=CFG):
    """states (interfaces.load_states), pose (load_pose or None), hud (load_hud) -> labels dict"""
    t_ms = st["t_ms"]
    n = len(t_ms)
    t_s = t_ms / 1000.0
    swing = detect_swings(st, pose, cfg)
    dashed = I.dashes_from_states(st)
    contact = np.zeros(n, bool)
    kind_at = np.full(n, "", "<U16")
    unknown = np.zeros(n, bool)
    ev_t, ev_k = np.asarray(hud["ev_t_ms"], np.int64), np.asarray(hud["ev_kind"])
    idx = _snap(t_ms, ev_t, cfg["contact_snap_s"] * 1000) if n > 1 and len(ev_t) else np.zeros(0, int)
    for j, k in zip(idx, ev_k):
        if j < 0:
            continue
        if k in CONTACT_KINDS:
            # killed_outright beats bleed_start beats clash on the same reading
            rank = {"killed_outright": 3, "bleed_start": 2, "clash": 1}
            if rank[k] > rank.get(kind_at[j], 0):
                kind_at[j] = k
            contact[j] = True
        elif k in TERMINAL_KINDS:
            unknown[j] = True
    tti, miss, mask = time_to_contact_labels(swing, contact, dashed, t_s=t_s, horizon_s=cfg["horizon_s"],
                                             dash_after_s=cfg["dash_after_s"], grace_s=cfg["grace_s"],
                                             unknown=unknown)
    zone = np.zeros(n, np.int8)                             # 0 = no swing
    swings = []
    H = int(pose["wh"][1]) if pose is not None else 1440
    for s, e in _runs(swing):
        end = int(np.searchsorted(t_s, t_s[e - 1] + cfg["grace_s"], side="right"))
        ci = np.flatnonzero(contact[s:end])
        rec = {"start": int(s), "end": int(e), "t0_ms": int(t_ms[s]), "t1_ms": int(t_ms[e - 1])}
        if len(ci):
            c = int(s + ci[0])
            kind = str(kind_at[c])
            z = -1
            if pose is not None:
                allowed = LETHAL_ZONES if kind == "killed_outright" else None
                tips = pose["opp"][:, K["tip"], :2]
                okt = np.flatnonzero(np.isfinite(tips[s:c + 1]).all(1))
                p0 = tips[s + okt[0]] if len(okt) else np.full(2, np.nan)
                for dj in (0, -1, 1, -2, 2):                # nearest reading with your pose + their tip
                    j = c + dj
                    if 0 <= j < n:
                        if kind == "clash":
                            z = clash_zone(pose["me"][j], p0, tips[j], allowed, cfg["pose_conf"])
                        else:
                            z = zone_of_point(pose["me"][j], tips[j], allowed, cfg["pose_conf"])
                        if z >= 0:
                            break
            zone[s:min(c + 1, e)] = z
            zone[c + 1:e] = -1
            rec.update(contact=kind, contact_i=c, contact_t_ms=int(t_ms[c]), zone=ZONES[z] if z >= 0 else None,
                       outcome="contact")
        else:
            zone[s:e] = -1
            rec.update(contact=None, outcome="miss" if miss[s] else "masked",
                       why=None if miss[s] else ("dash" if dashed[s:end].any() else "bled_out / unknown"))
        swings.append(rec)
    # deaths, for the session report (Prompt 7: "how I died"). killed_outright: the swing that did it.
    # bled_out: put down to the last bleed start before it (within link_s), i.e. the cut you bled from.
    deaths = []
    for t_ev, k in zip(ev_t, ev_k):
        if k not in ("killed_outright", "bled_out"):
            continue
        d = {"kind": str(k), "t_ms": int(t_ev), "swing": None, "cause_t_ms": None}
        if k == "killed_outright":
            src = [i for i, r in enumerate(swings) if r.get("contact") == k and abs(r["contact_t_ms"] - t_ev) <= 100]
        else:
            src = [i for i, r in enumerate(swings) if r.get("contact") == "bleed_start"
                   and 0 <= t_ev - r["contact_t_ms"] <= cfg["link_s"] * 1000]
            if not src:                                     # a bleed start outside any labelled swing
                bs = ev_t[(ev_k == "bleed_start") & (ev_t <= t_ev) & (ev_t >= t_ev - cfg["link_s"] * 1000)]
                d["cause_t_ms"] = int(bs[-1]) if len(bs) else None
        if src:
            d["swing"] = src[-1]
            d["cause_t_ms"] = swings[src[-1]]["contact_t_ms"]
            d["zone"] = swings[src[-1]].get("zone")
        deaths.append(d)
    path = tip_path(t_ms, pose["opp"], CLIP_WIN * H, conf=cfg["pose_conf"]) if pose is not None \
        else np.full((n, PATH_STEPS, 2), np.nan, np.float32)
    attack = swing & mask & ~miss & np.isfinite(tti)
    return {"t_ms": t_ms.astype(np.int32), "swing": swing, "zone": zone, "tti_s": tti.astype(np.float32),
            "miss": miss, "mask": mask, "attack": attack, "dashed": dashed, "contact": contact,
            "contact_kind": kind_at, "path": path, "swings": swings, "deaths": deaths, "labeller": LABELLER_VERSION}


def summary(lab):
    sw = lab["swings"]
    out = {"swings": len(sw), "contacts": sum(r["outcome"] == "contact" for r in sw),
           "misses": sum(r["outcome"] == "miss" for r in sw), "masked": sum(r["outcome"] == "masked" for r in sw)}
    for k in CONTACT_KINDS:
        out[k] = sum(r.get("contact") == k for r in sw)
    zs = [r.get("zone") for r in sw if r["outcome"] == "contact"]
    out["zones"] = {z: zs.count(z) for z in ZONES[1:] if zs.count(z)}
    out["zone_unknown"] = zs.count(None)
    out["deaths"] = {k: sum(d["kind"] == k for d in lab.get("deaths", [])) for k in ("killed_outright", "bled_out")}
    if sw and "opp_blade" in sw[0]:
        out["by_opp_blade"] = _split(lab, "opp_blade")
        out["by_own_blade"] = _split(lab, "own_blade")
    return out


def _split(lab, key):
    """per-sword counts: the same numbers as the summary, one row per sword (unknown included)"""
    out = {}
    for b in dict.fromkeys(r[key] for r in lab["swings"]):
        sw = [r for r in lab["swings"] if r[key] == b]
        row = {"swings": len(sw), "contacts": sum(r["outcome"] == "contact" for r in sw),
               "misses": sum(r["outcome"] == "miss" for r in sw)}
        for k in CONTACT_KINDS:
            row[k] = sum(r.get("contact") == k for r in sw)
        row["deaths"] = {k: sum(d["kind"] == k and d.get(key) == b for d in lab.get("deaths", []))
                         for k in ("killed_outright", "bled_out")}
        out[b] = row
    return out


def save_labels(session, lab):
    session = pathlib.Path(session)
    arrays = {k: v for k, v in lab.items() if isinstance(v, np.ndarray)}
    I.save_npz(session / "labels.npz", labeller=np.int32(lab["labeller"]), **arrays)
    (session / "swings.json").write_text(json.dumps({"labeller": lab["labeller"], "summary": summary(lab),
                                                     "swings": lab["swings"], "deaths": lab.get("deaths", []),
                                                     "opp_blades": lab.get("opp_blade_info", [])},
                                                    indent=1), encoding="utf-8")


def label_folder(session, cfg=CFG, need_pose=True):
    st = I.load_states(session)
    pose = None
    try:
        pose = I.load_pose(session, len(st["t_ms"]))
    except I.WaitingFor:
        if need_pose:
            raise
    hud = I.load_hud(session, st)
    lab = label_session(st, pose, hud, cfg)
    add_blades(lab, BL.session_blades(session, st, pose, hud))
    save_labels(session, lab)
    return lab


def add_blades(lab, bl):
    """own style + opponent sword per reading (anticip/blades.py) -> labels.npz, each swing and death,
    and a per-sword split of the summary (so a report can say "vs Tachi" / "as Iai")"""
    lab["own_blade"] = bl["own"]
    lab["opp_blade"] = bl["opp"]
    lab["opp_blade_info"] = bl["opp_info"]
    opp_best = np.argmax(bl["opp"], 1)
    for r in lab["swings"]:
        lab_i = r["start"]
        r["own_blade"] = BL.BLADES[int(bl["own"][lab_i])]
        r["opp_blade"] = BL.BLADES[int(opp_best[lab_i])]
        r["opp_blade_p"] = round(float(bl["opp"][lab_i].max()), 2)
    t_ms = lab["t_ms"]
    for d in lab["deaths"]:
        j = min(int(np.searchsorted(t_ms, d["t_ms"])), len(t_ms) - 1)
        d["own_blade"] = BL.BLADES[int(bl["own"][j])]
        d["opp_blade"] = BL.BLADES[int(opp_best[j])]
    return lab


def v2_sessions(include_heldout=True):
    roots = [SESSIONS] + ([HELDOUT] if include_heldout else [])
    return sorted(p.parent for r in roots if r.exists() for p in r.glob("*/states.npz"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="*", help="session folders (with states.npz, pose.npz, hud.npz)")
    ap.add_argument("--all", action="store_true", help="every recorder-v2 session in data/sessions and data/heldout")
    ap.add_argument("--no-pose", action="store_true", help="allow sessions without pose.npz (no zones, no path)")
    a = ap.parse_args(argv)
    todo = [pathlib.Path(s) for s in a.sessions] + (v2_sessions() if a.all else [])
    if not todo:
        ap.error("no sessions (give folders or --all)")
    bad = 0
    for s in todo:
        try:
            lab = label_folder(s, need_pose=not a.no_pose)
            print(f"{s.name}: {json.dumps(summary(lab))}")
        except I.WaitingFor as w:
            bad += 1
            print(f"{s.name}: {w}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
