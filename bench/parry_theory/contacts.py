"""Blade contacts from per-frame YOLO sword tracks + HUD outcome -> contacts.json (scratch analysis).

Contact = your blade and an enemy blade within CLASH_DIST (0.025 screen widths, the coach's value) on
screen. Consecutive contact frames (gaps < 0.4 s) make one event. For each event:
  speeds over the PRE frames before the first contact frame (both blades):
    ang   blade direction turn rate, rad/s (independent of distance and of camera pan)
    tipL  tip speed in blade lengths / s (distance-normalised)
    tipW  tip speed in screen widths / s (the task's "normalised by screen size and frame rate")
  swing start: last frame before contact where the enemy blade turned slower than SWING_ON rad/s
  outcome within OUT_S after contact: taken (blood drop / red flash / death screen),
                                       dealt (own +XP feed line / kill), else none
"""
import json
import math
import pathlib
import sys

import numpy as np

CLASH_DIST = 0.025
MIN_LEN = 0.04     # screen widths: shorter blades are far away (they can't touch yours; checked by eye)
DUP = 0.015        # an "enemy" blade this close to your blade at both ends is the same blade read twice
JOIN = 0.4
PRE = 5            # frames (~167 ms at 30 fps)
SWING_ON = 3.0     # rad/s, the coach's turn threshold for a clash
OUT_S = 0.6
FEED_LAG = 0.6     # feed lines come a little after the hit


def seg_dist(p1, p2, q1, q2):
    def pt_seg(p, a, b):
        ab = b - a
        L = ab @ ab
        u = 0.0 if L == 0 else np.clip((p - a) @ ab / L, 0, 1)
        return np.linalg.norm(p - (a + u * ab))
    # segments intersect?
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    if ccw(p1, q1, q2) != ccw(p2, q1, q2) and ccw(p1, p2, q1) != ccw(p1, p2, q2):
        return 0.0
    return min(pt_seg(p1, q1, q2), pt_seg(p2, q1, q2), pt_seg(q1, p1, p2), pt_seg(q2, p1, p2))


def xy(b, ar):
    """hx hy tx ty in fractions -> hilt, tip in width units (y scaled by h/w)"""
    return np.array([b[0], b[1] * ar]), np.array([b[2], b[3] * ar])


def speeds(track, t, i0, ar):
    """peak turn rate / tip speeds of one blade over the PRE frames up to i0 (inclusive).
    track: [n, 5] with NaN where missing. Returns dict or None."""
    ang, tipL, tipW = [], [], []
    for i in range(max(1, i0 - PRE + 1), i0 + 1):
        a, b = track[i - 1], track[i]
        if np.isnan(a[0]) or np.isnan(b[0]):
            continue
        dt = t[i] - t[i - 1]
        if not 0 < dt < 0.08:
            continue
        ha, ta = xy(a, ar)
        hb, tb = xy(b, ar)
        da, db = ta - ha, tb - hb
        la, lb = np.linalg.norm(da), np.linalg.norm(db)
        if la < 1e-3 or lb < 1e-3:
            continue
        d = math.atan2(da[0] * db[1] - da[1] * db[0], da @ db)
        ang.append(abs(d) / dt)
        tw = np.linalg.norm(tb - ta) / dt
        tipW.append(tw)
        tipL.append(tw / (0.5 * (la + lb)))
    if not ang:
        return None
    return {"ang": max(ang), "tipL": max(tipL), "tipW": max(tipW), "n": len(ang)}


def enemy_track(en, i_ref, n, ar):
    """follow the enemy blade that touched at i_ref backwards/forwards by nearest hilt+tip -> [n,5]"""
    tr = np.full((n, 5), np.nan, np.float32)
    return tr


def nearest_enemy(en_row, ref, ar):
    best, bd = None, 9.0
    for b in en_row:
        if np.isnan(b[0]):
            continue
        h, tp = xy(b, ar)
        rh, rt = xy(ref, ar)
        d = min(np.linalg.norm(h - rh) + np.linalg.norm(tp - rt), np.linalg.norm(h - rt) + np.linalg.norm(tp - rh))
        if d < bd:
            best, bd = b, d
    return best, bd


def follow(en, i_ref, k_ref, lo, hi, ar, max_jump=0.08):
    tr = np.full((len(en), 5), np.nan, np.float32)
    tr[i_ref] = en[i_ref, k_ref]
    for rng in (range(i_ref - 1, lo - 1, -1), range(i_ref + 1, hi)):
        ref = en[i_ref, k_ref]
        for i in rng:
            b, d = nearest_enemy(en[i], ref, ar)
            if b is None or d > max_jump * 2:
                continue          # leave a gap; keep the last reference
            tr[i] = b
            ref = b
    return tr


def geometry(own, tr, t, i0, ar, n, POST=4):
    """crossing angle of the two blades at contact (0 = parallel, 90 = square), the enemy tip's
    direction of travel just before contact, and how your blade moved in the POST frames after it:
    tip shift (widths, screen x/y), turn (rad, + = clockwise on screen) and how close its tip got to
    the screen edge (min distance, widths)"""
    o, e = own[i0], tr[i0]
    if np.isnan(o[0]) or np.isnan(e[0]):
        return None
    oh, ot = xy(o, ar)
    eh, et = xy(e, ar)
    do, de = ot - oh, et - eh
    cross = abs(math.degrees(math.atan2(do[0] * de[1] - do[1] * de[0], do @ de)))
    cross = min(cross, 180 - cross)
    g = {"cross_deg": round(cross, 1), "own_dir_deg": round(math.degrees(math.atan2(do[1], do[0])), 1),
         "en_dir_deg": round(math.degrees(math.atan2(de[1], de[0])), 1)}
    j = next((k for k in range(i0 - 1, max(0, i0 - 4), -1) if not np.isnan(tr[k, 0])), None)
    if j is not None:
        _, pt = xy(tr[j], ar)
        v = et - pt
        g["en_tip_move_deg"] = round(math.degrees(math.atan2(v[1], v[0])), 1)
        g["en_tip_move"] = round(float(np.linalg.norm(v)), 4)
    post = [k for k in range(i0 + 1, min(n, i0 + 1 + POST)) if not np.isnan(own[k, 0])]
    if post:
        k = post[-1]
        ph, pt = xy(own[k], ar)
        dp = pt - ph
        g["own_post_dx"], g["own_post_dy"] = round(float(pt[0] - ot[0]), 4), round(float(pt[1] - ot[1]), 4)
        g["own_post_turn"] = round(math.atan2(do[0] * dp[1] - do[1] * dp[0], do @ dp), 3)
        g["own_post_frames"] = k - i0
        g["own_tip_edge"] = round(float(min(min(own[q, 2], 1 - own[q, 2], own[q, 3], 1 - own[q, 3]) for q in post)), 4)
    return g


def analyse(sw_path, hud_rows, hud_events, version, name):
    d = np.load(sw_path)
    t_abs, own, en, hw = d["t"], d["own"], d["en"], d["hw"]
    t = t_abs - t_abs[0]
    ar = hw[0] / hw[1]
    n = len(t)
    # per frame: nearest enemy blade gap to your blade
    gap = np.full(n, np.nan)
    kbest = np.full(n, -1)
    for i in range(n):
        if np.isnan(own[i, 0]):
            continue
        p1, p2 = xy(own[i], ar)
        if np.linalg.norm(p2 - p1) < MIN_LEN:
            continue
        for k in range(en.shape[1]):
            if np.isnan(en[i, k, 0]):
                continue
            q1, q2 = xy(en[i, k], ar)
            if np.linalg.norm(q2 - q1) < MIN_LEN:
                continue
            if max(np.linalg.norm(p1 - q1), np.linalg.norm(p2 - q2)) < DUP or \
                    max(np.linalg.norm(p1 - q2), np.linalg.norm(p2 - q1)) < DUP:
                continue
            g = seg_dist(p1, p2, q1, q2)
            if np.isnan(gap[i]) or g < gap[i]:
                gap[i], kbest[i] = g, k
    hit = np.where(gap <= CLASH_DIST)[0]
    # group
    groups = []
    for i in hit:
        if groups and t[i] - t[groups[-1][-1]] < JOIN:
            groups[-1].append(i)
        else:
            groups.append([i])
    # HUD outcomes (hud rows t are relative to the video's first time)
    ht = hud_rows["t"]
    blood = hud_rows["blood"].astype(int)
    red = hud_rows["red"]
    grey = hud_rows["grey"]
    poise, poise_opp = hud_rows["poise"], hud_rows["poise_opp"]
    dealt_t = [e["t"] for e in hud_events if e.get("side") == "dealt"]
    taken_ev = [e["t"] for e in hud_events if e.get("side") == "taken"]
    out = []
    for g in groups:
        i0, i1 = g[0], g[-1]
        tc = t[i0]
        k = kbest[i0]
        tr = follow(en, i0, k, max(0, i0 - 30), min(n, i0 + 10), ar)
        so = speeds(own, t, i0, ar)
        se = speeds(tr, t, i0, ar)
        # swing start: walk back while the enemy blade turns faster than SWING_ON
        start = None
        j = i0
        while j > max(1, i0 - 30):
            a, b = tr[j - 1], tr[j]
            if np.isnan(a[0]) or np.isnan(b[0]):
                break
            ha, ta = xy(a, ar)
            hb, tb = xy(b, ar)
            da, db = ta - ha, tb - hb
            dang = abs(math.atan2(da[0] * db[1] - da[1] * db[0], da @ db)) / max(t[j] - t[j - 1], 1e-3)
            if dang < SWING_ON:
                start = t[j]
                break
            j -= 1
        # outcome
        m = (ht > tc - 0.05) & (ht <= tc + OUT_S)
        mb = (ht >= tc - 0.3) & (ht < tc)
        # a hit taken: the blood bar is lower for good (median 0.3-0.8 s after < median 0.3 s before;
        # single-frame misreads 20 -> 19 -> 20 don't count), a death (grey or red-tinted screen, hud.RED_TINT,
        # for 3+ frames), or a hud "taken" event in the window
        ma = (ht >= tc + 0.3) & (ht <= tc + 0.8)
        b_before = blood[mb][blood[mb] >= 0]
        b_after = blood[ma][blood[ma] >= 0]
        drop = bool(len(b_before) and len(b_after) and np.median(b_after) < np.median(b_before) - 0.5)
        mm = (ht > tc - 0.05) & (ht <= tc + 1.0)
        died = bool((grey[mm].astype(bool) | (red[mm] > 25)).sum() >= 3)
        flash = False
        taken = drop or died or any(tc - 0.1 <= x <= tc + OUT_S for x in taken_ev)
        dealt = any(tc - 0.1 <= x <= tc + OUT_S + FEED_LAG for x in dealt_t)
        # poise change across the contact (yours and theirs), median 0.3 s before vs max 0.5 s after
        def dpo(p):
            a = p[mb]; a = a[~np.isnan(a)]
            mm = (ht > tc) & (ht <= tc + 0.5)
            c = p[mm]; c = c[~np.isnan(c)]
            return float(c.max() - np.median(a)) if len(a) and len(c) else None
        geo = geometry(own, tr, t, i0, ar, n)
        out.append({
            "session": name, "version": version, "frame": int(i0), "frame_end": int(i1), "t": round(float(tc), 3),
            "frames_touching": len(g), "gap": float(gap[i0]),
            "own": so, "enemy": se,
            "swing_to_contact": None if start is None else round(float(tc - start), 3),
            "taken": taken, "dealt": dealt, "died": died,
            "outcome": "taken" if taken else ("dealt" if dealt else "none"),
            "dpoise_own": dpo(poise), "dpoise_opp": dpo(poise_opp),
            "geo": geo,
            "own_conf": float(own[i0, 4]), "en_conf": float(en[i0, k, 4]),
        })
    return out, int((~np.isnan(own[:, 0])).sum()), int((~np.isnan(en[:, 0, 0])).sum()), n


if __name__ == "__main__":
    import glob
    S = pathlib.Path(sys.argv[1])
    ROOT = pathlib.Path(r"C:\Users\korpf\Downloads\Akayuki AI")
    vers = {"session_20261126_011156": "1.4.2", "session_20261125_195556": "1.4.2",
            "session_20261130_205123": "1.4.4", "session_20261130_210506": "1.4.4", "session_20261130_212108": "1.4.4",
            "raw_20261201_193435": "1.4.4", "raw_20261202_190229__crf14": "1.4.4", "raw_20261202_191503__crf14": "1.4.4",
            "raw_20261204_181428__crf14": "1.4.4", "session_20261204_194600": "1.4.4", "session_20261209_180429": "1.4.6"}
    allc, summ = [], []
    for sw in sorted(S.glob("out/*.swords.npz")):
        stem = sw.name.replace(".swords.npz", "")
        cands = [S / "out" / f"{stem}.hud.npz", ROOT / "data/heldout" / f"{stem}.hud.npz", ROOT / "data/video" / f"{stem}.hud.npz"]
        def loadable(c):
            try:
                np.load(c, allow_pickle=True)["rows"]
                return True
            except Exception:
                return False
        hp = next((c for c in cands if c.exists() and loadable(c)), None)
        if hp is None:
            print("no hud for", stem); continue
        ej = hp.with_name(stem + ".hud_events.json")
        ev = json.loads(ej.read_text())
        ev = ev["events"] if isinstance(ev, dict) else ev
        rows = np.load(hp, allow_pickle=True)["rows"]
        c, no, ne, n = analyse(sw, rows, ev, vers.get(stem, "?"), stem)
        summ.append({"session": stem, "version": vers.get(stem), "frames": n, "own_frames": no, "enemy_frames": ne, "contacts": len(c)})
        print(stem, n, "frames; own", no, "enemy", ne, "contacts", len(c), flush=True)
        allc += c
    (S / "contacts.json").write_text(json.dumps({"summary": summ, "contacts": allc}, indent=1, default=float))
