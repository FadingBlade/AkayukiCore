"""Which sword each fighter uses: your style (tagged) and the opponent's sword (tagged or guessed).

Why: the six blades play very differently (docs/game_notes.md "Blades"), and you switch between three
styles yourself. One net trained on all of it mixed together learns the AVERAGE swing, and a tell that
means "head" for a Tachi can mean "legs" for a Tanto. So every reading gets two labels, and the
anticipation net can be told both (model.py cond_dim; train.py --cond):

    own_blade  [n]      your style. Tagged, never guessed: you know what you picked.
                        meta.json "own_blade" (recorder profile / coach --blade), or blades.json
    opp_blade  [n, 7]   probabilities over BLADES for the opponent you're fighting.
                        blades.json "opp" ranges win (hand tags, certain); otherwise a guess from the
                        3c pose: blade length / body height (Tanto short, Tachi long) and how often the
                        blade is sheathed between swings (Iai draws for every cut). The guess is held
                        steady per opponent stretch (split at deaths and at gaps with no opponent).
                        The guess is OFF until its thresholds are measured on your tagged sessions
                        (`measure --write` -> assets/blade_guess.json): until then untagged = "unknown".

blades.json (optional, next to meta.json; times are states.npz t_ms):
    {"own": "tachi",                                   # whole session (overrides meta.json)
     "own_ranges": [[0, 61000, "iai"], [61000, 999999, "katana"]],
     "opp_ranges": [[0, 30000, "tanto"], [30000, 90000, "tachi"]]}

Why the guess starts off: game_notes.md gives Katana 2.9-3.1 studs and Tachi 3.20-3.45 studs, so a Tachi
is only 3-19% longer than a Katana, and nothing documents the Tanto's length. Whether blade length on screen
(foreshortened, pose noise) tells them apart has to be measured, not assumed. `measure` reads the stretches
you tagged with --opp, and sets a threshold only where the tagged swords really separate; a rule without a
measured threshold is skipped (a Katana vs Tachi call may never be possible from length alone).

    python -m anticip.blades show data/sessions/<date>_<n>                       tags + the pose guess per stretch
    python -m anticip.blades tag data/sessions/<date>_<n> --own iai              your style, whole session
    python -m anticip.blades tag <session> --own katana --from-s 60 --to-s 120   ... for part of it
    python -m anticip.blades tag <session> --opp tachi --from-s 0 --to-s 45      the opponent's sword
    python -m anticip.blades measure                    length / sheathed per tagged sword, on all sessions
    python -m anticip.blades measure --write            ... and save the thresholds (turns the guess on)
(re-run the labeller afterwards: python -m anticip.labeller <session>)
"""
import argparse
import json
import pathlib
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from anticip.common import K, P  # noqa: E402

# 0 = not known. Order is part of the saved model (cond vector): append only, never reorder.
BLADES = ("unknown", "katana", "dual", "iai", "tachi", "tachi_one_hand", "tanto")
B = {b: i for i, b in enumerate(BLADES)}
NB = len(BLADES)
ALIASES = {"dual_blades": "dual", "katana_dual": "dual", "katana_iai": "iai", "one_hand": "tachi_one_hand",
           "tachi_1h": "tachi_one_hand", "": "unknown", None: "unknown"}

# blade families by length (studs, game_notes.md): the pose can only see length, not the variant
FAMILY = {"tanto": ("tanto",), "katana": ("katana", "dual", "iai"), "tachi": ("tachi", "tachi_one_hand")}

CFG = {
    # p90 of (hilt->tip) / (head->hips) over a stretch; ratios below / above these are short / long.
    # None = not measured: that rule is skipped. Real values come from `measure --write` (GUESS_FILE).
    "tanto_max_ratio": None,
    "tachi_min_ratio": None,
    "sheathed_iai": None,        # share of opponent readings with no blade seen -> leans Iai
    "min_readings": 20,          # fewer pose readings with a blade than this: no guess (unknown)
    "gap_s": 2.0,                # no opponent this long = maybe a new opponent: new stretch
    "conf": 0.3,
    "guess_weight": 0.7,         # a guess is never certain: the rest of the mass stays on "unknown"
}
THRESHOLDS = ("tanto_max_ratio", "tachi_min_ratio", "sheathed_iai")
GUESS_FILE = P.ASSETS / "blade_guess.json"     # measured thresholds (measure --write); absent = guess off
MEASURE_MIN = 3                  # tagged stretches needed on each side before a threshold is set (a setting)


def guess_cfg(path=None):
    """CFG with the measured thresholds from assets/blade_guess.json (if it exists)"""
    cfg = dict(CFG)
    p = pathlib.Path(path) if path is not None else GUESS_FILE
    try:
        saved = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    for k in THRESHOLDS:
        v = saved.get(k)
        cfg[k] = float(v) if isinstance(v, (int, float)) else None
    return cfg


def guess_on(cfg):
    return any(cfg.get(k) is not None for k in ("tanto_max_ratio", "tachi_min_ratio"))


def blade_index(name):
    name = ALIASES.get(name, name)
    if name not in B:
        raise ValueError(f"blade {name!r}: one of {BLADES[1:]}")
    return B[name]


def one_hot(idx):
    idx = np.asarray(idx, np.int64)
    out = np.zeros(idx.shape + (NB,), np.float32)
    np.put_along_axis(out, idx[..., None], 1.0, -1)
    return out


def load_tags(session):
    """meta.json own_blade + blades.json (if any) -> dict"""
    session = pathlib.Path(session)
    tags = {}
    try:
        meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
        if meta.get("own_blade"):
            tags["own"] = meta["own_blade"]
    except (OSError, ValueError):
        pass
    p = session / "blades.json"
    if p.exists():
        tags.update(json.loads(p.read_text(encoding="utf-8")))
    return tags


def _ranges(t_ms, ranges, out):
    for t0, t1, name in ranges or ():
        out[(t_ms >= t0) & (t_ms < t1)] = blade_index(name)
    return out


def own_blade(t_ms, tags):
    """[n] int8 index into BLADES (0 = not tagged)"""
    t_ms = np.asarray(t_ms, np.int64)
    out = np.full(len(t_ms), blade_index(tags.get("own")), np.int8)
    return _ranges(t_ms, tags.get("own_ranges"), out)


def stretches(t_ms, opp_seen, ev_t=(), ev_kind=(), gap_s=CFG["gap_s"]):
    """[n] stretch id: a new one after a death or after gap_s with no opponent in view"""
    t_ms = np.asarray(t_ms, np.int64)
    n = len(t_ms)
    cut = np.zeros(n, bool)
    last = None
    for i in np.flatnonzero(opp_seen):
        if last is not None and t_ms[i] - t_ms[last] > gap_s * 1000:
            cut[i] = True
        last = i
    for t, k in zip(ev_t, ev_kind):
        if k in ("killed_outright", "bled_out"):
            j = int(np.searchsorted(t_ms, t, side="right"))
            if j < n:
                cut[j] = True
    return np.cumsum(cut).astype(np.int32)


def evidence(opp, cfg=CFG):
    """opponent pose rows [m, 7, 3] of ONE stretch -> evidence dict (readings, length ratio p90, sheathed
    share), no guess. What `measure` collects per tagged sword."""
    o = np.asarray(opp, np.float64).reshape(-1, len(K), 3)
    conf = np.nan_to_num(o[:, :, 2])
    ok = lambda k: np.isfinite(o[:, K[k], :2]).all(1) & (conf[:, K[k]] >= cfg["conf"])
    body = ok("head") & ok("hips")
    blade = body & ok("tip") & ok("hilt")
    ev = {"body_readings": int(body.sum()), "blade_readings": int(blade.sum())}
    if blade.sum() >= cfg["min_readings"]:
        h = np.abs(o[blade, K["hips"], 1] - o[blade, K["head"], 1])
        ln = np.linalg.norm(o[blade, K["tip"], :2] - o[blade, K["hilt"], :2], axis=1)
        ev["len_ratio_p90"] = round(float(np.percentile(ln / np.maximum(h, 1e-6), 90)), 3)  # least foreshortened
        ev["sheathed_share"] = round(float(1 - blade.sum() / max(body.sum(), 1)), 3)
    return ev


def guess_from_pose(opp, cfg=None):
    """opponent pose rows [m, 7, 3] of ONE stretch -> (probs [NB], evidence dict). Length decides the
    family; within the katana family a mostly sheathed blade leans Iai. Never certain. Only rules with a
    measured threshold are used (guess_cfg); with none measured the answer is "unknown"."""
    cfg = guess_cfg() if cfg is None else cfg
    p = np.zeros(NB, np.float32)
    ev = evidence(opp, cfg)
    if "len_ratio_p90" not in ev or not guess_on(cfg):
        if "len_ratio_p90" in ev:
            ev["guess_off"] = "thresholds not measured (python -m anticip.blades measure --write)"
        p[0] = 1
        return p, ev
    r, sheathed = ev["len_ratio_p90"], ev["sheathed_share"]
    t_lo, t_hi, t_iai = cfg["tanto_max_ratio"], cfg["tachi_min_ratio"], cfg["sheathed_iai"]
    w = cfg["guess_weight"]
    if t_lo is not None and r < t_lo:
        fam = {"tanto": 1.0}
    elif t_hi is not None and r >= t_hi:
        fam = {"tachi": 0.6, "tachi_one_hand": 0.4}
    elif t_lo is not None and t_hi is not None:       # between two measured thresholds: katana family
        if t_iai is not None and sheathed >= t_iai:
            fam = {"iai": 0.6, "katana": 0.25, "dual": 0.15}
        else:
            fam = {"katana": 0.6, "dual": 0.2, "iai": 0.2}
    else:                                             # long blade, but Katana vs Tachi not measurable
        p[0] = 1
        ev["guess_off"] = "not short; katana vs tachi length not separable on the measured sessions"
        return p, ev
    for b, q in fam.items():
        p[B[b]] = w * q
    p[0] = 1 - p.sum()
    ev["family"] = next(f for f, members in FAMILY.items() if set(fam) <= set(members))
    return p, ev


def opp_blade(t_ms, pose, tags, hud=None, cfg=None):
    """[n, NB] float32 probabilities, and a list of per-stretch evidence (for swings.json / reports)"""
    cfg = guess_cfg() if cfg is None else cfg
    t_ms = np.asarray(t_ms, np.int64)
    n = len(t_ms)
    probs = np.zeros((n, NB), np.float32)
    probs[:, 0] = 1
    info = []
    if pose is not None:
        o = pose["opp"]
        seen = np.isfinite(o[:, K["chest"], :2]).all(1) & (np.nan_to_num(o[:, K["chest"], 2]) >= cfg["conf"])
        ev_t = hud["ev_t_ms"] if hud is not None else ()
        ev_k = hud["ev_kind"] if hud is not None else ()
        sid = stretches(t_ms, seen, ev_t, ev_k, cfg["gap_s"])
        for s in np.unique(sid):
            f = sid == s
            p, ev = guess_from_pose(o[f & seen], cfg)
            probs[f] = p
            info.append({"stretch": int(s), "t0_ms": int(t_ms[f][0]), "t1_ms": int(t_ms[f][-1]), "source": "pose",
                         "guess": BLADES[int(np.argmax(p))], "p": round(float(p.max()), 2), **ev})
    tagged = _ranges(t_ms, tags.get("opp_ranges"), np.zeros(n, np.int8))
    hit = tagged > 0
    probs[hit] = one_hot(tagged[hit])
    for t0, t1, name in tags.get("opp_ranges") or ():
        info.append({"t0_ms": int(t0), "t1_ms": int(t1), "source": "tag", "guess": ALIASES.get(name, name), "p": 1.0})
    return probs, info


def session_blades(session, st, pose, hud=None, cfg=None):
    """-> {"own": [n] int8, "opp": [n, NB] float32, "opp_info": [...], "tags": {...}}"""
    tags = load_tags(session)
    opp, info = opp_blade(st["t_ms"], pose, tags, hud, cfg)
    return {"own": own_blade(st["t_ms"], tags), "opp": opp, "opp_info": info, "tags": tags}


COND_DIM = 2 * NB


def cond_vector(own_idx, opp_probs):
    """[F] own index + [F, NB] opponent probabilities -> [F, COND_DIM] float32 (model.py cond input)"""
    return np.concatenate([one_hot(own_idx), np.asarray(opp_probs, np.float32)], -1)


def measure(sessions, cfg=None, min_stretches=MEASURE_MIN):
    """length ratio and sheathed share of every stretch you tagged with --opp, per sword, and the thresholds
    that separate them. A threshold is set only when the two sides don't overlap and each has at least
    min_stretches tagged stretches; else None (that rule stays off). -> dict (what --write saves)"""
    from anticip import interfaces as I
    cfg = dict(CFG) if cfg is None else cfg
    per = {b: [] for b in BLADES[1:]}
    used = []
    for s in sessions:
        s = pathlib.Path(s)
        tags = load_tags(s)
        if not tags.get("opp_ranges"):
            continue
        st = I.load_states(s)
        try:
            pose = I.load_pose(s, len(st["t_ms"]))
        except I.WaitingFor:
            continue
        t = np.asarray(st["t_ms"], np.int64)
        for t0, t1, name in tags["opp_ranges"]:
            f = (t >= t0) & (t < t1)
            ev = evidence(pose["opp"][f], cfg)
            name = BLADES[blade_index(name)]
            if name != "unknown" and "len_ratio_p90" in ev:
                per[name].append(
                    {"session": s.name, "t0_ms": int(t0), "t1_ms": int(t1), **ev})
        used.append(s.name)
    fam = {b: f for f, members in FAMILY.items() for b in members}
    ratios = lambda f: [r["len_ratio_p90"] for b, rows in per.items() if fam[b] == f for r in rows]
    sheath = lambda bs: [r["sheathed_share"] for b in bs for r in per[b]]

    def split(lo, hi):
        if len(lo) < min_stretches or len(hi) < min_stretches:
            return None, f"need {min_stretches}+ tagged stretches each side (have {len(lo)} / {len(hi)})"
        if max(lo) >= min(hi):
            return None, f"overlap: {max(lo):.3f} >= {min(hi):.3f}"
        return round((max(lo) + min(hi)) / 2, 3), f"gap {max(lo):.3f} .. {min(hi):.3f}"
    out = {"about": "opponent-sword guess thresholds measured on your tagged sessions (anticip/blades.py "
                    "measure --write). null = that rule is off: the swords overlapped or too few tags.",
           "sessions": used}
    out["tanto_max_ratio"], out["tanto_why"] = split(ratios("tanto"), ratios("katana"))
    out["tachi_min_ratio"], out["tachi_why"] = split(ratios("katana"), ratios("tachi"))
    out["sheathed_iai"], out["iai_why"] = split(sheath(("katana", "dual")), sheath(("iai",)))
    out["per_sword"] = {b: rows for b, rows in per.items() if rows}
    return out


def tag(session, own=None, opp=None, from_s=None, to_s=None):
    """add a tag to <session>/blades.json (times in seconds from the session start; none = whole session)"""
    session = pathlib.Path(session)
    p = session / "blades.json"
    tags = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    whole = from_s is None and to_s is None
    t0 = int((from_s or 0) * 1000)
    t1 = int(to_s * 1000) if to_s is not None else 10 ** 9
    if own:
        blade_index(own)
        if whole:
            tags["own"] = own
        else:
            tags.setdefault("own_ranges", []).append([t0, t1, own])
    if opp:
        blade_index(opp)
        tags.setdefault("opp_ranges", []).append([t0, t1, opp])
    p.write_text(json.dumps(tags, indent=1), encoding="utf-8")
    return tags


def main(argv=None):
    from anticip import interfaces as I
    ap = argparse.ArgumentParser(description="your style and the opponent's sword per session")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sh = sub.add_parser("show", help="tags + the pose guess per opponent stretch")
    sh.add_argument("sessions", nargs="+")
    tg = sub.add_parser("tag", help="add a tag to blades.json")
    tg.add_argument("session")
    tg.add_argument("--own", choices=BLADES[1:])
    tg.add_argument("--opp", choices=BLADES[1:])
    tg.add_argument("--from-s", type=float)
    tg.add_argument("--to-s", type=float)
    me = sub.add_parser("measure", help="length / sheathed share per tagged sword -> guess thresholds")
    me.add_argument("sessions", nargs="*", help="default: every recorder v2 session (training + held-out)")
    me.add_argument("--write", action="store_true", help=f"save the thresholds to {GUESS_FILE.name} (turns the guess on)")
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        from anticip import labeller as L
        res = measure(a.sessions or L.v2_sessions())
        for b, rows in res["per_sword"].items():
            r = [x["len_ratio_p90"] for x in rows]
            print(f"{b:15s} {len(rows):3d} stretches  length ratio {min(r):.3f}-{max(r):.3f}")
        for k, why in (("tanto_max_ratio", "tanto_why"), ("tachi_min_ratio", "tachi_why"), ("sheathed_iai", "iai_why")):
            print(f"{k}: {res[k]}  ({res[why]})")
        if a.write:
            GUESS_FILE.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(f"wrote {GUESS_FILE}; re-run the labeller to use it")
        return 0
    if a.cmd == "tag":
        if not (a.own or a.opp):
            ap.error("give --own and/or --opp")
        print(json.dumps(tag(a.session, a.own, a.opp, a.from_s, a.to_s)))
        return 0
    for s in a.sessions:
        st = I.load_states(s)
        try:
            pose = I.load_pose(s, len(st["t_ms"]))
        except I.WaitingFor as w:
            pose = None
            print(f"{pathlib.Path(s).name}: no pose ({w}); tags only")
        try:
            hud = I.load_hud(s, st)
        except I.WaitingFor:
            hud = None
        bl = session_blades(s, st, pose, hud)
        own = {BLADES[k]: int(c) for k, c in zip(*np.unique(bl["own"], return_counts=True))}
        print(f"{pathlib.Path(s).name}: your style per reading {own}")
        for r in bl["opp_info"]:
            print("  ", json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
