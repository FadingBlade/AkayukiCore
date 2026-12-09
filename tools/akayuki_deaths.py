#!/usr/bin/env python3
"""How you die, how sure the report is, and whether you counter the opponent's swing direction.

Part of Prompt 7's report (Discord feedback 9 Dec 2026, items 1-3). Reads labelled recorder-v2
sessions (states.npz + swings.json from `python -m anticip.labeller`, plus hud.npz / pose.npz when
there) and adds three things to the coach report (tools/akayuki_coach.py write_report):

1. HOW YOU DIE: every death, killed outright vs bled out, the zone of the cut that did it (for a bled
   out death: the bleed start it came from), and what you did in the LEAD_S seconds before that cut
   (dash, wipe, staggered, poise nearly full, out of dashes, swing, kick, jump). Ranked, and split by
   your style and the opponent's sword (own_blade / opp_blade on every death, labeller 3).
2. HOW SURE: every finding says how many deaths / swings it rests on and is marked "early sign"
   (fewer than PATTERN_N) or "pattern". Under GUIDE_MIN_S of actual fighting the report adds a short
   recording guide.
3. COUNTER DIRECTION: for each opponent swing, which way your blade tip moved compared with theirs
   (opposite / same / across / no swing), per opponent sword, and what happened (clash, bleed start,
   killed outright, miss). "Opposite" = the two tips move in opposite directions ON SCREEN (cosine
   below OPPOSITE_COS). That reading of "swing the opposite way" is a guess until it's checked on
   real exchanges (see docs/how_you_die.md).

Plus an export a human coach can read without knowing the tools: a plain Markdown summary with a
timestamped list of deaths, and the same deaths as CSV.

    python tools/akayuki_deaths.py data/sessions/20261210_1             one session
    python tools/akayuki_deaths.py --recent 10                          the 10 newest labelled sessions
    python tools/akayuki_deaths.py --recent 10 --export                 + reports/coach_export_<stamp>.md/.csv

Coach mode sends no input: this only reads files. Numbers in it are counts from your own sessions;
the thresholds below are starting guesses, every one marked.
"""
import argparse
import csv
import datetime
import json
import math
import pathlib
import sys

import numpy as np

for _d in (pathlib.Path(__file__).resolve().parent, pathlib.Path(__file__).resolve().parent.parent):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import akayuki_paths as P  # noqa: E402

PATTERN_N = 10          # a finding resting on this many deaths / swings or more is a "pattern" (guess)
GUIDE_MIN_S = 600.0     # under 10 minutes of actual fighting, show the recording guide (Discord feedback)
LEAD_S = 1.5            # "what you did before": this long before the cut (guess)
WIPE_LEAD_S = 3.0       # a wipe is a long, unstoppable animation, so look further back for it (guess)
POISE_HIGH = 0.85       # poise this full counts as "nearly staggered" (stagger comes at full poise)
OPPOSITE_COS = -0.5     # tip directions within 60 deg of exactly opposite = "opposite way" (guess)
SAME_COS = 0.5          # within 60 deg of the same direction = "same way"
OWN_SWING_SPEED = 0.8   # your tip faster than this many screen heights / s = you were swinging (guess)
PRE_S = 0.20            # the labeller's pull-back before a swing (anticip.labeller CFG pre_s): skipped
                        # when reading the cut's direction, the pull-back goes the other way
FIGHT_GAP_S = 2.0       # opponent out of sight for less than this still counts as fighting

LEAD_TEXT = {"wiped": "wiped your blade (R)", "staggered": "were staggered",
             "poise_high": "had poise nearly full", "no_dashes": "had no dash left",
             "dashed": "dashed", "attacked": "swung", "kicked": "kicked", "jumped": "jumped",
             "nothing": "did none of these (stood / walked)"}
KIND_TEXT = {"killed_outright": "killed outright", "bled_out": "bled out"}
DIR_TEXT = {"opposite": "the opposite way", "across": "across theirs", "same": "the same way",
            "no_swing": "didn't swing"}


def confidence(n):
    return "pattern" if n >= PATTERN_N else "early sign"


def deaths_word(n):
    return "1 death" if n == 1 else f"{n} deaths"


def blade_name(b):
    return {"unknown": "sword unknown", "dual": "Dual blades", "tachi_one_hand": "Tachi One Hand",
            "iai": "Iai"}.get(b, str(b).capitalize())


# ----------------------------------------------------------------------------- loading
def labelled_sessions(roots=None):
    roots = roots or [P.SESSIONS]
    out = [p.parent for r in roots if pathlib.Path(r).exists() for p in pathlib.Path(r).glob("*/swings.json")]
    return sorted(out, key=lambda p: (p / "swings.json").stat().st_mtime)


def load_session(folder):
    """-> dict: name, st (anticip.interfaces.load_states), lab (swings.json), hud / pose or None"""
    from anticip import interfaces as I
    folder = pathlib.Path(folder)
    st = I.load_states(folder)
    lab = json.loads((folder / "swings.json").read_text(encoding="utf-8")) if (folder / "swings.json").exists() \
        else None
    hud = I.load_hud(folder) if (folder / "hud.npz").exists() else None
    pose = None
    if (folder / "pose.npz").exists():
        try:
            pose = I.load_pose(folder, len(st["t_ms"]))
        except ValueError:
            pose = None
    return {"name": folder.name, "dir": folder, "st": st, "lab": lab, "hud": hud, "pose": pose}


def _key(st, k):
    n = len(st["t_ms"])
    return st["keys"][:, st["key_names"].index(k)] if k in st["key_names"] else np.zeros(n, bool)


def _vcol(st, c):
    cols = st["vis_cols"] or []
    return st["vis"][:, cols.index(c)] if c in cols else None


def _window(t_ms, end_ms, lead_s):
    return slice(int(np.searchsorted(t_ms, end_ms - lead_s * 1000, side="left")),
                 int(np.searchsorted(t_ms, end_ms, side="right")))


def lead_up(s, end_ms):
    """what you did before end_ms (the cut that killed you or started the bleeding) -> list of LEAD_TEXT keys"""
    st, hud = s["st"], s["hud"]
    t = st["t_ms"]
    w = _window(t, end_ms, LEAD_S)
    out = []
    if _key(st, "r")[_window(t, end_ms, WIPE_LEAD_S)].any():
        out.append("wiped")
    stag = hud["own_stagger"][w].astype(bool).any() if hud is not None and "own_stagger" in hud else False
    v = _vcol(st, "staggered")
    if v is not None:
        stag |= bool((v[w] > 0.3).any())
    if stag:
        out.append("staggered")
    if hud is not None and "own_poise" in hud and np.nanmax(np.r_[hud["own_poise"][w], -1]) >= POISE_HIGH \
            and "staggered" not in out:
        out.append("poise_high")
    if hud is not None and "dashes" in hud:             # dash pills (optional in hud.npz)
        d = hud["dashes"][w].astype(np.float32)
        if len(d) and np.isfinite(d).any() and np.nanmin(d) <= 0:
            out.append("no_dashes")
    for k, name in (("shift", "dashed"), ("mouse_left", "attacked"), ("f", "kicked"), ("space", "jumped")):
        if _key(st, k)[w].any():
            out.append(name)
    return out or ["nothing"]


def death_records(s):
    """one dict per death in a labelled session: kind, t_ms, cause_t_ms, zone, own / opp blade, lead"""
    if s["lab"] is None:
        return []
    out = []
    for d in s["lab"].get("deaths", []):
        cause = d.get("cause_t_ms")
        end = cause if cause is not None else d["t_ms"]
        out.append({"session": s["name"], "kind": d["kind"], "t_ms": int(d["t_ms"]),
                    "cause_t_ms": cause, "zone": d.get("zone"),
                    "own_blade": d.get("own_blade", "unknown"), "opp_blade": d.get("opp_blade", "unknown"),
                    "lead": lead_up(s, end)})
    return out


def fight_seconds(s):
    """actual fighting: readings with an opponent in sight (pose or vision), gaps under FIGHT_GAP_S closed"""
    st = s["st"]
    t = st["t_ms"] / 1000.0
    seen = np.zeros(len(t), bool)
    v = _vcol(st, "en_seen")
    if v is not None:
        seen |= v > 0
    if s["pose"] is not None:
        seen |= np.isfinite(s["pose"]["opp"][:, :, 0]).any(1)
    sz = _vcol(st, "safe_zone")
    if sz is not None:
        seen &= sz <= 0.3
    idx = np.flatnonzero(seen)
    if len(idx) < 2:
        return 0.0
    dt = np.diff(t[idx])
    return float(np.sum(np.where(dt < FIGHT_GAP_S, dt, 0.0)))


# ----------------------------------------------------------------------------- counter direction
def _tips(s):
    """(own [N,2], opp [N,2]) tip positions in screen heights; NaN where unknown. Pose first, vision row else."""
    st = s["st"]
    n = len(st["t_ms"])
    own, opp = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    if s["pose"] is not None:
        H = float(s["pose"]["wh"][1])
        for arr, k in ((own, "me"), (opp, "opp")):
            p = s["pose"][k][:, 6]                      # keypoint 6 = blade tip (anticip.common.KPTS)
            ok = np.isfinite(p[:, :2]).all(1) & (np.nan_to_num(p[:, 2]) >= 0.3)
            arr[ok] = p[ok, :2] / H
    ga = (st["meta"].get("capture") or {}).get("game_area") or [0, 0, 16, 9]
    aspect = float(ga[2]) / float(ga[3]) if len(ga) == 4 and ga[3] else 16 / 9
    for arr, pre, seen in ((own, "own_tip", "own_seen"), (opp, "en_tip", "en_seen")):
        x, y, sn = _vcol(st, pre + "_x"), _vcol(st, pre + "_y"), _vcol(st, seen)
        if x is None:
            continue
        ok = ~np.isfinite(arr[:, 0]) & ((sn > 0) if sn is not None else True) & ((x != 0) | (y != 0))
        arr[ok, 0], arr[ok, 1] = x[ok] * aspect, y[ok]   # vision: fractions of width / height
    return own, opp


def _own_direction(own, t, lo, hi):
    """your fastest stretch of tip movement in rows lo..hi -> unit vector, or None (no swing)"""
    if hi - lo < 2:
        return None
    p, tt = own[lo:hi], t[lo:hi]
    v = np.diff(p, axis=0) / np.maximum(np.diff(tt), 1e-3)[:, None]
    sp = np.linalg.norm(v, axis=1)
    if not np.isfinite(sp).any() or np.nanmax(sp) < OWN_SWING_SPEED:
        return None
    k = int(np.nanargmax(sp))
    a = b = k
    while a > 0 and np.nan_to_num(sp[a - 1]) >= OWN_SWING_SPEED:
        a -= 1
    while b + 1 < len(sp) and np.nan_to_num(sp[b + 1]) >= OWN_SWING_SPEED:
        b += 1
    d = np.nansum(v[a:b + 1] * np.diff(tt)[a:b + 1, None], axis=0)
    L = float(np.linalg.norm(d))
    return d / L if L > 1e-6 else None


def _opp_direction(opp, t, lo, hi):
    ok = np.flatnonzero(np.isfinite(opp[lo:hi]).all(1))
    if len(ok) < 2:
        return None
    d = opp[lo + ok[-1]] - opp[lo + ok[0]]
    L = float(np.linalg.norm(d))
    return d / L if L > 1e-6 else None


def counter_records(s):
    """one dict per opponent swing: opp_blade, own_blade, outcome (contact kind or miss), dir (DIR_TEXT key or None)"""
    if s["lab"] is None:
        return []
    own, opp = _tips(s)
    t = s["st"]["t_ms"] / 1000.0
    out = []
    for r in s["lab"].get("swings", []):
        if r.get("outcome") == "masked":
            continue
        start, end = int(r["start"]), int(r.get("contact_i", r["end"] - 1)) + 1
        cut0 = max(start, int(np.searchsorted(t, t[start] + PRE_S)))
        od = _opp_direction(opp, t, cut0 if end - cut0 >= 2 else start, end)
        lo = int(np.searchsorted(t, t[start] - 0.1))
        if od is None:
            d = None                                    # their blade wasn't read: can't say
        elif not np.isfinite(own[lo:end]).all(1).any():
            d = None                                    # your blade wasn't read
        else:
            md = _own_direction(own, t, lo, end)
            if md is None:
                d = "no_swing"
            else:
                c = float(md @ od)
                d = "opposite" if c <= OPPOSITE_COS else ("same" if c >= SAME_COS else "across")
        out.append({"session": s["name"], "t_ms": int(r["t0_ms"]), "opp_blade": r.get("opp_blade", "unknown"),
                    "own_blade": r.get("own_blade", "unknown"),
                    "outcome": r.get("contact") or "miss", "dir": d})
    return out


# ----------------------------------------------------------------------------- findings
def _ranked(counter, total, what):
    """a cause seen in n deaths is an early sign / pattern by n itself, not by the total"""
    return [f"{what(k)}: {n} of {total} ({100 * n / total:.0f}%), {confidence(n)}"
            for k, n in sorted(counter.items(), key=lambda kv: -kv[1])]


def how_you_die(deaths):
    """-> list of report lines (no bullet), most common first"""
    n = len(deaths)
    if not n:
        return ["No deaths in the labelled sessions."]
    L = []
    kinds = {}
    for d in deaths:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    L.append(f"{deaths_word(n)}: " + ", ".join(f"{KIND_TEXT.get(k, k)} {v}" for k, v in
                                          sorted(kinds.items(), key=lambda kv: -kv[1])) + f" ({confidence(n)}).")
    causes = {}
    for d in deaths:
        z = (d["zone"] or "zone unknown").replace("_", " ")
        key = f"{KIND_TEXT.get(d['kind'], d['kind'])}, cut to the {z}" if d["zone"] else \
            f"{KIND_TEXT.get(d['kind'], d['kind'])}, zone unknown"
        if d["kind"] == "bled_out" and d["zone"]:
            key = f"bled out from a bleed start to the {z}"
        causes[key] = causes.get(key, 0) + 1
    L.append("Most common causes:")
    L += ["  " + x for x in _ranked(causes, n, str)[:5]]
    lead = {}
    for d in deaths:
        for k in d["lead"]:
            lead[k] = lead.get(k, 0) + 1
    L.append(f"In the {LEAD_S:g} s before the cut that killed you (or started the bleeding), you:")
    L += ["  " + x for x in _ranked(lead, n, lambda k: LEAD_TEXT.get(k, k))[:6]]
    for key, who in (("own_blade", "As"), ("opp_blade", "Against")):
        groups = {}
        for d in deaths:
            groups.setdefault(d[key], []).append(d)
        if len(groups) < 2 and "unknown" in groups:
            continue
        for b, ds in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            k2 = {}
            for d in ds:
                k2[d["kind"]] = k2.get(d["kind"], 0) + 1
            top_lead = {}
            for d in ds:
                for x in d["lead"]:
                    top_lead[x] = top_lead.get(x, 0) + 1
            tl = max(top_lead.items(), key=lambda kv: kv[1])
            L.append(f"{who} {blade_name(b)}: {deaths_word(len(ds))} ("
                     + ", ".join(f"{KIND_TEXT.get(k, k)} {v}" for k, v in sorted(k2.items(), key=lambda kv: -kv[1]))
                     + f"); most often you {LEAD_TEXT.get(tl[0], tl[0])} before it ({tl[1]} of {len(ds)}), "
                     f"{confidence(len(ds))}.")
    return L


def counter_summary(swings):
    """-> (lines, per-sword dict {blade: {"n", "opposite", "outcomes": {dir: {outcome: n}}}})"""
    read = [r for r in swings if r["dir"] is not None]
    if not read:
        return (["No opponent swing had both blades read (needs pose.npz or the vision tip columns)."], {})
    per = {}
    for r in read:
        p = per.setdefault(r["opp_blade"], {"n": 0, "opposite": 0, "outcomes": {}})
        p["n"] += 1
        p["opposite"] += r["dir"] == "opposite"
        oc = p["outcomes"].setdefault(r["dir"], {})
        oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
    L = [f"{len(read)} of {len(swings)} opponent swings had both blades read."]
    for b, p in sorted(per.items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"Against {blade_name(b)}: you swung the opposite way on {p['opposite']} of {p['n']} swings "
                 f"({100 * p['opposite'] / p['n']:.0f}%), {confidence(p['n'])}.")
        for d in ("opposite", "across", "same", "no_swing"):
            oc = p["outcomes"].get(d)
            if not oc:
                continue
            m = sum(oc.values())
            cut = oc.get("bleed_start", 0) + oc.get("killed_outright", 0)
            L.append(f"  when you {'swung ' if d != 'no_swing' else ''}{DIR_TEXT[d]}: {m} swings, "
                     f"clash {oc.get('clash', 0)}, cut you {cut} "
                     f"(killed outright {oc.get('killed_outright', 0)}), their miss {oc.get('miss', 0)}")
    return L, per


def counter_drill(per):
    """drill line for the sword you counter least often (needs 3+ read swings)"""
    cand = [(p["opposite"] / p["n"], b, p) for b, p in per.items() if p["n"] >= 3]
    if not cand:
        return None
    share, b, p = min(cand)
    vs, friend = ((", opponent's sword not tagged", "") if b == "unknown"
                  else (f" vs {blade_name(b)}", f" using {blade_name(b)}"))
    return (f"Counter-direction drill{vs} (you swing the opposite way {100 * share:.0f}% of the "
            f"time, {p['n']} swings, {confidence(p['n'])}): in the dojo or a private server with a friend"
            f"{friend}, watch only their blade. Each time it starts to move, swing yours the "
            f"opposite way across it. Start slow, call the direction out loud, then speed up. Re-record and "
            f"compare this number.")


def recording_guide(fight_s):
    if fight_s >= GUIDE_MIN_S:
        return []
    return [f"Only {fight_s / 60:.1f} min of actual fighting was recorded, so most findings are early signs. "
            f"For patterns: record at least {GUIDE_MIN_S / 60:.0f} minutes of actual fighting (time in a fight, "
            "not menus, walking or the safe zone), against the swords you want advice on, in one or several "
            "sessions. Keep the recording settings fixed (CLAUDE.md), tag your style (coach --blade), then run "
            "the HUD reader and labeller (docs/how_you_die.md) so the deaths and swings are counted."]


# ----------------------------------------------------------------------------- report + export
def collect(folders):
    ss = [load_session(f) for f in folders]
    deaths = [d for s in ss for d in death_records(s)]
    swings = [r for s in ss for r in counter_records(s)]
    fight = sum(fight_seconds(s) for s in ss)
    return ss, deaths, swings, fight


def report_lines(folders):
    """Markdown lines for the coach report: '## How you die', '## Countering their swing direction'"""
    folders = [pathlib.Path(f) for f in folders]
    L = ["", "## How you die"]
    if not folders:
        return L + ["- No labelled recorder-v2 sessions yet (swings.json). After recording with --rec-v2, run "
                    "the HUD reader and the labeller (docs/how_you_die.md), then this section fills in."]
    ss, deaths, swings, fight = collect(folders)
    L.append(f"- From {len(ss)} labelled session(s), {fight / 60:.1f} min of actual fighting. "
             f"\"Pattern\" = {PATTERN_N}+ deaths or swings behind it; \"early sign\" = fewer.")
    L += [f"- {x}" if not x.startswith("  ") else f"  - {x.strip()}" for x in how_you_die(deaths)]
    L += [f"- {x}" for x in recording_guide(fight)]
    L += ["", "## Countering their swing direction"]
    lines, per = counter_summary(swings)
    L += [f"- {x}" if not x.startswith("  ") else f"  - {x.strip()}" for x in lines]
    dr = counter_drill(per)
    if dr:
        L.append(f"- Drill: {dr}")
    L.append(f"- \"Opposite way\" = your tip and theirs move within {math.degrees(math.acos(-OPPOSITE_COS)):.0f} "
             "deg of opposite directions on screen; not yet checked against hand-marked exchanges.")
    return L


def _clock(ms):
    s = max(0, int(ms // 1000))
    return f"{s // 60}:{s % 60:02d}"


def export_for_coach(folders, out_dir=None, stamp=None):
    """Plain-language summary + death list for a human coach -> (md path, csv path)"""
    out_dir = pathlib.Path(out_dir or P.REPORTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = stamp or f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    ss, deaths, swings, fight = collect(folders)
    vers = sorted({str(s["st"]["meta"].get("game_version", "?")) for s in ss})
    modes = sorted({str(s["st"]["meta"].get("control_mode", "?")) for s in ss})
    L = ["# Akayuki player summary for a coach", "",
         f"Made {datetime.date.today():%d %b %Y} from {len(ss)} recorded session(s), "
         f"{fight / 60:.1f} minutes of actual fighting. Game version {', '.join(vers)}; control mode {', '.join(modes)}.",
         "",
         "Terms: *bleed start* = a cut that makes the player bleed (limb, head/chest graze, stab); "
         "*killed outright* = a head or chest slash; *bled out* = died from earlier bleeding; "
         "*clash* = blades met; *miss* = the swing hit nothing. "
         f"*Pattern* = based on {PATTERN_N}+ cases; *early sign* = fewer, treat as a hint.", "",
         "## How the player dies", ""]
    L += [f"- {x}" if not x.startswith("  ") else f"  - {x.strip()}" for x in how_you_die(deaths)]
    L += ["", "## Countering the opponent's swing direction", ""]
    lines, per = counter_summary(swings)
    L += [f"- {x}" if not x.startswith("  ") else f"  - {x.strip()}" for x in lines]
    dr = counter_drill(per)
    if dr:
        L += ["", f"Suggested drill: {dr}"]
    g = recording_guide(fight)
    if g:
        L += ["", f"> {g[0]}"]
    L += ["", "## Every death (to find in the footage)", "",
          "| Session | Time | How | Zone | Player style | Opponent sword | Before the cut, the player |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for d in deaths:
        L.append(f"| {d['session']} | {_clock(d['t_ms'])} | {KIND_TEXT.get(d['kind'], d['kind'])} | "
                 f"{(d['zone'] or '?').replace('_', ' ')} | {blade_name(d['own_blade'])} | {blade_name(d['opp_blade'])} | "
                 f"{', '.join(LEAD_TEXT.get(k, k) for k in d['lead'])} |")
    md = out_dir / f"coach_export_{stamp}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    cp = out_dir / f"coach_export_{stamp}.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "time", "t_ms", "kind", "cause_t_ms", "zone", "own_blade", "opp_blade", "before_the_cut"])
        for d in deaths:
            w.writerow([d["session"], _clock(d["t_ms"]), d["t_ms"], d["kind"], d["cause_t_ms"], d["zone"] or "",
                        d["own_blade"], d["opp_blade"], ";".join(d["lead"])])
    return md, cp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="*", help="labelled recorder-v2 session folders (swings.json)")
    ap.add_argument("--recent", type=int, default=0, help="also the N newest labelled sessions in data/sessions")
    ap.add_argument("--export", action="store_true", help="write the coach export (reports/coach_export_<stamp>.md/.csv)")
    ap.add_argument("--out", help="folder for the export (default reports/)")
    a = ap.parse_args(argv)
    folders = list(dict.fromkeys([pathlib.Path(s) for s in a.sessions]
                                 + (labelled_sessions()[-a.recent:] if a.recent else [])))
    if not folders:
        ap.error("no sessions (give folders or --recent N)")
    print("\n".join(report_lines(folders)))
    if a.export:
        md, cp = export_for_coach(folders, a.out)
        print(f"\nCoach export: {md}\n             {cp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
