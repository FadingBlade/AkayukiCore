"""Test 34: "how you die", early sign / pattern, counter direction, coach export (tools/akayuki_deaths.py).
No game, no GPU, no torch.

1. a hand-made session with known deaths: killed outright after a wipe, bled out from a bleed start after a
   dash while staggered; the lead-up, zones and swords come out right, and the bled-out death is put down
   to the bleed start's lead-up, not the death screen's
2. early sign below PATTERN_N, pattern at PATTERN_N; the recording guide only under 10 min of fighting
3. counter direction from the vision tip columns: opposite / same / across / no swing on known swings,
   the pull-back before the cut is not read as the cut, and the drill names the sword countered least
4. pose tips win over the vision columns
5. the coach export (.md + .csv) lists every death with its time; nothing in the session folder changes
6. end to end: synthetic --blades sessions -> labeller -> report lines, death counts match swings.json

    python tests/verify/t34_how_you_die.py
"""
import csv
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_deaths as D  # noqa: E402
from anticip.interfaces import save_npz  # noqa: E402

KEYS = ["w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "g", "r", "z", "mouse_left", "mouse_right"]
COLS = ["own_seen", "own_tip_x", "own_tip_y", "en_seen", "en_tip_x", "en_tip_y", "staggered", "safe_zone"]
HZ = 30


def make(folder, n=900, deaths=(), swings=(), keys_on=(), stag=(), pose=None, meta=None):
    folder.mkdir(parents=True)
    t_ms = (np.arange(n) * 1000 / HZ).astype(np.int32)
    vis = np.zeros((n, len(COLS)), np.float32)
    vis[:, COLS.index("en_seen")] = 1
    vis[:, COLS.index("own_seen")] = 1
    vis[:, COLS.index("own_tip_x")] = 0.4
    vis[:, COLS.index("own_tip_y")] = 0.5
    vis[:, COLS.index("en_tip_x")] = 0.6
    vis[:, COLS.index("en_tip_y")] = 0.5
    keys = np.zeros((n, len(KEYS)), bool)
    for k, a, b in keys_on:
        keys[a:b, KEYS.index(k)] = True
    for a, b in stag:
        vis[a:b, COLS.index("staggered")] = 1
    for sw in swings:
        for col, (a, b, x0, y0, x1, y1) in sw.pop("_tips").items():
            xs, ys = np.linspace(x0, x1, b - a), np.linspace(y0, y1, b - a)
            vis[a:b, COLS.index(col + "_x")], vis[a:b, COLS.index(col + "_y")] = xs, ys
            vis[b:, COLS.index(col + "_x")], vis[b:, COLS.index(col + "_y")] = x1, y1
    save_npz(folder / "states.npz", t_ms=t_ms, t0_pc=np.float64(0), vis=vis.astype(np.float16),
             keys=np.packbits(keys, axis=1), key_names=np.array(KEYS), vis_cols=np.array(COLS),
             ev_t_ms=np.zeros(0, np.int32), ev_kind=np.zeros(0, "<U16"))
    (folder / "meta.json").write_text(json.dumps(meta or {"game_version": "1.4.6", "control_mode": "lock-on",
                                                          "capture": {"game_area": [0, 0, 2560, 1440]}}))
    (folder / "swings.json").write_text(json.dumps({"labeller": 3, "summary": {}, "swings": list(swings),
                                                    "deaths": list(deaths)}))
    if pose is not None:
        save_npz(folder / "pose.npz", t_ms=t_ms, wh=np.array([2560, 1440], np.int32), **pose)
    return folder


def sw(start, end, opp_blade, contact=None, ci=None, own=None, en=None):
    r = {"start": start, "end": end, "t0_ms": int(start * 1000 / HZ), "t1_ms": int((end - 1) * 1000 / HZ),
         "opp_blade": opp_blade, "own_blade": "katana", "outcome": "contact" if contact else "miss",
         "contact": contact, "_tips": {}}
    if ci is not None:
        r["contact_i"] = ci
    if own:
        r["_tips"]["own_tip"] = own
    if en:
        r["_tips"]["en_tip"] = en
    return r


tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_t34_"))
ok = 0
try:
    # 1. known deaths
    deaths = [
        {"kind": "killed_outright", "t_ms": 10000, "cause_t_ms": 10000, "zone": "head", "swing": None,
         "own_blade": "katana", "opp_blade": "tachi"},
        {"kind": "bled_out", "t_ms": 25000, "cause_t_ms": 18000, "zone": "left_arm", "swing": None,
         "own_blade": "katana", "opp_blade": "tanto"},
    ]
    s1 = make(tmp / "s1", deaths=deaths,
              keys_on=[("r", 240, 250),             # wipe 1.7 s before the 10 s cut (inside WIPE_LEAD_S)
                       ("shift", 520, 525),         # dash 0.5 s before the 18 s bleed start
                       ("mouse_left", 735, 745)],   # a swing just before the 25 s death screen: NOT the cause
              stag=[(530, 538)])
    S = D.load_session(s1)
    recs = D.death_records(S)
    assert [r["kind"] for r in recs] == ["killed_outright", "bled_out"]
    assert recs[0]["lead"] == ["wiped"], recs[0]["lead"]
    assert recs[1]["lead"] == ["staggered", "dashed"], recs[1]["lead"]
    assert recs[1]["zone"] == "left_arm" and recs[1]["opp_blade"] == "tanto"
    lines = D.how_you_die(recs)
    txt = "\n".join(lines)
    assert "2 deaths: " in txt and "killed outright 1" in txt and "bled out 1" in txt
    assert "killed outright, cut to the head" in txt and "bled out from a bleed start to the left arm" in txt
    assert "wiped your blade (R)" in txt and "Against Tachi" in txt and "Against Tanto" in txt
    one = "\n".join(D.how_you_die(recs[:1]))
    assert "1 death: " in one and "1 deaths" not in one, one
    dr = D.counter_drill({"unknown": {"n": 5, "opposite": 1}})
    assert "sword unknown" not in dr and "not tagged" in dr and "a friend, watch" in dr, dr
    assert "vs Tachi" in D.counter_drill({"tachi": {"n": 5, "opposite": 1}})
    print("1. deaths: kinds, zones, swords and lead-up (bled out -> the bleed start's lead-up) OK")
    ok += 1

    # 2. early sign / pattern, recording guide
    assert D.confidence(D.PATTERN_N - 1) == "early sign" and D.confidence(D.PATTERN_N) == "pattern"
    assert "early sign" in lines[0]
    many = [dict(recs[0]) for _ in range(D.PATTERN_N)]
    assert "(pattern)" in D.how_you_die(many)[0]
    fight = D.fight_seconds(S)
    assert abs(fight - 899 / HZ) < 0.1, fight
    assert D.recording_guide(fight) and "10 minutes" in D.recording_guide(fight)[0]
    assert D.recording_guide(D.GUIDE_MIN_S) == []
    print(f"2. early sign < {D.PATTERN_N} <= pattern; {fight:.0f} s of fighting -> recording guide shown; 10 min -> none OK")
    ok += 1

    # 3. counter direction. Opponent cut goes LEFT on screen after a 0.2 s pull-back to the RIGHT.
    def opp_cut(a, c):       # a long pull-back right for 6 rows, then a shorter cut left up to the contact row c:
        # start -> contact goes RIGHT overall, so only skipping the pull-back reads the cut as LEFT
        return {"pull": (a, a + 6, 0.60, 0.5, 0.90, 0.5), "cut": (a + 6, c + 1, 0.90, 0.5, 0.75, 0.5)}

    swings = []
    plan = [  # (opp sword, your tip move (dx), outcome)
        ("tachi", +0.15, "clash"), ("tachi", +0.15, "clash"), ("tachi", -0.15, "bleed_start"),
        ("tachi", 0.0, "killed_outright"),
        ("tanto", +0.15, "clash"), ("tanto", +0.15, None), ("tanto", +0.15, "clash"),
        ("katana", 0.0, None),
    ]
    want = []
    for i, (b, dx, oc) in enumerate(plan):
        a = 30 + i * 90
        c = a + 14
        r = sw(a, c + 1, b, contact=oc, ci=c if oc else None)
        swings.append((r, opp_cut(a, c), dx))
        want.append("no_swing" if dx == 0 else ("opposite" if dx > 0 else "same"))
    s2 = make(tmp / "s2", swings=[dict(r) for r, _, _ in swings])
    # write the tips directly (pull-back + cut for them, your cut over 5 rows)
    z = dict(np.load(s2 / "states.npz"))
    vis = z["vis"].astype(np.float32)
    for (r, cut, dx), w in zip(swings, want):
        for a, b, x0, y0, x1, y1 in cut.values():
            vis[a:b, COLS.index("en_tip_x")] = np.linspace(x0, x1, b - a)
            vis[a:b, COLS.index("en_tip_y")] = y0
        a = r["start"] + 8
        vis[a:a + 5, COLS.index("own_tip_x")] = np.linspace(0.4, 0.4 + dx, 5)
        vis[a + 5:a + 60, COLS.index("own_tip_x")] = 0.4 + dx
        vis[a + 60:a + 90, COLS.index("own_tip_x")] = np.linspace(0.4 + dx, 0.4, 30)   # slow return
    z["vis"] = vis.astype(np.float16)
    np.savez_compressed(s2 / "states.npz", **z)
    got = [r["dir"] for r in D.counter_records(D.load_session(s2))]
    assert got == want, (got, want)
    lines, per = D.counter_summary(D.counter_records(D.load_session(s2)))
    assert per["tachi"]["opposite"] == 2 and per["tachi"]["n"] == 4 and per["tanto"]["opposite"] == 3
    assert per["tachi"]["outcomes"]["opposite"] == {"clash": 2}
    assert per["tachi"]["outcomes"]["same"] == {"bleed_start": 1}
    drill = D.counter_drill(per)
    assert drill and "vs Tachi" in drill and "50%" in drill, drill
    # across: your tip moves up while theirs moves left
    vis2 = vis.copy()
    r0 = swings[0][0]
    a = r0["start"] + 8
    vis2[a - 8:a + 90, COLS.index("own_tip_x")] = 0.4
    vis2[a:a + 5, COLS.index("own_tip_y")] = np.linspace(0.5, 0.35, 5)
    vis2[a + 5:a + 60, COLS.index("own_tip_y")] = 0.35
    z["vis"] = vis2.astype(np.float16)
    np.savez_compressed(s2 / "states.npz", **z)
    assert D.counter_records(D.load_session(s2))[0]["dir"] == "across"
    z["vis"] = vis.astype(np.float16)
    np.savez_compressed(s2 / "states.npz", **z)
    print(f"3. counter direction {got} as planned; across; tachi {per['tachi']['opposite']}/4 opposite -> drill vs Tachi OK")
    ok += 1

    # 4. pose tips win: a pose where your tip moves the SAME way as theirs for swing 0
    n = len(vis)
    me = np.full((n, 7, 3), np.nan, np.float32)
    opp = np.full((n, 7, 3), np.nan, np.float32)
    r0 = swings[0][0]
    a, c = r0["start"], r0["contact_i"]
    opp[a:c + 1, 6, 0] = np.linspace(1500, 1200, c + 1 - a)
    opp[a:c + 1, 6, 1] = 700
    opp[a:c + 1, 6, 2] = 0.9
    me[a - 3:c + 1, 6, 0] = np.r_[[1000] * 8, np.linspace(1000, 800, 4), [800] * (c + 1 - a - 9)]
    me[a - 3:c + 1, 6, 1] = 700
    me[a - 3:c + 1, 6, 2] = 0.9
    save_npz(s2 / "pose.npz", t_ms=z["t_ms"], wh=np.array([2560, 1440], np.int32), me=me, opp=opp)
    assert D.counter_records(D.load_session(s2))[0]["dir"] == "same"
    (s2 / "pose.npz").unlink()
    print("4. pose tips override the vision columns OK")
    ok += 1

    # 5. export
    before = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in s1.iterdir()}
    md, cp = D.export_for_coach([s1, s2], tmp / "out", stamp="t34")
    text = md.read_text(encoding="utf-8")
    assert "| s1 | 0:10 | killed outright | head | Katana | Tachi | wiped your blade (R) |" in text, text
    assert "| s1 | 0:25 | bled out | left arm |" in text and "Game version 1.4.6; control mode lock-on" in text
    assert "Suggested drill" in text and "feint" not in text.lower()
    rows = list(csv.DictReader(cp.open(encoding="utf-8")))
    assert [r["kind"] for r in rows] == ["killed_outright", "bled_out"] and rows[1]["before_the_cut"] == "staggered;dashed"
    assert before == {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in s1.iterdir()}
    rl = "\n".join(D.report_lines([s1, s2]))
    assert "## How you die" in rl and "## Countering their swing direction" in rl and "Drill:" in rl
    assert "\n".join(D.report_lines([])).count("No labelled") == 1
    print(f"5. coach export {md.name} + {cp.name}: every death with time, zone, swords, lead-up; session untouched OK")
    ok += 1

    # 6. end to end on synthetic sessions
    from anticip import labeller as L
    from anticip import synth
    syn = tmp / "syn"
    for i in range(2):
        synth.make_session(syn / f"synth_{i}", 40, 700 + i, blades=True)
        L.label_folder(syn / f"synth_{i}")
    folders = sorted(syn.iterdir())
    _, dd, ss, fight = D.collect(folders)
    want_d = sum(len(json.loads((f / "swings.json").read_text())["deaths"]) for f in folders)
    want_s = sum(sum(r["outcome"] != "masked" for r in json.loads((f / "swings.json").read_text())["swings"])
                 for f in folders)
    assert len(dd) == want_d and len(ss) == want_s and fight > 0
    rl = D.report_lines(folders)
    assert any(("1 death:" in x) or (f"{want_d} deaths:" in x) for x in rl) or want_d == 0
    print(f"6. synthetic --blades x2 -> labeller -> report: {len(dd)} deaths, {len(ss)} swings, "
          f"{fight / 60:.1f} min fighting OK")
    ok += 1
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nt34: {ok}/6 passed")
sys.exit(0 if ok == 6 else 1)
