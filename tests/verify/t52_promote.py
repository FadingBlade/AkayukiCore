"""Test 52: champion / challenger promotion (tools/akayuki_promote.py; always-on design 4.2-4.3; M4).

    .venv-live\\Scripts\\python tests\\verify\\t52_promote.py
    .venv-lab\\Scripts\\python  tests\\verify\\t52_promote.py

No game, no GPU, no training: challengers are fake model files (small zips, as torch.save writes) with
made-up per-frame scores, in a temporary models/ folder. Checks:
  1. a worse challenger is not installed, and its metrics are recorded (version folder + history);
  2. a better one is installed, with a backup, only when its CI is above 0, its gain is at least
     MIN_GAIN and both seeds pass; a gain under MIN_GAIN, or one seed failing, keeps the champion;
     too little held-out data keeps it; a slice that may get worse keeps it;
  3. rollback restores the previous champion byte for byte;
  4. version folders are never rewritten, and k never reuses a number (duel_v2 -> duel_v3);
  5. models/active.json is never touched;
  6. with a locked model pack, every write goes to its mine/ folder;
  7. the bench gate with stubbed timings follows "new p95 <= the larger old p95" (same architecture)
     and "better in both pairs, outputs identical" (architecture change);
  8. the bootstrap is deterministic and paired; metric helpers (AUC with ties, rank correlation);
  9. the ext_* decision file: default "use", switched off by a decision, re-test due at +25 %;
 10. (with torch and the labelled frames) BladeNet.evaluate's per-frame rows add up to its totals, and
     the calibration slice never contains a frozen held-out frame.
"""
import hashlib
import json
import os
import pathlib
import random
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_paths as P  # noqa: E402
import akayuki_promote as PR  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def fake_model(path, tag):
    """a whole 'model file': a zip like torch.save writes (night's file_ok checks the zip)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", f"model {tag}")
    return path


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def rows(hits, n=150, seed=0, own_hits=None):
    """per-frame blade rows: one labelled blade per frame, found in `hits` share of frames"""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        tp = int(rnd.random() < hits)
        ok = int(rnd.random() < (own_hits if own_hits is not None else 0.9))
        out.append({"name": f"live_20261201_{i:04d}.jpg" if i % 5 else f"ext_clip_{i:04d}.jpg",
                    "tp": tp, "n_pred": 1, "n_lab": 1, "own_ok": ok, "own_n": 1})
    return out


def improve(base, extra, seed=1):
    """the same frames, with `extra` share of the misses now found"""
    rnd = random.Random(seed)
    return [dict(r, tp=1) if (not r["tp"] and rnd.random() < extra) else dict(r) for r in base]


NAMES = ("ROOT", "MODELS", "BACKUPS", "ALWAYS", "FRAMES", "BLADE_NET", "RANGE_NET", "DUEL_NET",
         "PACK_DIR", "PACK", "ACTIVE_MODEL_FILE")
SAVED = {k: getattr(P, k) for k in NAMES}
SAVED_PR = {k: getattr(PR, k) for k in ("_frozen", "_train_blade", "blade_rows", "_git")}

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    P.ROOT, P.MODELS, P.BACKUPS = td, td / "models", td / "backups"
    P.ALWAYS, P.FRAMES = td / "reports" / "always", td / "data" / "blade_frames"
    P.BLADE_NET, P.RANGE_NET, P.DUEL_NET = P.MODELS / "blade_net.pt", P.MODELS / "range_net.pt", P.MODELS / "duel.pt"
    P.PACK_DIR, P.PACK = None, {}
    P.ACTIVE_MODEL_FILE = P.MODELS / "active.json"
    P.MODELS.mkdir(parents=True)
    P.ACTIVE_MODEL_FILE.write_text('{"id": "local"}')
    active_before = sha(P.ACTIVE_MODEL_FILE)
    fake_model(P.BLADE_NET, "champion 0")
    champ0 = sha(P.BLADE_NET)
    PR._git = lambda: ("0" * 40, False)

    # a stubbed world for gate(): "training" writes a fake file, "scoring" returns prepared rows
    score = {}                                   # model file path -> rows

    def fake_train(folder, seed, epochs, post, exclude=None):
        path = folder / "blade_net.pt"
        fake_model(path, f"{folder.name} seed {seed}")
        score[str(path)] = PLAN[seed]
        return path

    PR._frozen = lambda: None
    PR._train_blade = fake_train
    PR.blade_rows = lambda path=None: score[str(pathlib.Path(path or P.BLADE_NET))]
    BASE = rows(0.5)
    score[str(P.BLADE_NET)] = BASE
    quiet = lambda *a: None  # noqa: E731

    # 1. worse challenger
    PLAN = {0: [dict(r, tp=0) if i % 3 == 0 else dict(r) for i, r in enumerate(BASE)],
            1: [dict(r, tp=0) if i % 4 == 0 else dict(r) for i, r in enumerate(BASE)]}
    res = PR.gate("blade", post=quiet)
    v = PR.versions("blade_net")
    check(res["decision"] == "keep" and sha(P.BLADE_NET) == champ0, "a worse challenger is not installed")
    m = json.loads((v[0][1] / "metrics.json").read_text())
    check(len(v) == 2 and m["decision"] == "keep" and m["heldout"]["gain"] < 0
          and (v[0][1] / "heldout.json").exists() and (v[0][1] / "train_manifest.json").exists(),
          "...its metrics, held-out names and train manifest are written to its version folder")
    h = PR.history()
    check(sum(1 for x in h if x["role"] == "challenger" and x["decision"] == "keep") == 2,
          "...and both seeds have a line in metrics_history.jsonl")
    check(not list(P.BACKUPS.rglob("*.pt")), "...and nothing was backed up (nothing installed)")

    # 2. better on both seeds -> installed, with a backup
    PLAN = {0: improve(BASE, 0.5, 1), 1: improve(BASE, 0.6, 2)}
    res = PR.gate("blade", post=quiet)
    best = res["best"]
    s = res["seeds"]
    check(res["decision"] == "install" and all(x["lo"] > 0 and x["gain"] >= PR.MIN_GAIN["blade"] for x in s),
          f"a clearly better challenger (both seeds: CI above 0, gain >= MIN_GAIN) is installed ({res['why']})")
    ch = PR.champions()["blade"]
    inst = PR.versions_root() / ch["version"]
    check(sha(P.BLADE_NET) == sha(inst / "blade_net.pt") and s[best]["new"] == max(x["new"] for x in s),
          "...the better seed's file is the one installed")
    backups = list((P.BACKUPS / "models").glob("blade_net_*.pt"))
    check(len(backups) == 1 and sha(backups[0]) == champ0, "...and the old champion was backed up first")
    check(json.loads((inst / "metrics.json").read_text())["decision"] == "installed", "...its metrics say installed")

    # 2b. clear gain but under a (raised) MIN_GAIN; one seed failing; too little data; slice worse
    PLAN = {0: improve(BASE, 0.5, 1), 1: improve(BASE, 0.6, 2)}
    j = PR.judge("blade", BASE, [PLAN[0], PLAN[1]], min_gain=0.5)
    check(j["decision"] == "keep" and "under the minimum" in j["why"], "a real gain under MIN_GAIN keeps the champion")
    j = PR.judge("blade", BASE, [improve(BASE, 0.5, 1), BASE])
    check(j["decision"] == "keep" and j["seeds"][0]["passed"] and not j["seeds"][1]["passed"],
          "one seed failing keeps the champion, even when the other passes")
    j = PR.judge("blade", BASE[:60], [improve(BASE[:60], 0.6, 1), improve(BASE[:60], 0.6, 2)])
    check(j["decision"] == "keep" and "not enough held-out data" in j["why"], "fewer than 100 held-out frames: kept")
    j = PR.judge("blade", BASE, [improve(BASE, 0.5, 1)])
    check(j["decision"] == "keep" and "two seeds" in j["why"], "a single seed is never enough")
    big = rows(0.5, n=300)
    worse_pro = [dict(r, tp=0) if r["name"].startswith("ext_") else dict(r, tp=1) for r in big]
    j = PR.judge("blade", big, [worse_pro, worse_pro], slice_of=PR.blade_slice)
    check(j["decision"] == "keep" and "pro video" in j["why"],
          "better overall but worse on one slice (pro video frames): kept")
    own_drop = [dict(r, own_ok=0) for r in improve(BASE, 0.6, 1)]
    j = PR.judge("blade", BASE, [own_drop, own_drop], guards=("own",))
    check(j["decision"] == "keep" and "own" in j["why"], "better F1 but your-blade accuracy may drop: kept (guard)")

    # 3. rollback byte for byte
    before_rb = sha(P.BLADE_NET)
    PLAN = {0: improve(PLAN[0], 0.9, 3), 1: improve(PLAN[1], 0.9, 4)}
    score[str(P.BLADE_NET)] = PR.blade_rows(inst / "blade_net.pt")
    res = PR.gate("blade", post=quiet)
    third = PR.champions()["blade"]["version"]
    check(res["decision"] == "install" and sha(P.BLADE_NET) != before_rb, "(a third champion is installed)")
    back = PR.rollback("blade", why="test")
    check(sha(P.BLADE_NET) == before_rb and back.name == ch["version"], "rollback restores the previous champion byte for byte")
    c = PR.champions()["blade"]
    check(c["version"] == ch["version"] and third in c["rolled_back"] and c["decision"] == "rollback",
          "...champions.json names it and marks the rolled-back version")
    check(any(x["decision"] == "rollback" for x in PR.history()), "...and the rollback is in the history")

    # 4. version folders never rewritten; k only grows
    first = PR.versions("blade_net")[0][1]
    snap = {f.name: sha(f) for f in first.iterdir()}
    try:
        PR.finish_version(first, {"decision": "install"})
        rewritten = True
    except FileExistsError:
        rewritten = False
    check(not rewritten and {f.name: sha(f) for f in first.iterdir()} == snap, "a finished version folder can't be rewritten")
    ks = [k for k, _ in PR.versions("blade_net")]
    check(ks == list(range(1, len(ks) + 1)), f"version numbers only grow ({ks})")
    (P.MODELS / "duel_v2").mkdir()
    check(PR.new_version("duel").name == "duel_v3", "an existing duel_v2 is counted: the next duel folder is duel_v3")
    n_pruned_before = sum(1 for _, d in PR.versions("blade_net") if (d / "blade_net.pt").exists())
    PR.prune_rejected("blade_net", keep=1)
    kept_w = [d.name for _, d in PR.versions("blade_net") if (d / "blade_net.pt").exists()]
    used = {PR.champions()["blade"]["version"], *PR.champions()["blade"]["previous"]}
    check(used <= set(kept_w) and all((d / "metrics.json").exists() for _, d in PR.versions("blade_net"))
          and len(kept_w) < n_pruned_before,
          "pruning removes only rejected weights (champions and every metrics.json stay)")

    # 5. active.json
    check(sha(P.ACTIVE_MODEL_FILE) == active_before, "models/active.json is never touched")

    # 6. locked pack: writes go to mine/ only
    pack = P.MODELS / "pro_pack"
    fake_model(pack / "blade_net.pt", "shipped")
    (pack / "model.json").write_text(json.dumps({"id": "pro", "locked": True, "files": {"blade": "blade_net.pt"}}))
    shipped = sha(pack / "blade_net.pt")
    P.PACK_DIR, P.PACK, P.BLADE_NET = pack, {"id": "pro", "locked": True}, pack / "blade_net.pt"
    snapshot = {str(f): sha(f) for f in P.MODELS.rglob("*") if f.is_file() and "mine" not in f.parts}
    fake_model(pack / "mine" / "blade_net.pt", "mine 0")
    P.BLADE_NET = pack / "mine" / "blade_net.pt"
    score[str(P.BLADE_NET)] = BASE
    PLAN = {0: improve(BASE, 0.5, 1), 1: improve(BASE, 0.6, 2)}
    res = PR.gate("blade", post=quiet)
    after = {str(f): sha(f) for f in P.MODELS.rglob("*") if f.is_file() and "mine" not in f.parts}
    check(res["decision"] == "install" and sha(pack / "blade_net.pt") == shipped and after == snapshot,
          "locked pack: the shipped file and everything outside mine/ are untouched")
    check(PR.versions_root() == pack / "mine" and (pack / "mine" / "champions.json").exists()
          and PR.versions("blade_net") and all("mine" in d.parts for _, d in PR.versions("blade_net")),
          "...versions and champions.json are in the pack's mine/ folder")
    P.PACK_DIR, P.PACK, P.BLADE_NET = None, {}, P.MODELS / "blade_net.pt"

    # 7. bench gate (stubbed timings)
    def passes(seq, sha1=("a", "a", "a", "a")):
        it = iter(zip(seq, sha1))
        return lambda which: dict(zip(("p95", "events_sha1"), next(it)))
    ok, why, _ = PR.bench_gate(passes([10.0, 10.4, 10.6, 10.5]))
    check(ok, f"same architecture: new 10.4/10.5 <= larger old 10.6: passes ({why})")
    ok, why, _ = PR.bench_gate(passes([10.0, 10.7, 10.6, 10.5]))
    check(not ok, "same architecture: a new pass above the larger old p95 fails")
    ok, _, p = PR.bench_gate(passes([10.0, 9.0, 10.1, 9.2]), same_arch=False)
    check(ok and [w for w, _ in p] == ["old", "new", "old", "new"], "architecture change: better in both pairs, same outputs: passes (order old, new, old, new)")
    ok, why, _ = PR.bench_gate(passes([10.0, 9.0, 10.1, 9.2], ("a", "b", "a", "b")), same_arch=False)
    check(not ok and "outputs differ" in why, "architecture change: faster but different outputs fails")
    ok, _, _ = PR.bench_gate(passes([10.0, 9.0, 10.1, 10.2]), same_arch=False)
    check(not ok, "architecture change: better in only one pair fails")

    # 8. bootstrap and metrics
    a = PR.paired_bootstrap(BASE, PLAN[0], PR.blade_f1, 6)
    b = PR.paired_bootstrap(BASE, PLAN[0], PR.blade_f1, 6)
    check(a == b and a["lo"] <= a["gain"] <= a["hi"], "the bootstrap is deterministic and its CI contains the point gain")
    z = PR.paired_bootstrap(BASE, BASE, PR.blade_f1, 6)
    check(z["gain"] == 0 and z["lo"] == 0 and z["hi"] == 0, "identical models: gain and CI exactly 0 (paired)")
    try:
        PR.paired_bootstrap(BASE, BASE[:10], PR.blade_f1)
        paired = False
    except ValueError:
        paired = True
    check(paired, "unpaired row lists are refused")
    check(PR.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75 and PR.auc([0, 1], [0.5, 0.5]) == 0.5
          and PR.auc([1, 1], [0.1, 0.2]) is None, "AUC: 0.75 on the textbook case, ties count half, one class = None")
    check(abs(PR.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9
          and abs(PR.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-9, "rank correlation +1 / -1")
    duel_old = [{"p_impact": i / 400, "y_impact": int(i % 3 == 0), "p_hit": 0.5, "y_hit": int(i % 5 == 0)}
                for i in range(400)]
    check(PR.evidence("duel", duel_old) == min(134, 80), "sword model evidence = the fewest positives of a scored head")

    # 9. ext_* decision file
    check(PR.ext_filter()["use"] is True, "ext_* labels: in training until tested")
    PR.set_ext_filter(False, "no clear gain", 400, {"with": [0.4], "without": [0.41]})
    f = PR.ext_filter()
    check(f["use"] is False and f["retest_when_hand_labels_reach"] == 501
          and not PR.ext_retest_due(480) and PR.ext_retest_due(500),
          "switched off by a decision; re-test due once hand labels grow by 25 %")
    # ext test: the right frames are left out, every run checked; a re-test after an "off" decision still
    # trains "with" WITH them (PR 15 reviews)
    check(PR.is_excluded("self_ext_pro_yt3_360p_000045.jpg", PR.EXT_EXCLUDE)
          and PR.is_excluded("ext_clip_0003.jpg", PR.EXT_EXCLUDE)
          and not PR.is_excluded("live_20261201_000001.jpg", PR.EXT_EXCLUDE)
          and not PR.is_excluded("self_session_20261201_101010_000004.jpg", PR.EXT_EXCLUDE)
          and not PR.is_excluded("self_ext_pro_yt3_360p_000045.jpg", "")
          and not PR.is_excluded("self_ext_pro_yt3_360p_000045.jpg", "ext_"),
          "pro-video filter catches self_ext_* and ext_* hand labels, not your own footage (a bare 'ext_' prefix missed self_ext_*)")
    import types
    seen, state = [], {"labels": ("a", "b"), "lie": False}

    def ext_train(folder, seed, epochs, post, exclude=None, pseudo=None):
        seen.append((exclude, len(pseudo)))
        if exclude == "" and seed == SEEDS_[-1] and state.get("bump"):
            state["labels"] = ("a", "changed")
        p = fake_train(folder, seed, epochs, post)
        info[str(p)] = {"n_excluded": 0 if state["lie"] else (63 if exclude else 0), "n_pseudo": len(pseudo)}
        return p
    SEEDS_ = PR.SEEDS
    info = {}
    saved_fns = {k: getattr(PR, k) for k in ("_train_blade", "blade_rows", "_ck_info", "_pseudo_list",
                                              "_labels_state", "_expected_excluded")}
    PR._train_blade = ext_train
    PR.blade_rows = lambda path=None: [dict(r) for r in BASE]
    PR._ck_info = lambda path: info[str(path)]
    PR._pseudo_list = lambda: ["p"] * 537
    PR._labels_state = lambda: state["labels"]
    PR._expected_excluded = lambda B: 63
    PLAN = {0: BASE, 1: BASE}
    real_b = sys.modules.get("akayuki_bladenet")         # ext_test counts hand labels via B.dataset()
    sys.modules["akayuki_bladenet"] = types.SimpleNamespace(dataset=lambda: BASE)
    try:
        passed, _ = PR.ext_test(post=quiet)
        check(seen == [("pro video", 537)] * 2 + [("", 537)] * 2 and passed is False
              and PR.ext_filter()["use"] is False and "unclear result switches them off" in PR.ext_filter()["why"],
              "re-test after an 'off' decision: 'with' leaves nothing out, all 4 runs get the same 537 self-trained frames; unclear = off")
        before = PR.filters_path().read_text()
        state["lie"] = True
        res, info2 = PR.ext_test(post=quiet)
        check(res is None and PR.filters_path().read_text() == before and "left out 0 frames" in info2["problems"][0],
              "a 'without' run that left nothing out: test invalid, no decision recorded")
        state.update(lie=False, bump=True)
        res, info2 = PR.ext_test(post=quiet)
        check(res is None and PR.filters_path().read_text() == before and "changed during the test" in info2["problems"][-1],
              "a label file that changes during the test: invalid, no decision recorded")
        check(PR.history()[-1]["decision"] == "invalid", "...and the invalid test is in the history")
    finally:
        if real_b is None:
            del sys.modules["akayuki_bladenet"]
        else:
            sys.modules["akayuki_bladenet"] = real_b
        for k, v in saved_fns.items():
            setattr(PR, k, v)
    PR._train_blade = fake_train
    PR.blade_rows = lambda path=None: score[str(pathlib.Path(path or P.BLADE_NET))]
    PR.filters_path().unlink()

for k, v in SAVED.items():
    setattr(P, k, v)
for k, v in SAVED_PR.items():
    setattr(PR, k, v)

# 10. real BladeNet rows and the calibration slice (needs torch and the labelled frames)
try:
    import torch  # noqa: F401
    import akayuki_bladenet as B
    import akayuki_heldout as H
    items = B.dataset()
except Exception as e:  # noqa: BLE001
    items = []
    print(f"SKIP 10 (no torch or frames here: {type(e).__name__})")
if len(items) >= 100:
    old_mode = B.SPLIT_MODE
    B.SPLIT_MODE = "frozen"
    val, tr = B.split(items)
    cal, rest = B.calibration_split(tr)
    frozen = set(H.frozen_names())
    check(cal and not any(it[0].name in frozen for it in cal) and not {it[0].name for it in cal} & {it[0].name for it in rest},
          f"calibration slice ({len(cal)} frames) is on the training side, apart from the rest ({len(rest)})")
    n_pro = PR._expected_excluded(B)
    n_pro_all = sum(1 for it in items if not H.is_own_footage(it[0].name))
    check(n_pro > 0 and n_pro <= n_pro_all, f"ext test's 'without' arm has frames to leave out here: {n_pro} of the "
          f"{n_pro_all} pro-video hand labels are on the training side")
    torch.manual_seed(0)
    B.set_format(*B.TRAIN_SIZE, 3)
    net = B.BladeNet(B.N_OUT, 3).to(B.DEV).eval()
    sub = val[:24]
    tot = B.evaluate(net, sub, thr=0.5, rows=True)
    r = tot["rows"]
    check(len(r) == len(sub) and sum(x["n_lab"] for x in r) == tot["n_lab"] and sum(x["n_pred"] for x in r) == tot["n_pred"]
          and abs(PR.blade_f1(r) - tot["f1"]) < 1e-9, "BladeNet.evaluate's per-frame rows add up to its totals (F1 identical)")
    B.SPLIT_MODE = old_mode
elif items:
    print("SKIP 10 (fewer than 100 labelled frames here)")

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
