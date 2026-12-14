#!/usr/bin/env python3
"""
AKAYUKI champion / challenger promotion (always-on design, docs/always_on_design.md 4.2-4.3; milestone M4).

A challenger model replaces the installed one (the champion) only if ALL of these hold (your decision 2:
stricter than night school's "up to 1 % worse is fine"):
  1. real and big enough: a paired block bootstrap of new - old on the primary metric (1000 resamples
     of whole blocks: 6 neighbouring frames for BladeNet / RangeNet, a minute of windows for the sword
     model) has its lower 95 % bound above 0, and the point gain is at least MIN_GAIN;
  2. two seeds: both trained challengers pass rule 1; the better one is installed;
  3. enough evidence: at least MIN_EVIDENCE held-out frames / sword showings / positive windows;
  4. no slice / guard worse: for every guard metric and slice, the upper 95 % bound of old - new stays
     under GUARD_MARGIN;
  5. no slower on the replay bench (bench_gate: passes old, new, old, new);
  6. the installed file is whole (night's file_ok), else the old one is put back.

Every candidate is written to its own version folder, models/<name>_v<k>/ (k only grows; a folder is
never rewritten once its metrics.json exists): the model file, metrics.json (scores, CIs, decision and
why), heldout.json (what it was scored on) and train_manifest.json (label file hashes, seed, git commit,
Python). Promote = copy that file over the role file (models/blade_net.pt ...), the old one backed up to
backups/models/ first, then record it in models/champions.json. models/active.json (your pack choice)
is never written. With a locked model pack in use, everything goes to <pack>/mine/ instead of models/.
Every evaluation is one line in reports/always/metrics_history.jsonl (append-only).

    python tools/akayuki_promote.py status                 champions, versions, ext_* label decision
    python tools/akayuki_promote.py history [--last N]     the newest lines of metrics_history.jsonl
    python tools/akayuki_promote.py rollback <role>        put the previous champion back (byte for byte)
    python tools/akayuki_promote.py gate blade [--dry-run] [--epochs 120] [--seeds 0 1]
                                                           train 2 frozen-mode challengers, judge them
                                                           against the installed BladeNet, install if
                                                           they pass (--dry-run: judge and record only)
    python tools/akayuki_promote.py gate range [--dry-run] the same for RangeNet
    python tools/akayuki_promote.py baseline range         one-time new starting point (see below)
    python tools/akayuki_promote.py ext-test [--epochs 120] decision 1: BladeNet with / without your
                                                           hand labels on pro-video frames (81,
                                                           named self_ext_*), scored on your own
                                                           footage's held-out frames

gate, baseline and ext-test hold the GPU lease (reports/always/gpu.lease) while they run, as night
school does, so the always-on loop doesn't train at the same time.

baseline: the installed model can't be scored fairly when it trained on today's frozen held-out frames
(RangeNet: its own 53-name held-out list has no frame in common with the frozen set). `baseline` trains
in frozen mode, records the old model's (optimistic) score next to it, and installs the new one as the
champion with decision "baseline". It's for that one-time switch to the frozen set, run by you.

Night school uses this with `--gate v2` (akayuki_night.py); its default gate is unchanged.
This module imports torch only inside the commands that train or score.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

# ------------------------------------------------------------------ settings (design 4.2; all settings)
N_BOOT = 1000
CI = 0.95
SEEDS = (0, 1)
MIN_GAIN = {"blade": 0.01, "range": 0.01, "duel": 0.005}           # F1 / rank corr / impact AUC
MIN_EVIDENCE = {"blade": 100, "range": 100, "duel": 50}           # frames / sword showings / positive windows
GUARD_MARGIN = {"blade": 0.05, "range": 0.05, "duel": 0.05}       # upper bound of old - new on a guard
# (duel 0.05, not 0.02: with 96 held-out hits an EQUAL hit AUC already gives an upper bound of +0.022;
#  bench/promote_replay_duel.json, 12 Dec)
BLOCK = {"blade": 6, "range": 6, "duel": 240}                     # 240 windows = 1 min at 4 ticks/s
MIN_SLICE = 30            # a slice with fewer rows than this isn't guarded (too few to say anything)
KEEP_REJECTED = 5         # weights of rejected challengers kept per model (metrics.json kept forever)
PRUNE_REJECTED = True     # False: never delete rejected weights
EXT_RETEST_GROWTH = 0.25  # re-test the ext_* decision when your hand labels grow by this share
EXT_EXCLUDE = "pro video" # BladeNet train(exclude=...): frames from other people's videos (ext_* AND self_ext_*)

ROLES = {   # role -> version-folder name, file name, primary metric
    "blade": {"name": "blade_net", "file": "blade_net.pt", "metric": "f1"},
    "range": {"name": "range_net", "file": "range_net.pt", "metric": "rank_corr"},
    "duel": {"name": "duel", "file": "duel.pt", "metric": "impact_auc"},
}


def role_path(role):
    """the file the programs load for this role (model packs respected), where an install writes"""
    return P.save_path({"blade": P.BLADE_NET, "range": P.RANGE_NET, "duel": P.DUEL_NET}[role])


def versions_root():
    """models/, or <pack>/mine/ when a locked model pack is in use (its shipped files are never written)"""
    if P.PACK_DIR is not None and P.PACK.get("locked", True):
        return P.PACK_DIR / "mine"
    return P.MODELS


def champions_path():
    return versions_root() / "champions.json"


def history_path():
    return P.ALWAYS / "metrics_history.jsonl"


def filters_path():
    """training-set filters decided by measurement (ext_* hand labels, decision 1)"""
    return P.FRAMES / "training_filters.json"


def _now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------- metrics on rows
def _np():
    import numpy as np
    return np


def _ranks(x):
    """1-based ranks, ties averaged"""
    np = _np()
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    _, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts - 1) / 2.0
    r = np.empty(len(x))
    r[order] = avg[inv]
    return r


def auc(y, p):
    """area under the ROC curve (ties count half); None when only one class is present"""
    np = _np()
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    r = _ranks(p)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def spearman(a, b):
    np = _np()
    if len(a) < 3:
        return 0.0
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def blade_f1(rows):
    """rows: {tp, n_pred, n_lab} per frame (counts summed, then F1, as evaluate_like_coach does)"""
    tp = sum(r["tp"] for r in rows)
    npred = sum(r["n_pred"] for r in rows)
    nlab = sum(r["n_lab"] for r in rows)
    pr, rc = tp / max(npred, 1), tp / max(nlab, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9)


def blade_own(rows):
    """your-blade accuracy: rows with {own_ok, own_n}"""
    n = sum(r.get("own_n", 0) for r in rows)
    return sum(r.get("own_ok", 0) for r in rows) / n if n else None


def range_corr(rows):
    """rows: {pred, true} per sword showing -> rank correlation"""
    return spearman([r["pred"] for r in rows], [r["true"] for r in rows])


def duel_auc(head):
    def f(rows):
        return auc([r[f"y_{head}"] for r in rows], [r[f"p_{head}"] for r in rows])
    f.__name__ = f"{head}_auc"
    return f


METRICS = {"f1": blade_f1, "own": blade_own, "rank_corr": range_corr,
           "impact_auc": duel_auc("impact"), "hit_auc": duel_auc("hit")}


def evidence(role, rows):
    """how much held-out evidence: frames (blade), sword showings (range), fewest positives of a head (duel)"""
    if role == "duel":
        return min(sum(1 for r in rows if r["y_impact"]), sum(1 for r in rows if r["y_hit"]))
    return len(rows)


# --------------------------------------------------------------------------------- the bootstrap
def paired_bootstrap(old_rows, new_rows, metric, block=6, n_boot=N_BOOT, seed=0, ci=CI):
    """paired block bootstrap of metric(new) - metric(old). Rows are aligned (same item at the same
    index) and in order (neighbours next to each other); whole blocks of `block` rows are resampled.
    -> {gain, lo, hi, n}. Deterministic for a given seed."""
    np = _np()
    if len(old_rows) != len(new_rows):
        raise ValueError(f"rows not paired: {len(old_rows)} old vs {len(new_rows)} new")
    n = len(old_rows)
    base_old, base_new = metric(old_rows), metric(new_rows)
    if base_old is None or base_new is None or n == 0:
        return {"gain": None, "lo": None, "hi": None, "n": n}
    blocks = [list(range(i, min(i + block, n))) for i in range(0, n, block)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        idx = [i for b in pick for i in blocks[b]]
        a, b = metric([old_rows[i] for i in idx]), metric([new_rows[i] for i in idx])
        if a is not None and b is not None:
            diffs.append(b - a)
    q = (1 - ci) / 2
    lo, hi = (float(np.quantile(diffs, q)), float(np.quantile(diffs, 1 - q))) if diffs else (None, None)
    return {"gain": float(base_new - base_old), "lo": lo, "hi": hi, "n": n,
            "old": float(base_old), "new": float(base_new)}


def judge(role, old_rows, new_rows_by_seed, guards=(), slice_of=None, min_gain=None, min_evidence=None,
          guard_margin=None, block=None, n_boot=N_BOOT, min_seeds=2):
    """the promotion rule (design 4.2, rules 1-4) for one champion and its challengers (one row list per
    seed, each paired with old_rows). guards: extra metric names checked "not worse" (rule 4);
    slice_of(row) -> slice name: the primary metric and the guards are also checked per slice.
    -> {decision: "install" | "keep", why, best (seed index), seeds: [...], evidence}"""
    spec = ROLES[role]
    metric = METRICS[spec["metric"]]
    min_gain = MIN_GAIN[role] if min_gain is None else min_gain
    need = MIN_EVIDENCE[role] if min_evidence is None else min_evidence
    margin = GUARD_MARGIN[role] if guard_margin is None else guard_margin
    block = BLOCK[role] if block is None else block
    out = {"role": role, "metric": spec["metric"], "min_gain": min_gain, "guard_margin": margin,
           "evidence": evidence(role, old_rows), "need": need, "seeds": [], "best": None}
    if out["evidence"] < need:
        return {**out, "decision": "keep",
                "why": f"not enough held-out data: {out['evidence']} (need {need})"}
    if len(new_rows_by_seed) < min_seeds:       # min_seeds=1 only for replays of files already made
        return {**out, "decision": "keep", "why": f"needs two seeds, got {len(new_rows_by_seed)}"}
    slices = {}
    if slice_of is not None:
        for i, r in enumerate(old_rows):
            slices.setdefault(slice_of(r), []).append(i)
    for k, new_rows in enumerate(new_rows_by_seed):
        s = {"seed": k, **paired_bootstrap(old_rows, new_rows, metric, block, n_boot), "fails": []}
        if s["gain"] is None:
            s["fails"].append("metric undefined")
        else:
            if not s["lo"] > 0:
                s["fails"].append(f"no clear gain: {s['gain']:+.3f}, 95 % CI {s['lo']:+.3f}..{s['hi']:+.3f} (needs to be above 0)")
            if s["gain"] < min_gain:
                s["fails"].append(f"gain {s['gain']:+.3f} under the minimum {min_gain:+.3f}")
        s["guards"] = []
        checks = [(g, "all", list(range(len(old_rows)))) for g in guards]
        for name, idx in sorted(slices.items()):
            if len(idx) >= MIN_SLICE and len(slices) > 1:
                checks += [(g, name, idx) for g in (spec["metric"], *guards)]
        for g, sl, idx in checks:
            b = paired_bootstrap([old_rows[i] for i in idx], [new_rows[i] for i in idx], METRICS[g], block, n_boot)
            if b["gain"] is None:
                continue
            worse_hi = -b["lo"]                         # upper bound of old - new
            ok = worse_hi < margin
            s["guards"].append({"metric": g, "slice": sl, "n": len(idx), "old": b["old"], "new": b["new"],
                                "worse_hi": worse_hi, "ok": ok})
            if not ok:
                s["fails"].append(f"{g} on {sl} may be worse: old - new up to {worse_hi:+.3f} "
                                  f"(margin {margin:.3f}; {b['old']:.3f} -> {b['new']:.3f})")
        s["passed"] = not s["fails"]
        out["seeds"].append(s)
    if all(s["passed"] for s in out["seeds"]):
        best = max(range(len(out["seeds"])), key=lambda k: out["seeds"][k]["new"])
        s = out["seeds"][best]
        return {**out, "decision": "install", "best": best,
                "why": f"{spec['metric']} {s['old']:.3f} -> {s['new']:.3f} (gain {s['gain']:+.3f}, 95 % CI "
                       f"{s['lo']:+.3f}..{s['hi']:+.3f}); all {len(out['seeds'])} seeds pass"}
    bad = [f"seed {s['seed']}: " + "; ".join(s["fails"]) for s in out["seeds"] if not s["passed"]]
    return {**out, "decision": "keep", "why": " | ".join(bad)}


# ------------------------------------------------------------------------------------ bench gate
def bench_gate(run_pass, same_arch=True):
    """rule 5. run_pass("old" | "new") -> {"p95": read-stage p95 ms, "events_sha1": ...}; called in the
    order old, new, old, new (alternating, so a warming or throttling PC hits both alike).
    same_arch: new p95 (worse of its two passes) <= the larger old p95.
    otherwise (architecture / runner / input size changed; CLAUDE.md): p95 better in both pairs and
    the outputs identical. -> (ok, why, passes)"""
    passes = [(w, run_pass(w)) for w in ("old", "new", "old", "new")]
    old = [p["p95"] for w, p in passes if w == "old"]
    new = [p["p95"] for w, p in passes if w == "new"]
    txt = f"read p95 old {old[0]:.2f}/{old[1]:.2f} ms, new {new[0]:.2f}/{new[1]:.2f} ms"
    if same_arch:
        ok = max(new) <= max(old)
        return ok, txt + ("" if ok else ": slower"), passes
    same_out = len({p.get("events_sha1") for _, p in passes}) == 1
    ok = new[0] < old[0] and new[1] < old[1] and same_out
    why = txt + ("" if same_out else "; outputs differ") + ("" if ok else ": not kept")
    return ok, why, passes


# ------------------------------------------------------------------------------ version folders
def versions(name):
    """[(k, folder)] of models/<name>_v<k>/, oldest first"""
    pat = re.compile(rf"^{re.escape(name)}_v(\d+)$")
    root = versions_root()
    out = []
    if root.exists():
        for d in root.iterdir():
            m = pat.match(d.name)
            if m and d.is_dir():
                out.append((int(m.group(1)), d))
    return sorted(out)


def new_version(name):
    """create models/<name>_v<k>/ with k one above any that exists (existing folders like duel_v2
    count, so k never reuses a number) -> folder"""
    root = versions_root()
    root.mkdir(parents=True, exist_ok=True)
    k = max([k for k, _ in versions(name)] + [0]) + 1
    while True:
        d = root / f"{name}_v{k}"
        try:
            d.mkdir()                  # exclusive: two writers can't get the same k
            return d
        except FileExistsError:
            k += 1


def _sha1(path):
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _git():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=P.ROOT, capture_output=True, text=True, timeout=10)
        d = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=P.ROOT,
                           capture_output=True, text=True, timeout=20)
        return c.stdout.strip() or None, bool(d.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def train_manifest(seed, epochs, extra=None):
    commit, dirty = _git()
    return {"labels_sha1": _sha1(P.FRAMES / "labels.json"),
            "labels_pseudo_sha1": _sha1(P.FRAMES / "labels_pseudo.json"),
            "seed": seed, "epochs": epochs, "git_commit": commit, "git_dirty": dirty,
            "python": platform.python_version(), "made": _now(), **(extra or {})}


def finish_version(folder, metrics, heldout_names=None, manifest=None):
    """write metrics.json (last: its presence marks the folder finished; never rewritten)"""
    folder = pathlib.Path(folder)
    if (folder / "metrics.json").exists():
        raise FileExistsError(f"{folder.name} is finished: version folders are never rewritten")
    if heldout_names is not None:
        _write(folder / "heldout.json", {"names": sorted(heldout_names)})
    if manifest is not None:
        _write(folder / "train_manifest.json", manifest)
    _write(folder / "metrics.json", metrics)


def record(model, version, role, metric, value, n, decision, ci_low=None, ci_high=None, slice_="all",
           suite_version=None, **extra):
    """one line in reports/always/metrics_history.jsonl (append-only)"""
    if suite_version is None:
        try:
            import akayuki_heldout as H
            suite_version = (H.load_frames() or {}).get("suite_version", H.SUITE_VERSION)
        except Exception:  # noqa: BLE001
            suite_version = None
    line = {"time": _now(), "model": model, "version": version, "role": role, "suite_version": suite_version,
            "metric": metric, "value": value, "ci_low": ci_low, "ci_high": ci_high, "n": n, "slice": slice_,
            "decision": decision, **extra}
    f = history_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as h:
        h.write(json.dumps(line) + "\n")
    return line


def history(last=None):
    try:
        lines = history_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for ln in lines[-last:] if last else lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------------------ install / rollback
def champions():
    return _read(champions_path(), {}) or {}


def install(role, folder, decision="promoted", why=""):
    """copy the version's file over the role file (old one backed up first, atomic rename), check it
    opens, record it in champions.json. -> target path. A file that doesn't open is undone."""
    import akayuki_night as NIGHT
    folder = pathlib.Path(folder)
    src = folder / ROLES[role]["file"]
    target = role_path(role)
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = NIGHT._backup(target)
    tmp = target.with_name(target.name + ".installing")
    shutil.copy2(src, tmp)
    os.replace(tmp, target)
    if not NIGHT.file_ok(target):                       # rule 6: the file is whole
        if backup is not None:
            shutil.copy2(backup, tmp)
            os.replace(tmp, target)
        raise OSError(f"{target.name} from {folder.name} doesn't open after the install: old one put back")
    ch = champions()
    cur = ch.get(role) or {}
    prev = ([cur["version"]] if cur.get("version") else []) + list(cur.get("previous", []))
    ch[role] = {"version": folder.name, "file": str(target), "sha1": _sha1(target), "installed": _now(),
                "decision": decision, "why": why, "previous": prev[:20],
                "rolled_back": list(cur.get("rolled_back", []))}
    _write(champions_path(), ch)
    return target


def rollback(role, why="by hand"):
    """put the previous champion's file back, byte for byte, from its version folder. The current
    version is marked rolled_back (in champions.json: version folders are never rewritten)."""
    ch = champions()
    cur = ch.get(role) or {}
    prev = list(cur.get("previous", []))
    if not prev:
        raise SystemExit(f"{role}: no previous champion recorded in {champions_path()}")
    back = versions_root() / prev[0]
    if not (back / ROLES[role]["file"]).exists():
        raise SystemExit(f"{role}: {back.name} has no {ROLES[role]['file']} (its weights were pruned?)")
    rolled = [cur.get("version")] + list(cur.get("rolled_back", []))
    install(role, back, decision="rollback", why=why)
    ch = champions()
    ch[role]["previous"] = prev[1:]
    ch[role]["rolled_back"] = [v for v in rolled if v]
    _write(champions_path(), ch)
    record(ROLES[role]["name"], back.name, role, ROLES[role]["metric"], None, None, "rollback",
           why=why, rolled_back=cur.get("version"))
    return back


def prune_rejected(name, keep=None):
    """delete the weights (never metrics.json) of rejected versions beyond the newest `keep`;
    champions, past champions and versions without a decision are never touched -> [folders pruned]"""
    if not PRUNE_REJECTED:
        return []
    keep = KEEP_REJECTED if keep is None else keep
    ch = champions()
    used = set()
    for c in ch.values():
        used |= {c.get("version")} | set(c.get("previous", []))
    rejected = []
    for k, d in versions(name):
        m = _read(d / "metrics.json", {}) or {}
        if d.name not in used and m.get("decision") == "keep":
            rejected.append(d)
    out = []
    for d in rejected[:-keep] if keep else rejected:
        for f in d.iterdir():
            if f.suffix in (".pt", ".onnx"):
                f.unlink()
                out.append(d.name)
    return sorted(set(out))


# ------------------------------------------------------------------- ext_* labels (decision 1)
def is_excluded(name, exclude):
    """BladeNet's training-set filter. "pro video": a frame from other people's videos, whatever its
    prefix (your 81 hand labels there are self_ext_*: a plain "ext_" prefix matched none, PR 15 run);
    any other text: a name prefix; "" / None: nothing"""
    if not exclude:
        return False
    if exclude == EXT_EXCLUDE:
        import akayuki_heldout as H
        return not H.is_own_footage(name)
    return pathlib.Path(name).name.startswith(exclude)


def ext_filter():
    """{"use": bool, ...}: are your ext_* hand labels (pro videos) in BladeNet's training set?
    Default (not tested yet): in, as before."""
    return _read(filters_path(), {}).get("ext_hand", {"use": True, "decided": None})


def ext_retest_due(n_hand_now):
    f = ext_filter()
    n0 = f.get("hand_labels_at_decision")
    return bool(f.get("decided")) and n0 and n_hand_now >= n0 * (1 + EXT_RETEST_GROWTH)


def set_ext_filter(use, why, n_hand, numbers):
    obj = _read(filters_path(), {}) or {}
    obj["ext_hand"] = {"use": bool(use), "decided": _now(), "why": why, "hand_labels_at_decision": n_hand,
                       "retest_when_hand_labels_reach": int(n_hand * (1 + EXT_RETEST_GROWTH)) + 1,
                       "numbers": numbers}
    obj["about"] = ("training-set filters decided by measurement (akayuki_promote.py). Labels a filter "
                    "switches off stay in labels.json; only training skips them.")
    _write(filters_path(), obj)


# ------------------------------------------------------------------------------ scoring (torch)
def blade_rows(path=None):
    """per-frame rows of a BladeNet file on the frozen held-out frames, read the way the coach reads
    (evaluate_like_coach), plus your-blade rows from the network itself; sorted by frame name"""
    import akayuki_bladenet as B
    r = B.evaluate_like_coach(path, rows=True)["rows"]
    det = B.BladeDetector(path)
    val, _ = B.split(B.dataset())
    own = {row["name"]: row for row in B.evaluate(det.net, val, thr=det.thr, rows=True)["rows"]}
    for row in r:
        o = own.get(row["name"], {})
        row["own_ok"], row["own_n"] = o.get("own_ok", 0), o.get("own_n", 0)
    return sorted(r, key=lambda x: x["name"])


def blade_slice(row):
    import akayuki_heldout as H
    return "own footage" if H.is_own_footage(row["name"]) else "pro video"


def range_rows(path=None):
    """per-sword rows {name, pred, true} of a RangeNet file on the frozen held-out showings"""
    import torch
    import akayuki_range as R
    tr, val = R._split(R._all_samples())
    val = sorted(val, key=lambda s: (s[3], tuple(s[1])))
    net = R.RangeNet()
    ck = torch.load(path or R.NET_PATH, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state"])
    dev = P.torch_device()
    pred = R.evaluate(net.to(dev), val, {}, dev, preds=True)["preds"]
    return [{"name": s[3], "pred": float(p), "true": float(s[2])} for s, p in zip(val, pred)]


# ------------------------------------------------------------------------------------ gate runs
def _frozen():
    import akayuki_bladenet as B
    import akayuki_heldout as H
    B.SPLIT_MODE = "frozen"
    H.require_intact()


def _train_blade(folder, seed, epochs, post, exclude=None, pseudo=None):
    import akayuki_bladenet as B
    path = folder / ROLES["blade"]["file"]
    if B.train(epochs=epochs, path=path, post=post, seed=seed, exclude=exclude, pseudo=pseudo) is None:
        return None
    return path


def _ck_info(path):
    """what a BladeNet file says about its training (n_excluded, n_pseudo, n_train)"""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {k: ck.get(k) for k in ("n_excluded", "n_pseudo", "n_train", "exclude")}


def _pseudo_list():
    import akayuki_bladenet as B
    return B.pseudo_dataset()


def _labels_state():
    return (_sha1(P.FRAMES / "labels.json"), _sha1(P.FRAMES / "labels_pseudo.json"))


def _expected_excluded(B):
    """hand-labelled pro-video frames on the training side (what "without" must leave out)"""
    val, tr = B.split(B.dataset())
    return sum(1 for it in tr if is_excluded(it[0].name, EXT_EXCLUDE))


def _train_range(folder, seed, epochs, post):
    import akayuki_range as R
    path = folder / ROLES["range"]["file"]
    if R.train(epochs=epochs, path=path, post=post, seed=seed) is None:
        return None
    return path


def gate(role, seeds=SEEDS, epochs=None, dry_run=False, post=print, bench=None):
    """train one challenger per seed into its own version folder, judge them against the installed
    model, install the best if all pass (unless dry_run). bench: None (skip rule 5) or a run_pass
    factory: bench(path) -> run_pass for bench_gate. -> the judge() dict"""
    _frozen()
    spec = ROLES[role]
    epochs = epochs or {"blade": 120, "range": 60}[role]
    rows_fn = blade_rows if role == "blade" else range_rows
    target = role_path(role)
    if not target.exists():
        raise SystemExit(f"no installed {target.name}: nothing to compare with (use `baseline {role}`)")
    old = rows_fn(target)
    folders, news = [], []
    for seed in seeds:
        folder = new_version(spec["name"])
        post(f"[{role}] training challenger seed {seed} -> {folder.name}")
        path = (_train_blade if role == "blade" else _train_range)(folder, seed, epochs, post)
        if path is None:
            finish_version(folder, {"decision": "keep", "why": "not enough training data", "seed": seed})
            return {"decision": "keep", "why": "not enough training data"}
        folders.append(folder)
        news.append(rows_fn(path))
    guards = ("own",) if role == "blade" else ()
    res = judge(role, old, news, guards=guards, slice_of=blade_slice if role == "blade" else None)
    if res["decision"] == "install" and bench is not None:
        ok, why, _ = bench_gate(bench(folders[res["best"]] / spec["file"]))
        res["bench"] = why
        if not ok:
            res.update(decision="keep", why="replay bench: " + why)
    if res["decision"] == "install" and dry_run:
        res["dry_run"] = True
    names = [r["name"] for r in old]
    for k, (folder, s) in enumerate(zip(folders, res.get("seeds") or [{}] * len(folders))):
        installs = res["decision"] == "install" and k == res["best"] and not dry_run
        dec = "install" if installs else ("would install (dry run)" if res["decision"] == "install"
                                          and k == res["best"] else "keep")
        finish_version(folder, {"role": role, "metric": spec["metric"], "seed": seeds[k], "epochs": epochs,
                                "heldout": {k2: s.get(k2) for k2 in ("old", "new", "gain", "lo", "hi", "n")},
                                "guards": s.get("guards"), "fails": s.get("fails"),
                                "decision": "installed" if installs else "keep", "why": res["why"],
                                "dry_run": dry_run, "bench": res.get("bench"), "champion": target.name},
                       heldout_names=names, manifest=train_manifest(seeds[k], epochs))
        record(spec["name"], folder.name, "challenger", spec["metric"], s.get("new"), len(old), dec,
               ci_low=s.get("lo"), ci_high=s.get("hi"), gain=s.get("gain"), vs=s.get("old"))
        for g in s.get("guards") or []:
            record(spec["name"], folder.name, "guard", g["metric"], g["new"], g["n"],
                   "ok" if g["ok"] else "worse", slice_=g["slice"], vs=g["old"], worse_hi=g["worse_hi"])
    if res["decision"] == "install" and not dry_run:
        install(role, folders[res["best"]], decision="promoted", why=res["why"])
    prune_rejected(spec["name"])
    post(f"[{role}] {'DRY RUN: ' if dry_run else ''}{res['decision']}: {res['why']}")
    return res


def baseline(role, seeds=SEEDS, epochs=None, post=print):
    """one-time new starting point on the frozen held-out set (see the module help)"""
    _frozen()
    spec = ROLES[role]
    epochs = epochs or {"blade": 120, "range": 60}[role]
    rows_fn = blade_rows if role == "blade" else range_rows
    metric = METRICS[spec["metric"]]
    target = role_path(role)
    old_score = metric(rows_fn(target)) if target.exists() else None
    runs = []
    for seed in seeds:
        folder = new_version(spec["name"])
        path = (_train_blade if role == "blade" else _train_range)(folder, seed, epochs, post)
        if path is None:
            finish_version(folder, {"decision": "keep", "why": "not enough training data", "seed": seed})
            return None
        rows = rows_fn(path)
        runs.append((metric(rows), seed, folder, rows))
        post(f"[{role}] baseline seed {seed}: {spec['metric']} {runs[-1][0]:.3f} on {len(rows)} held-out rows")
    score, seed, folder, rows = max(runs, key=lambda x: x[0])
    for sc, sd, fd, rw in runs:
        if fd != folder:
            finish_version(fd, {"role": role, "metric": spec["metric"], "seed": sd, "epochs": epochs,
                                "heldout": {"new": sc, "n": len(rw)}, "decision": "keep",
                                "why": "baseline: another seed scored higher"},
                           heldout_names=[r["name"] for r in rw], manifest=train_manifest(sd, epochs))
            record(spec["name"], fd.name, "baseline", spec["metric"], sc, len(rw), "keep")
    why = (f"baseline on the frozen held-out set: {spec['metric']} {score:.3f} on {len(rows)} rows; the old "
           f"model scored {old_score if old_score is None else round(old_score, 3)} there, but it trained on "
           "some of those frames, so that number is optimistic and not a fair comparison")
    finish_version(folder, {"role": role, "metric": spec["metric"], "seed": seed, "epochs": epochs,
                            "heldout": {"new": score, "old_optimistic": old_score, "n": len(rows)},
                            "decision": "installed", "why": why},
                   heldout_names=[r["name"] for r in rows], manifest=train_manifest(seed, epochs))
    record(spec["name"], folder.name, "baseline", spec["metric"], score, len(rows), "baseline",
           old_optimistic=old_score)
    install(role, folder, decision="baseline", why=why)
    post(f"[{role}] installed {folder.name} as the new starting point. {why}")
    return folder


def ext_test(seeds=SEEDS, epochs=120, post=print):
    """decision 1: BladeNet with vs without your hand labels on pro-video frames (81 of them, named
    self_ext_*; 2 seeds each; the pro-video PSEUDO labels are stale since M1, so out of both), scored on
    the frozen held-out frames from your own footage only. "with" must pass the promotion rule against
    "without" to keep the labels in training. Every run gets the same fixed self-trained frames. No
    decision is recorded unless "without" really left the frames out, "with" kept them, and neither
    label file changed during the test."""
    import akayuki_bladenet as B
    _frozen()
    n_hand = len(B.dataset())
    expect = _expected_excluded(B)
    if not expect:
        raise SystemExit("no hand-labelled pro-video frames on the training side: nothing to test")
    labels0 = _labels_state()
    pseudo = _pseudo_list()                      # one fixed list for all four runs
    post(f"[ext test] {expect} hand-labelled pro-video frames on the training side; "
         f"{len(pseudo)} self-trained frames in every run")
    sets, problems = {}, []
    # "with" passes exclude="" (exclude nothing), never None: None would follow training_filters.json, so a
    # re-test after an "off" decision would train "with" without them too (PR 15 review)
    for variant, exclude in (("without", EXT_EXCLUDE), ("with", "")):
        rows = []
        for seed in seeds:
            folder = new_version("blade_net")
            post(f"[ext test] {variant} the pro-video hand labels, seed {seed} -> {folder.name}")
            path = _train_blade(folder, seed, epochs, post, exclude=exclude, pseudo=pseudo)
            if path is None:
                raise SystemExit("not enough labelled frames to train")
            info = _ck_info(path)
            want = expect if variant == "without" else 0
            if info.get("n_excluded") != want:
                problems.append(f"{folder.name} ({variant}) left out {info.get('n_excluded')} frames, expected {want}")
            if info.get("n_pseudo") != len(pseudo):
                problems.append(f"{folder.name} trained on {info.get('n_pseudo')} self-trained frames, not {len(pseudo)}")
            r = [x for x in blade_rows(path) if blade_slice(x) == "own footage"]
            rows.append(r)
            finish_version(folder, {"role": "blade", "metric": "f1", "seed": seed, "epochs": epochs,
                                    "experiment": f"pro-video hand labels: {variant}", "train": info,
                                    "heldout": {"new": blade_f1(r), "n": len(r), "slice": "own footage"},
                                    "decision": "keep", "why": "ext_* label experiment (never installed)"},
                           heldout_names=[x["name"] for x in r],
                           manifest=train_manifest(seed, epochs, {"exclude": exclude, **info}))
            record("blade_net", folder.name, "experiment", "f1", blade_f1(r), len(r), "experiment",
                   slice_="own footage", variant=variant, seed=seed, n_excluded=info.get("n_excluded"),
                   n_pseudo=info.get("n_pseudo"))
        sets[variant] = rows
    if _labels_state() != labels0:
        problems.append("labels.json or labels_pseudo.json changed during the test (labeller or self-labelling ran)")
    if problems:
        why = "test invalid, no decision recorded: " + "; ".join(problems)
        record("blade_net", None, "decision", "f1", None, None, "invalid", why=why)
        post(f"[ext test] {why}")
        return None, {"problems": problems}
    # the promotion rule with "without" as the champion: each seed's "with" model against the "without"
    # model of the same seed (paired rows), rules 1-3; both seeds must pass
    per_seed = []
    for k in range(len(seeds)):
        old, new = sets["without"][k], sets["with"][k]
        b = paired_bootstrap(old, new, blade_f1, BLOCK["blade"])
        fails = []
        if len(old) < MIN_EVIDENCE["blade"]:
            fails.append(f"only {len(old)} held-out frames from your footage (need {MIN_EVIDENCE['blade']})")
        if b["lo"] is None or not b["lo"] > 0:
            fails.append("no clear gain (95 % CI not above 0)")
        if b["gain"] is None or b["gain"] < MIN_GAIN["blade"]:
            fails.append(f"gain under {MIN_GAIN['blade']}")
        per_seed.append({**b, "fails": fails, "passed": not fails})
    passed = len(per_seed) >= 2 and all(s["passed"] for s in per_seed)
    numbers = {"with": [blade_f1(r) for r in sets["with"]], "without": [blade_f1(r) for r in sets["without"]],
               "seeds": [{k: s.get(k) for k in ("gain", "lo", "hi", "n", "fails")} for s in per_seed]}
    why = ("pro-video hand labels help on your footage: " if passed else
           "pro-video hand labels don't clearly help (an unclear result switches them off, decision 1): ") + "; ".join(
        f"seed {seeds[k]} F1 {numbers['without'][k]:.3f} -> {numbers['with'][k]:.3f}"
        + (f" (CI {s['lo']:+.3f}..{s['hi']:+.3f})" if s.get("lo") is not None else "")
        for k, s in enumerate(per_seed))
    set_ext_filter(passed, why, n_hand, numbers)
    record("blade_net", None, "decision", "f1", None, len(sets["with"][0]),
           "ext labels kept" if passed else "ext labels switched off", slice_="own footage", numbers=numbers)
    post(f"[ext test] {'KEEP' if passed else 'SWITCH OFF'} the ext_* labels. {why}")
    return passed, numbers


# ------------------------------------------------------------------------------------------ CLI
def status(post=print):
    ch = champions()
    post(f"Versions in {versions_root()}  (champions.json: {'yes' if ch else 'none yet'})")
    for role, spec in ROLES.items():
        c = ch.get(role) or {}
        vs = versions(spec["name"])
        post(f"  {role:6} champion {c.get('version') or '(the file in place before M4)'}"
             f"{'  [' + c['decision'] + ']' if c.get('decision') else ''}; "
             f"{len(vs)} version folder(s); rolled back: {', '.join(c.get('rolled_back', [])) or 'none'}")
    f = ext_filter()
    post(f"  ext_* hand labels in BladeNet training: {'yes' if f.get('use', True) else 'NO (switched off)'}"
         + (f" (decided {f['decided']}; re-test at {f.get('retest_when_hand_labels_reach')} hand labels)"
            if f.get("decided") else " (not tested yet: run `ext-test`)"))


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI champion / challenger promotion (always-on M4)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    h = sub.add_parser("history")
    h.add_argument("--last", type=int, default=20)
    r = sub.add_parser("rollback")
    r.add_argument("role", choices=sorted(ROLES))
    for name in ("gate", "baseline"):
        g = sub.add_parser(name)
        g.add_argument("role", choices=("blade", "range"))
        g.add_argument("--epochs", type=int, default=None)
        g.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
        if name == "gate":
            g.add_argument("--dry-run", action="store_true", help="judge and record, don't install")
    e = sub.add_parser("ext-test")
    e.add_argument("--epochs", type=int, default=120)
    e.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    if a.cmd in ("gate", "baseline", "ext-test") and not os.environ.get("AKAYUKI_JOB"):
        import akayuki_always as ALWAYS          # the GPU lease the loop and night school use (M3)
        if not ALWAYS.take_lease(f"akayuki_promote {a.cmd}"):
            raise SystemExit(f"Another program holds the GPU lease ({ALWAYS.lease_path()}): the always-on loop or "
                             "night school is training. Try again when it's done.")
        try:
            return _run(a)
        finally:
            ALWAYS.release_lease()
    return _run(a)


def _run(a):
    if a.cmd == "status":
        status()
    elif a.cmd == "history":
        for ln in history(a.last):
            print(json.dumps(ln))
    elif a.cmd == "rollback":
        print(f"{a.role}: {rollback(a.role).name} is installed again")
    elif a.cmd == "gate":
        gate(a.role, seeds=a.seeds, epochs=a.epochs, dry_run=a.dry_run)
    elif a.cmd == "baseline":
        baseline(a.role, seeds=a.seeds, epochs=a.epochs)
    elif a.cmd == "ext-test":
        ext_test(seeds=a.seeds, epochs=a.epochs)


if __name__ == "__main__":
    main()
