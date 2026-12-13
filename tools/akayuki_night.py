#!/usr/bin/env python3
"""
AKAYUKI night school - the coach keeps learning while you're away, from what you already played.

It never touches the game (no bot playing: Roblox forbids automated play and other players
didn't sign up to fight one). Instead, while the PC is idle, it works through your footage:

    1. re-reads sessions with the current vision (BladeNet, RangeNet, your state, enemy tags)
    2. lets BladeNet label more frames from the session videos itself (sure + steady finds only)
    3. refreshes RangeNet's distance data (depth model on the videos + the depth helper's
       confusing moments) and retrains it
    4. retrains BladeNet
    5. retrains the coach and the sword model on everything
    6. rebuilds the laptop bundle
and writes reports/night/night_<date>.md. A new BladeNet or RangeNet is only installed if it does at
least as well on the held-out frames as the one in use (the old one goes to backups/models/).

Crash safety (the PC has had GPU crashes + reboots):
  - the report is rewritten after every step, and reports/night/running.json says which step is
    running, so the next run reports where a crashed run stopped
  - models are installed with an atomic rename; the coach and sword model are backed up before
    retraining, and any model file that no longer opens (cut off by a reboot) is put aside and the
    newest backup restored, both after the coach step and at the start of every run
  - a GPU error (CUDA, out of memory) stops the run: later steps are skipped, not run on a
    broken GPU
  - a step is skipped when the disk has less than --min-free-gb free (default 10 GB)

Fair "as good as" checks:
  - BladeNet / RangeNet are compared on held-out frames that NEITHER model trained on: the held-out
    frame names of each installed model are kept next to it (<model>.heldout.json), because the
    held-out split moves as labels are added
  - the coach and sword model are compared on held-out play (the end of every session); the old one
    stays unless the new one is at most 1% worse (--no-coach-gate: replace them every night, as before)
A step whose inputs haven't changed since its last good run is skipped (--force runs everything).
The report starts with the game versions the coach trains on.

    python tools/akayuki_night.py              run it now
    python tools/akayuki_night.py --quick      skip BladeNet retraining (~15 min instead of ~35)
    python tools/akayuki_night.py --schedule   print the Windows command that runs it every night
    python tools/akayuki_night.py --force      run every step even if nothing changed

Don't play while it runs: it uses the GPU.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time
import traceback
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

TOLERANCE = 0.01          # a new model may score this much lower and still count as "as good"
KEEP_BACKUPS = 5          # previous versions kept per model (older ones are removed)
MIN_FREE_GB = 10.0        # default for --min-free-gb: below this a step is skipped (a setting, not a measurement)
MIN_GATE_FRAMES = 30      # BladeNet: fewer fair held-out frames than this -> keep the old model (a setting)
MIN_GATE_SWORDS = 30      # RangeNet: the same, in held-out sword showings
GPU_ERROR_WORDS = ("cuda", "cudnn", "cublas", "out of memory", "device-side", "nvml", "acceleratorerror")


def _backup_folder():
    return P.BACKUPS / "models"


def _backup_pattern(path):
    """only this script's copies: <name>_YYYYmmdd_HHMM<suffix>"""
    return re.compile(rf"^{re.escape(path.stem)}_\d{{8}}_\d{{4}}{re.escape(path.suffix)}$")


def _backup(path):
    """copy `path` to backups/models/<name>_<time><suffix> (keeping the newest KEEP_BACKUPS)"""
    path = pathlib.Path(path)
    if not path.exists():
        return None
    folder = _backup_folder()
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{path.stem}_{datetime.datetime.now():%Y%m%d_%H%M}{path.suffix}"
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(path, tmp)
    os.replace(tmp, dst)                           # a reboot mid-copy leaves only a .tmp, never a bad backup
    pat = _backup_pattern(path)
    old = sorted(p for p in folder.iterdir() if pat.match(p.name))
    for p in old[:-KEEP_BACKUPS]:
        p.unlink()
    return dst


def _install(cand, target):
    """put the candidate in place of `target`: back the old one up, then an atomic rename on the same
    drive (a crash leaves either the old file or the new one, never half a file)"""
    target = pathlib.Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    _backup(target)
    tmp = target.with_name(target.name + ".installing")
    shutil.copy2(cand, tmp)                        # debug/ may be on another drive one day: copy first
    os.replace(tmp, target)
    pathlib.Path(cand).unlink()


def file_ok(path):
    """True if a saved model file is whole. torch.save writes a zip, so a file cut off by a reboot
    fails the zip check (CPU only, no torch needed). Not a zip at all (old pickle format): trusted."""
    path = pathlib.Path(path)
    if not path.exists():
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        if head != b"PK\x03\x04":
            return path.stat().st_size > 0
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (OSError, zipfile.BadZipFile, EOFError, ValueError):
        return False


def repair(path):
    """if `path` no longer opens: move it aside to backups/models/ and restore the newest backup.
    -> message, or "" when the file is fine (or there is none)"""
    path = pathlib.Path(path)
    if file_ok(path):
        return ""
    folder = _backup_folder()
    folder.mkdir(parents=True, exist_ok=True)
    bad = folder / f"{path.stem}_damaged_{datetime.datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
    os.replace(path, bad)                          # kept, never deleted
    pat = _backup_pattern(path)
    good = [p for p in sorted(folder.iterdir(), reverse=True) if pat.match(p.name) and file_ok(p)]
    if not good:
        return f"{path.name} was damaged (moved to {bad.name}); no good backup to restore"
    tmp = path.with_name(path.name + ".restoring")
    shutil.copy2(good[0], tmp)
    os.replace(tmp, path)
    return f"{path.name} was damaged (moved to {bad.name}); restored {good[0].name}"


def _model_files():
    """every model file night school writes, where training actually saves it (model packs respected)"""
    return [P.save_path(p) for p in (P.COACH_NET, P.DUEL_NET, P.BLADE_NET, P.RANGE_NET)]


def is_gpu_error(e):
    text = f"{type(e).__name__} {e}".lower()
    return any(w in text for w in GPU_ERROR_WORDS)


def free_gb(path=None):
    return shutil.disk_usage(path or P.ROOT).free / 1e9


def heldout_file(model_path):
    """<model>.heldout.json next to a model: the held-out names it was checked on (never trained on)"""
    model_path = pathlib.Path(model_path)
    return model_path.with_name(model_path.stem + ".heldout.json")


def read_heldout(model_path):
    try:
        return set(json.loads(heldout_file(model_path).read_text(encoding="utf-8"))["names"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_heldout(model_path, names, what):
    f = heldout_file(model_path)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps({"about": f"{what} held out (never trained on) when this model was made; night "
                                        "school compares models only on names held out for both",
                               "written": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
                               "names": sorted(names)}, indent=0), encoding="utf-8")
    os.replace(tmp, f)


def fair_names(current, old_model_path, guess=None):
    """held-out names to compare an old and a new model on -> (names, how)
    current: names held out from the new model. The old model's own list (its .heldout.json) is
    intersected with it. Without that list: `guess()` -> True when the old model was made on the
    same split (same counts), else all of `current`, flagged as biased towards the old model."""
    old = read_heldout(old_model_path)
    if old is not None:
        return current & old, "held out for both models"
    if guess is not None and guess():
        return set(current), "same split as the old model (same frame counts; no held-out list yet)"
    return set(current), ("BIASED towards the old model: it has no held-out list, so it may have trained "
                          "on some of these")


def fingerprint(*paths):
    """sha1 of (name, size, modified time) of these files / of everything in these folders"""
    h = hashlib.sha1()
    for base in paths:
        base = pathlib.Path(base)
        files = sorted(base.rglob("*")) if base.is_dir() else [base]
        for f in files:
            try:
                st = f.stat()
            except OSError:
                h.update(f"{f}|missing".encode())
                continue
            if f.is_file():
                h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _session_videos():
    return sorted(P.VIDEO.glob("session_*.mp4"))


def step_inputs():
    """what each step reads (a step is skipped when this hasn't changed since its last good run);
    steps not listed always run (the re-read skips unchanged sessions itself)"""
    labels = P.FRAMES / "labels.json"
    vids = _session_videos()
    models = [P.save_path(p) for p in (P.COACH_NET, P.DUEL_NET, P.BLADE_NET, P.RANGE_NET)]
    return {
        "BladeNet self-labelling": lambda: fingerprint(*vids, P.save_path(P.BLADE_NET)),
        "RangeNet (enemy distance)": lambda: fingerprint(labels, P.DEPTH_TEACHER, P.RANGE_DATA / "helper",
                                                         *vids, P.save_path(P.RANGE_NET)),
        "BladeNet retraining": lambda: fingerprint(labels, P.save_path(P.BLADE_NET)),
        "Coach + sword model": lambda: fingerprint(*sorted(P.SESSIONS.glob("session_*.npz")),
                                                   P.save_path(P.COACH_NET), P.save_path(P.DUEL_NET)),
        "Laptop bundle": lambda: fingerprint(*models),
    }


def game_versions():
    """-> report lines: which game versions the coach's training sessions come from"""
    try:
        meta = json.loads(P.LEGACY_META.read_text(encoding="utf-8")).get("sessions", {})
    except (OSError, ValueError):
        meta = {}
    for mf in sorted(P.SESSIONS.glob("*/meta.json")):            # recorder v2 sessions
        try:
            meta[mf.parent.name] = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    used = [f.stem for f in sorted(P.SESSIONS.glob("session_*.npz"))]
    by, untagged = {}, []
    for s in used:
        v = (meta.get(s) or {}).get("game_version")
        (by.setdefault(v, []).append(s) if v else untagged.append(s))
    parts = [f"{v} x{len(n)}" for v, n in sorted(by.items())] + ([f"untagged x{len(untagged)}"] if untagged else [])
    out = [f"- Coach training sessions by game version: {', '.join(parts) or 'none'}"]
    if len(by) + bool(untagged) > 1:
        out.append("  - Mixed versions are pooled in one model (design 0g: don't pool timing data across "
                   "versions). Night school doesn't split them yet.")
    if untagged:
        out.append(f"  - No game version for: {', '.join(untagged)} (add it to {P.LEGACY_META.name})")
    v2 = [d.name for d in sorted(P.SESSIONS.glob("*/states.npz"))]
    if v2:
        out.append(f"  - {len(v2)} recorder v2 session(s) are not used by night school yet")
    held = [f for f in sorted(P.HELDOUT.glob("session_*.npz")) if "." not in f.stem] if P.HELDOUT.exists() else []
    hv = sorted({(meta.get(f.stem) or {}).get("game_version") or "untagged" for f in held})
    out.append(f"- Held-out sessions (data/heldout/, never trained on): {len(held)}"
               + (f", game version {', '.join(hv)}" if held else ""))
    return out


def prune_videos(keep):
    """delete the footage of all but the newest `keep` sessions, but only footage already
    re-read with the current vision (its readings are in the session file)"""
    import numpy as np
    import akayuki_reread as RR
    tag = RR.net_tag()
    vids = sorted(P.VIDEO.glob("session_*.mp4"))
    freed, n = 0, 0
    for v in vids[:-keep] if keep > 0 else vids:
        npz = P.SESSIONS / f"{v.stem}.npz"
        try:
            done = npz.exists() and str(np.load(npz).get("reread_tag", "")) == tag
        except Exception:
            done = False
        if not done:
            continue
        for p in (v, v.with_suffix(".times.npy")):
            if p.exists():
                freed += p.stat().st_size
                p.unlink()
        n += 1
    return f"deleted the footage of {n} older session(s) ({freed / 1e9:.1f} GB), kept the newest {keep}"


# ------------------------------------------------------------------------------------ steps
def step_reread():
    import akayuki_reread as RR
    files = sorted(P.SESSIONS.glob("session_*.npz"))
    res = [RR.reread(f) for f in files]
    n = sum(r.startswith("updated") for r in res)
    return f"{n} session(s) re-read with the current vision, {len(files) - n} unchanged / without video"


def step_selftrain():
    import akayuki_bladenet as B
    added = B.selftrain()
    return f"{added or 0} frames labelled by BladeNet itself (half weight in training)"


GATE = "v1"     # --gate v2: BladeNet / RangeNet go through the promotion rule (akayuki_promote.py, M4)


def _gate_v2(role):
    """the stricter promotion rule (always-on design 4.2): two frozen-mode challengers in version folders,
    paired bootstrap, slice guards; installs only if both seeds pass"""
    import akayuki_promote as PR
    res = PR.gate(role, post=lambda m: print(m, flush=True))
    return ("installed: " if res["decision"] == "install" else "kept the old one: ") + res["why"]


def step_rangenet():
    import akayuki_range as R
    if GATE == "v2":
        R.build_data()
        R.build_video_data()
        return _gate_v2("range")
    R.build_data()
    R.build_video_data()
    cand = P.DEBUG / "range_net_candidate.pt"
    P.DEBUG.mkdir(exist_ok=True)
    new = R.train(path=cand)
    if new is None:
        return "not enough data yet"
    import torch
    _, val = R._split(R._all_samples())
    cur = {s[3] for s in val}
    target = P.save_path(R.NET_PATH)
    if not R.NET_PATH.exists():
        _install(cand, target)
        write_heldout(target, cur, "sword showings (frame names)")
        return f"installed (first one): held-out rank corr {new['rank_corr']:+.2f}"
    names, how = fair_names(cur, target)
    fair = [s for s in val if s[3] in names]
    if len(fair) < MIN_GATE_SWORDS:
        return (f"kept the old one: only {len(fair)} sword showings held out for both models "
                f"(need {MIN_GATE_SWORDS}; {how})")
    est = R.RangeEstimator()
    old = R.evaluate(est.net, fair, {}, est.dev)
    net = R.RangeNet()
    net.load_state_dict(torch.load(cand, map_location="cpu", weights_only=False)["state"])
    new = R.evaluate(net.to(est.dev), fair, {}, est.dev)
    detail = f"rank corr new {new['rank_corr']:+.2f} vs old {old['rank_corr']:+.2f} on {len(fair)} sword showings, {how}"
    if new["rank_corr"] >= old["rank_corr"] - TOLERANCE:
        _install(cand, target)
        write_heldout(target, cur, "sword showings (frame names)")
        return "installed: " + detail
    return "kept the old one: " + detail


def step_bladenet():
    if GATE == "v2":
        return _gate_v2("blade")
    import akayuki_bladenet as B
    cand = P.DEBUG / "blade_net_candidate.pt"
    P.DEBUG.mkdir(exist_ok=True)
    items = B.dataset()
    val, _ = B.split(items)
    cur = {it[0].name for it in val}
    if B.train(path=cand) is None:
        return "not enough labelled frames yet"
    target = P.save_path(B.NET_PATH)
    if not B.NET_PATH.exists():
        new = B.evaluate_like_coach(cand)
        _install(cand, target)
        write_heldout(target, cur, "labelled frames")
        return f"installed (first one): held-out F1 {new['f1']:.2f} on {new['frames']} frames"

    def same_split():
        import torch
        ck = torch.load(B.NET_PATH, map_location="cpu", weights_only=False)
        return ck.get("n_val") == len(val) and ck.get("n_train") == len(items) - len(val)
    names, how = fair_names(cur, target, same_split)
    if len(names) < MIN_GATE_FRAMES:
        return (f"kept the old one: only {len(names)} frames held out for both models "
                f"(need {MIN_GATE_FRAMES}; {how})")
    new = B.evaluate_like_coach(cand, names=names)
    old = B.evaluate_like_coach(names=names)
    detail = f"F1 new {new['f1']:.2f} vs old {old['f1']:.2f} on {new['frames']} frames ({new['n']} blades), {how}"
    if new["f1"] >= old["f1"] - TOLERANCE:
        _install(cand, target)
        write_heldout(target, cur, "labelled frames")
        return "installed: " + detail
    return "kept the old one: " + detail


COACH_GATE = True        # --no-coach-gate: replace the coach / sword model every night, as before


def step_coach():
    """The coach saves model.pt / duel.pt itself (atomically). With COACH_GATE it keeps the old ones
    unless the new ones do as well on held-out play. Night school also backs both up first and checks
    afterwards that they still open, restoring the backup if not."""
    import akayuki_coach as C
    files = [P.save_path(P.COACH_NET), P.save_path(P.DUEL_NET)]
    for f in files:
        _backup(f)
    s = C.Session()
    try:
        s.retrain(lambda m: print(m, flush=True), gate=COACH_GATE)
    finally:
        fixed = [m for m in (repair(f) for f in files) if m]
    notes = list(getattr(s, "gate_notes", []))
    msg = "; ".join(notes) if notes else ("coach and sword model retrained on all sessions" +
                                          ("" if COACH_GATE else " (no held-out check: --no-coach-gate)"))
    return msg + "".join("; " + m for m in fixed)


def step_laptop():
    import akayuki_laptop as LP
    LP.export_bundle()
    return "dist/akayuki_laptop_bundle.zip rebuilt"


def plan(quick=False, keep_videos=None):
    """[(title, fn, needs_space)] in order"""
    s = [("Re-read sessions", step_reread, True),
         ("BladeNet self-labelling", step_selftrain, True),
         ("RangeNet (enemy distance)", step_rangenet, True)]
    if not quick:
        s += [("BladeNet retraining", step_bladenet, True),
              ("Re-read with the new BladeNet", step_reread, True)]
    s += [("Coach + sword model", step_coach, True),
          ("Laptop bundle", step_laptop, True)]
    if keep_videos is not None:
        s.append(("Old footage", lambda: prune_videos(keep_videos), False))   # frees space: always allowed
    return s


# ------------------------------------------------------------------------------------ the run
def _status(msg):
    m = msg.lower()
    for word, tag in (("failed", "FAILED"), ("skipped", "skipped"), ("kept the old", "kept old"),
                      ("installed", "installed")):
        if m.startswith(word) or (tag == "kept old" and word in m):
            return tag
    return "ok"


def run(quick=False, keep_videos=None, min_free_gb=MIN_FREE_GB, steps=None, force=False, cooldown=0.0,
        inputs=None):
    started = datetime.datetime.now()
    P.REPORTS_NIGHT.mkdir(parents=True, exist_ok=True)
    out = P.REPORTS_NIGHT / f"night_{started:%Y%m%d_%H%M}.md"
    marker = P.REPORTS_NIGHT / "running.json"
    state_f = P.REPORTS_NIGHT / "state.json"        # input fingerprint of each step's last good run
    try:
        state = json.loads(state_f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    inputs = step_inputs() if inputs is None else inputs
    L = [f"# Night school {started:%Y-%m-%d %H:%M}", ""]
    t_all = time.time()

    def write_report(tail=()):
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text("\n".join(L + list(tail)) + "\n", encoding="utf-8")
        os.replace(tmp, out)

    def set_marker(step):
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(json.dumps({"started": f"{started:%Y-%m-%d %H:%M}", "step": step,
                                   "report": out.name, "pid": os.getpid()}), encoding="utf-8")
        os.replace(tmp, marker)

    # what the last run left behind
    if marker.exists():
        try:
            prev = json.loads(marker.read_text(encoding="utf-8"))
            L.append(f"- **Previous run** (started {prev.get('started', '?')}) stopped during "
                     f"\"{prev.get('step', '?')}\" (crash or reboot?). Its report so far: {prev.get('report', '?')}")
        except (OSError, ValueError):
            L.append("- **Previous run** stopped part-way (its running.json is unreadable)")
    fixed = [m for m in (repair(f) for f in _model_files()) if m]
    if fixed:
        L.append("- **Model check**: " + "; ".join(fixed))
    L.append(f"- Disk: {free_gb():.0f} GB free at the start (steps need {min_free_gb:.0f} GB)")
    try:
        L += game_versions()
    except Exception as e:
        L.append(f"- Game versions: couldn't read ({e!r})")
    L += ["", "Status: (running)", "", "## Steps", ""]
    summary_at = len(L) - 4                          # the status line, filled in after every step
    tally = {}

    stopped = None
    gpu_ran = False
    for title, fn, needs_space in (steps if steps is not None else plan(quick, keep_videos)):
        t0 = time.time()
        print(f"\n== {title}", flush=True)
        fp = None
        try:
            fp = inputs[title]() if title in inputs else None
        except Exception:
            fp = None
        if stopped:
            msg = f"skipped ({stopped})"
        elif needs_space and free_gb() < min_free_gb:
            msg = f"skipped: only {free_gb():.1f} GB free on the disk (needs {min_free_gb:.0f} GB)"
        elif fp is not None and not force and state.get(title) == fp:
            msg = "skipped: nothing new since its last good run (--force runs it anyway)"
        else:
            if cooldown > 0 and gpu_ran and needs_space:
                print(f"   (cooling down {cooldown:.0f} s)", flush=True)
                time.sleep(cooldown)
            gpu_ran = gpu_ran or needs_space
            set_marker(title)
            write_report(["", f"(running: {title})"])
            try:
                msg = fn()
            except Exception as e:
                traceback.print_exc()
                msg = f"failed: {e!r}"
                if is_gpu_error(e):
                    stopped = f"GPU error in \"{title}\": the rest of tonight's run was stopped"
                    msg += " -- GPU error: stopping here, later steps skipped"
            if not msg.startswith("failed") and fp is not None:
                state[title] = inputs[title]() if title in inputs else fp   # inputs as they are now (a step may change its own)
                tmp = state_f.with_name(state_f.name + ".tmp")
                tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
                os.replace(tmp, state_f)
        st = _status(msg)
        tally[st] = tally.get(st, 0) + 1
        L.append(f"- [{st}] **{title}** ({(time.time() - t0) / 60:.1f} min): {msg}")
        L[summary_at:summary_at + 1] = ["Status: " + ", ".join(f"{n} {k}" for k, n in tally.items())]
        print(f"   -> {msg}", flush=True)
        write_report()
    L += ["", f"Total {(time.time() - t_all) / 60:.0f} min, {free_gb():.0f} GB free at the end. BladeNet / RangeNet "
              "replaced only when at least as good on held-out frames; previous versions of every model are in "
              "backups/models/."]
    write_report()
    marker.unlink(missing_ok=True)
    print(f"\nReport: {out.relative_to(P.ROOT).as_posix()}")
    return out


EXIT_DONE, EXIT_FAILED, EXIT_SKIPPED, EXIT_GPU = 0, 1, 2, 4     # --step exit codes (always-on loop)


def run_step(title, force=False, min_free_gb=MIN_FREE_GB, result=None, quick=False, steps=None, inputs=None):
    """Run ONE step of plan() for the always-on loop (akayuki_always.py): same fingerprint skip and
    state.json record as a night, no report and no crash marker (the loop keeps its own job state).
    -> exit code: 0 done, 2 skipped (nothing new / low disk), 1 failed, 4 GPU error.
    result: write {title, status, msg, minutes} there (atomically) as the last act."""
    t0 = time.time()
    steps = plan(quick=quick) if steps is None else steps
    match = [s for s in steps if s[0] == title]
    if not match:
        raise SystemExit(f"no night step called {title!r}; steps: {', '.join(s[0] for s in steps)}")
    _, fn, needs_space = match[0]
    inputs = step_inputs() if inputs is None else inputs
    P.REPORTS_NIGHT.mkdir(parents=True, exist_ok=True)
    state_f = P.REPORTS_NIGHT / "state.json"
    try:
        state = json.loads(state_f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    try:
        fp = inputs[title]() if title in inputs else None
    except Exception:
        fp = None
    if needs_space and free_gb() < min_free_gb:
        code, msg = EXIT_SKIPPED, f"skipped: only {free_gb():.1f} GB free on the disk (needs {min_free_gb:.0f} GB)"
    elif fp is not None and not force and state.get(title) == fp:
        code, msg = EXIT_SKIPPED, "skipped: nothing new since its last good run"
    else:
        try:
            msg, code = fn(), EXIT_DONE
        except Exception as e:
            traceback.print_exc()
            msg, code = f"failed: {e!r}", (EXIT_GPU if is_gpu_error(e) else EXIT_FAILED)
        if code == EXIT_DONE and fp is not None:
            try:                                  # state.json may have changed while the step ran
                state = json.loads(state_f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = {}
            state[title] = inputs[title]() if title in inputs else fp
            tmp = state_f.with_name(state_f.name + ".tmp")
            tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
            os.replace(tmp, state_f)
    print(f"   -> {msg}", flush=True)
    if result is not None:
        result = pathlib.Path(result)
        result.parent.mkdir(parents=True, exist_ok=True)
        tmp = result.with_name(result.name + ".tmp")
        tmp.write_text(json.dumps({"title": title, "status": _status(msg), "msg": msg, "code": code,
                                   "minutes": round((time.time() - t0) / 60, 2)}), encoding="utf-8")
        os.replace(tmp, result)
    return code


def lab_python():
    """training runs on .venv-lab (CLAUDE.md); its python if it exists, else the one running this"""
    p = P.ROOT / ".venv-lab" / "Scripts" / "python.exe"
    if not p.exists():
        p = P.ROOT / ".venv-lab" / "bin" / "python"
    return p if p.exists() else pathlib.Path(sys.executable)


def schedule_command(at="03:30", python=None):
    py = pathlib.Path(python) if python else lab_python()
    return (f'schtasks /Create /TN "AKAYUKI night school" /SC DAILY /ST {at} /RL LIMITED /F '
            f'/TR "\\"{py}\\" \\"{HERE / "akayuki_night.py"}\\""')


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI night school: learn from your footage while you're away")
    ap.add_argument("--quick", action="store_true", help="skip BladeNet retraining")
    ap.add_argument("--schedule", action="store_true", help="print the command that schedules it nightly")
    ap.add_argument("--keep-videos", type=int, default=None, metavar="N",
                    help="afterwards, PERMANENTLY delete the footage of all but the newest N sessions "
                         "(only footage already re-read with the current vision; ~1 GB per 30 min of play)")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB, metavar="GB",
                    help=f"skip a step when the disk has less than this free (default {MIN_FREE_GB:.0f})")
    ap.add_argument("--force", action="store_true", help="run every step, even ones whose inputs haven't changed")
    ap.add_argument("--cooldown", type=float, default=0.0, metavar="S",
                    help="pause this many seconds between GPU steps (default 0: no pause)")
    ap.add_argument("--no-coach-gate", action="store_true",
                    help="replace the coach and sword model every night without the held-out check (old behaviour)")
    ap.add_argument("--step", metavar="TITLE", default=None,
                    help='run only this step (e.g. "BladeNet retraining") and exit: 0 done, 2 skipped, 1 failed, '
                         '4 GPU error (used by the always-on loop, akayuki_always.py)')
    ap.add_argument("--result", metavar="FILE", default=None, help="with --step: write the step's result here")
    ap.add_argument("--gate", choices=("v1", "v2"), default="v1",
                    help="v2: BladeNet and RangeNet are replaced only under the stricter promotion rule "
                         "(two seeds, bootstrap CI above 0, frozen held-out set; akayuki_promote.py). "
                         "Default v1: as before")
    a = ap.parse_args()
    global COACH_GATE, GATE
    COACH_GATE = not a.no_coach_gate
    GATE = a.gate
    if a.step:
        sys.exit(run_step(a.step, force=a.force, min_free_gb=a.min_free_gb, result=a.result, quick=a.quick))
    if a.schedule:
        py = lab_python()
        print("Run this once in a terminal to have Windows start night school every day at 03:30 "
              "(the PC must be on; it runs only when you're logged in):\n")
        print(schedule_command(python=py))
        if py == pathlib.Path(sys.executable) and ".venv-lab" not in str(py):
            print(f"\nNote: .venv-lab not found, so this uses {py}. Training is meant to run on .venv-lab.")
        print('\nTo remove it again:  schtasks /Delete /TN "AKAYUKI night school" /F')
        print("\nOptional, while the GPU power connector is suspect: cap the card's power draw. In an admin "
              "terminal, first see its allowed range:\n    nvidia-smi -q -d POWER\nthen set a limit inside "
              "that range (watts; it resets at reboot):\n    nvidia-smi -pl <watts>\nand add --cooldown 120 "
              "to the task's command to pause between GPU steps.")
        return
    lease = None
    if not os.environ.get("AKAYUKI_JOB"):        # a job of the always-on loop already runs under its lease
        import akayuki_always as ALWAYS          # stdlib-only; shares the loop's GPU lease (M3)
        if not ALWAYS.take_lease("night school"):
            print("Night school skipped: the always-on loop holds the GPU lease "
                  f"({ALWAYS.lease_path()}). Switch the loop off, or let it run the night steps itself.")
            sys.exit(EXIT_SKIPPED)
        lease = ALWAYS
    try:
        run(a.quick, a.keep_videos, a.min_free_gb, force=a.force, cooldown=a.cooldown)
    finally:
        if lease:
            lease.release_lease()


if __name__ == "__main__":
    main()
