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

    python tools/akayuki_night.py              run it now
    python tools/akayuki_night.py --quick      skip BladeNet retraining (~15 min instead of ~35)
    python tools/akayuki_night.py --schedule   print the Windows command that runs it every night

Don't play while it runs: it uses the GPU.
"""
import argparse
import datetime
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


def step_rangenet():
    import akayuki_range as R
    R.build_data()
    R.build_video_data()
    cand = P.DEBUG / "range_net_candidate.pt"
    P.DEBUG.mkdir(exist_ok=True)
    new = R.train(path=cand)
    if new is None:
        return "not enough data yet"
    old = None
    if R.NET_PATH.exists():
        est = R.RangeEstimator()
        _, val = R._split(R._all_samples())
        old = R.evaluate(est.net, val, {}, est.dev)
    if old is None or new["rank_corr"] >= old["rank_corr"] - TOLERANCE:
        _install(cand, P.save_path(R.NET_PATH))
        return (f"installed: held-out rank corr {new['rank_corr']:+.2f}"
                + (f" (was {old['rank_corr']:+.2f})" if old else ""))
    return f"kept the old one: new {new['rank_corr']:+.2f} vs {old['rank_corr']:+.2f}"


def step_bladenet():
    import akayuki_bladenet as B
    cand = P.DEBUG / "blade_net_candidate.pt"
    P.DEBUG.mkdir(exist_ok=True)
    B.train(path=cand)
    new = B.evaluate_like_coach(cand)
    old = B.evaluate_like_coach() if B.NET_PATH.exists() else None
    if old is None or new["f1"] >= old["f1"] - TOLERANCE:
        _install(cand, P.save_path(B.NET_PATH))
        return (f"installed: held-out F1 {new['f1']:.2f}" + (f" (was {old['f1']:.2f})" if old else ""))
    return f"kept the old one: new F1 {new['f1']:.2f} vs {old['f1']:.2f}"


def step_coach():
    """The coach saves model.pt / duel.pt itself (in place, no held-out gate yet). Night school backs
    both up first and checks afterwards that they still open, restoring the backup if not."""
    import akayuki_coach as C
    files = [P.save_path(P.COACH_NET), P.save_path(P.DUEL_NET)]
    for f in files:
        _backup(f)
    try:
        C.Session().retrain(lambda m: print(m, flush=True))
    finally:
        fixed = [m for m in (repair(f) for f in files) if m]
    return "coach and sword model retrained on all sessions (previous ones in backups/models/)" + \
        ("; " + "; ".join(fixed) if fixed else "")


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
def run(quick=False, keep_videos=None, min_free_gb=MIN_FREE_GB, steps=None):
    started = datetime.datetime.now()
    P.REPORTS_NIGHT.mkdir(parents=True, exist_ok=True)
    out = P.REPORTS_NIGHT / f"night_{started:%Y%m%d_%H%M}.md"
    marker = P.REPORTS_NIGHT / "running.json"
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
    L.append("")

    stopped = None
    for title, fn, needs_space in (steps if steps is not None else plan(quick, keep_videos)):
        t0 = time.time()
        print(f"\n== {title}", flush=True)
        if stopped:
            msg = f"skipped ({stopped})"
        elif needs_space and free_gb() < min_free_gb:
            msg = f"skipped: only {free_gb():.1f} GB free on the disk (needs {min_free_gb:.0f} GB)"
        else:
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
        L.append(f"- **{title}** ({(time.time() - t0) / 60:.1f} min): {msg}")
        print(f"   -> {msg}", flush=True)
        write_report()
    L += ["", f"Total {(time.time() - t_all) / 60:.0f} min, {free_gb():.0f} GB free at the end. BladeNet / RangeNet "
              "replaced only when at least as good on held-out frames; previous versions of every model are in "
              "backups/models/."]
    write_report()
    marker.unlink(missing_ok=True)
    print(f"\nReport: {out.relative_to(P.ROOT).as_posix()}")
    return out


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
    a = ap.parse_args()
    if a.schedule:
        py = lab_python()
        print("Run this once in a terminal to have Windows start night school every day at 03:30 "
              "(the PC must be on; it runs only when you're logged in):\n")
        print(schedule_command(python=py))
        if py == pathlib.Path(sys.executable) and ".venv-lab" not in str(py):
            print(f"\nNote: .venv-lab not found, so this uses {py}. Training is meant to run on .venv-lab.")
        print('\nTo remove it again:  schtasks /Delete /TN "AKAYUKI night school" /F')
        return
    run(a.quick, a.keep_videos, a.min_free_gb)


if __name__ == "__main__":
    main()
