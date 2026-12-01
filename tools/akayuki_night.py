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

    python tools/akayuki_night.py              run it now
    python tools/akayuki_night.py --quick      skip BladeNet retraining (~15 min instead of ~35)
    python tools/akayuki_night.py --schedule   print the Windows command that runs it every night

Don't play while it runs: it uses the GPU.
"""
import argparse
import datetime
import pathlib
import shutil
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

TOLERANCE = 0.01          # a new model may score this much lower and still count as "as good"


KEEP_BACKUPS = 5          # previous versions kept per model (older ones are removed)


def _backup(path):
    if path.exists():
        folder = P.BACKUPS / "models"
        dst = folder / f"{path.stem}_{datetime.datetime.now():%Y%m%d_%H%M}{path.suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        import re                                  # only this script's copies: <name>_YYYYmmdd_HHMM
        pat = re.compile(rf"^{re.escape(path.stem)}_\d{{8}}_\d{{4}}{re.escape(path.suffix)}$")
        old = sorted(p for p in folder.iterdir() if pat.match(p.name))
        for p in old[:-KEEP_BACKUPS]:
            p.unlink()
        return dst
    return None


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


def run(quick=False, keep_videos=None):
    L = [f"# Night school {datetime.datetime.now():%Y-%m-%d %H:%M}", ""]
    t_all = time.time()

    def step(title, fn):
        t0 = time.time()
        print(f"\n== {title}", flush=True)
        try:
            msg = fn()
        except Exception as e:
            traceback.print_exc()
            msg = f"failed: {e!r}"
        L.append(f"- **{title}** ({(time.time() - t0) / 60:.1f} min): {msg}")
        print(f"   -> {msg}", flush=True)

    def reread():
        import akayuki_reread as RR
        files = sorted(P.SESSIONS.glob("session_*.npz"))
        res = [RR.reread(f) for f in files]
        n = sum(r.startswith("updated") for r in res)
        return f"{n} session(s) re-read with the current vision, {len(files) - n} unchanged / without video"

    def selftrain():
        import akayuki_bladenet as B
        added = B.selftrain()
        return f"{added or 0} frames labelled by BladeNet itself (half weight in training)"

    def rangenet():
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
            _backup(R.NET_PATH)
            shutil.move(str(cand), R.NET_PATH)
            return (f"installed: held-out rank corr {new['rank_corr']:+.2f}"
                    + (f" (was {old['rank_corr']:+.2f})" if old else ""))
        return f"kept the old one: new {new['rank_corr']:+.2f} vs {old['rank_corr']:+.2f}"

    def bladenet():
        import akayuki_bladenet as B
        cand = P.DEBUG / "blade_net_candidate.pt"
        P.DEBUG.mkdir(exist_ok=True)
        B.train(path=cand)
        new = B.evaluate_like_coach(cand)
        old = B.evaluate_like_coach() if B.NET_PATH.exists() else None
        if old is None or new["f1"] >= old["f1"] - TOLERANCE:
            _backup(B.NET_PATH)
            shutil.move(str(cand), B.NET_PATH)
            return (f"installed: held-out F1 {new['f1']:.2f}" + (f" (was {old['f1']:.2f})" if old else ""))
        return f"kept the old one: new F1 {new['f1']:.2f} vs {old['f1']:.2f}"

    def coach():
        import akayuki_coach as C
        C.Session().retrain(lambda m: print(m, flush=True))
        return "coach and sword model retrained on all sessions"

    def laptop():
        import akayuki_laptop as LP
        LP.export_bundle()
        return "dist/akayuki_laptop_bundle.zip rebuilt"

    step("Re-read sessions", reread)
    step("BladeNet self-labelling", selftrain)
    step("RangeNet (enemy distance)", rangenet)
    if not quick:
        step("BladeNet retraining", bladenet)
        step("Re-read with the new BladeNet", reread)
    step("Coach + sword model", coach)
    step("Laptop bundle", laptop)
    if keep_videos is not None:
        step("Old footage", lambda: prune_videos(keep_videos))
    L += ["", f"Total {(time.time() - t_all) / 60:.0f} min. Models replaced only when at least as good on "
              "held-out frames; previous versions are in backups/models/."]
    P.REPORTS_NIGHT.mkdir(parents=True, exist_ok=True)
    out = P.REPORTS_NIGHT / f"night_{datetime.datetime.now():%Y%m%d_%H%M}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nReport: {out.relative_to(P.ROOT).as_posix()}")
    return out


def schedule_command(at="03:30"):
    py = pathlib.Path(sys.executable)
    return (f'schtasks /Create /TN "AKAYUKI night school" /SC DAILY /ST {at} /RL LIMITED /F '
            f'/TR "\\"{py}\\" \\"{HERE / "akayuki_night.py"}\\""')


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI night school: learn from your footage while you're away")
    ap.add_argument("--quick", action="store_true", help="skip BladeNet retraining")
    ap.add_argument("--schedule", action="store_true", help="print the command that schedules it nightly")
    ap.add_argument("--keep-videos", type=int, default=None, metavar="N",
                    help="afterwards, PERMANENTLY delete the footage of all but the newest N sessions "
                         "(only footage already re-read with the current vision; ~1 GB per 30 min of play)")
    a = ap.parse_args()
    if a.schedule:
        print("Run this once in a terminal to have Windows start night school every day at 03:30 "
              "(the PC must be on; it runs only when you're logged in):\n")
        print(schedule_command())
        print('\nTo remove it again:  schtasks /Delete /TN "AKAYUKI night school" /F')
        return
    run(a.quick, a.keep_videos)


if __name__ == "__main__":
    main()
