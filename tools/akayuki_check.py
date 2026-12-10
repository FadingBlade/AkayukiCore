#!/usr/bin/env python3
"""
AKAYUKI health check - run after any change, or when something seems off.

    python tools/akayuki_check.py          everything (~1 min)
    python tools/akayuki_check.py --quick  skip the slow parts (calibration, report test)

Checks: every module imports; the vision calibration images; BladeNet's held-out scores;
that labels can be SAVED (a temp copy, with the numpy numbers that broke saving on 25/11);
every model file loads; every session file reads and lines up; how well the automatic events
agree with the kill feed across all sessions; and a full coach report on your latest session
(written to a temp folder, your real reports / advice log are not touched).
Prints PASS / WARN / FAIL per check; exit code 1 if anything FAILs.
"""
import argparse
import contextlib
import io
import json
import pathlib
import shutil
import sys
import tempfile
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402
results = []


def check(name, slow=False):
    def deco(fn):
        fn._check, fn._slow = name, slow
        return fn
    return deco


def report(status, name, detail):
    results.append(status)
    col = {"PASS": "\033[92m", "WARN": "\033[93m", "FAIL": "\033[91m"}[status]
    print(f"{col}{status}\033[0m  {name:28s} {detail}", flush=True)


@check("this PC")
def c_pc():
    """What this PC will run on, and the setup problems that hit people on other hardware first:
    model files that are Git LFS stubs, a GPU this PyTorch can't use, no ONNX Runtime, little RAM,
    a game area far from the 16:9 the HUD readers were measured on."""
    import platform
    import torch
    out, st = [f"Python {platform.python_version()}"], "PASS"
    stubs = [f.relative_to(P.ROOT).as_posix() for f in [*P.MODELS.glob("*.pt"), *P.LAPTOP_MODELS.glob("*.onnx"),
                                                       *P.TEMPLATES.rglob("*.npz")] if P.is_lfs_pointer(f)]
    if stubs:
        return "FAIL", (f"{len(stubs)} model/template files are Git LFS stubs ({stubs[0]} ...): install Git LFS, "
                        "then run  git lfs install  and  git lfs pull  in the project folder")
    dev = P.torch_device()
    if dev == "cuda":
        free, total = torch.cuda.mem_get_info()
        out.append(f"{torch.cuda.get_device_name(0)}, {total / 2 ** 30:.1f} GB VRAM, PyTorch {torch.__version__}")
    else:
        if torch.cuda.is_available():
            cc = ".".join(map(str, torch.cuda.get_device_capability(0)))
            out.append(f"{torch.cuda.get_device_name(0)} (compute {cc}) is too old for PyTorch {torch.__version__}")
        else:
            out.append(f"no CUDA GPU (PyTorch {torch.__version__})")
        try:
            import onnxruntime as ort
            dml = "DmlExecutionProvider" in ort.get_available_providers()
            out.append("coach plays in ONNX mode on " + ("DirectML (your GPU)" if dml else "the CPU"))
        except Exception:
            st = "WARN"
            out.append("ONNX Runtime missing, so the coach runs PyTorch on the CPU: "
                       "pip install onnxruntime-directml  in .venv-live")
    if sys.platform == "win32":
        import ctypes

        class MEM(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ext")]
        m = MEM()
        m.len = ctypes.sizeof(MEM)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            out.append(f"{m.total / 2 ** 30:.0f} GB RAM")
            if m.total < 7.5 * 2 ** 30:
                st = "WARN"
                out.append("under 8 GB: use --no-video and close other apps while playing")
        P.dpi_aware()
        import akayuki_vision as V
        r = V.roblox_rect()
        if r:
            aspect = r["width"] / r["height"]
            out.append(f"Roblox {r['width']}x{r['height']}")
            if not 1.70 <= aspect <= 1.90:
                st = "WARN"
                out.append(f"aspect {aspect:.2f}: the HUD readers were measured at 16:9 (1.78-1.85), "
                           "so blood bar / poise / dash readings may be off")
        else:
            out.append("Roblox not open (game area not checked)")
    return st, "; ".join(out)


@check("imports")
def c_imports():
    import importlib
    mods = ["akayuki_vision", "akayuki_bladenet", "akayuki_duel", "akayuki_coach",
            "akayuki_label", "akayuki_reread", "akayuki_agent", "akayuki_autolabel",
            "akayuki_onnx", "akayuki_laptop", "akayuki_paths", "akayuki_watch", "akayuki_depth",
            "akayuki_range", "akayuki_depthhelp", "akayuki_night"]
    bad = []
    for m in mods:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                importlib.import_module(m)
        except SystemExit:
            pass
        except Exception as e:
            bad.append(f"{m}: {e}")
    import akayuki_vision as V
    extra = "" if V._cv2 is not None else " (OpenCV missing: slower blobs, no session video)"
    return ("FAIL", "; ".join(bad)) if bad else ("PASS" if not extra else "WARN", f"{len(mods)} modules" + extra)


@check("vision calibration", slow=True)
def c_calib():
    import akayuki_vision as V
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fails = V.run_calib(P.CALIB)
    last = [l for l in buf.getvalue().splitlines() if "images as expected" in l]
    bad = [l.split()[1] for l in buf.getvalue().splitlines() if l.startswith("FAIL")]
    return ("FAIL" if fails else "PASS", (last[0].split(". Annotated")[0] if last else "?")
            + (f"  failing: {', '.join(bad)}" if bad else ""))


@check("vision speed", slow=True)
def c_speed():
    import numpy as np
    import torch
    from PIL import Image
    import akayuki_vision as V
    R = V.FrameReader()
    f = np.array(Image.open(P.CALIB / "snow_fight.png").convert("RGB"))
    for _ in range(5):
        R.read(f)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        R.read(f)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 20 * 1000
    return ("PASS" if ms < 30 else "WARN", f"{ms:.1f} ms per frame (needs < 33 for 30 readings/s)")


@check("BladeNet")
def c_bladenet():
    import akayuki_bladenet as B
    det = B.load_detector(require_good=False)
    if det is None:
        return "WARN", "no blade_net.pt yet (label frames, then train)"
    items = B.dataset()
    if not items:
        return "WARN", ("BladeNet loads; its labelled frames aren't on this PC to score it (download them with "
                        "git lfs pull --include=\"data/blade_frames/**\")")
    val, _ = B.split(items)
    m = B.evaluate(det.net, val, thr=det.thr)
    uses = ("enemy+own" if det.usable and det.own_usable else "own only" if det.own_usable
            else "enemy only" if det.usable else "neither")
    st = "PASS" if det.usable and det.own_usable else "WARN"
    return st, (f"held-out whole-frame F1 {m['f1']:.2f} (found {m['recall'] * 100:.0f}%, real "
                f"{m['precision'] * 100:.0f}%), your blade {m['own'] * 100:.0f}%; coach uses it for {uses}"
                + (" + close-ups" if det.crops and det.usable else ""))


@check("labels save")
def c_labels():
    import numpy as np
    import akayuki_bladenet as B
    labels = B.load_labels()
    if not B.LABELS.exists():
        return "WARN", "no labels.json yet"
    done = sum(1 for v in labels.values() if v.get("done") and v.get("source") == "you")
    pseudo = sum(1 for v in labels.values() if v.get("source") == "pseudo")
    tmpd = pathlib.Path(tempfile.mkdtemp())
    real = B.LABELS
    try:
        B.LABELS = tmpd / "labels.json"
        test = dict(labels)
        test["__check__.jpg"] = {"blades": [[np.float32(0.1)] * 4], "own": [np.float32(0.2)] * 4,
                                 "done": True, "source": "you"}
        B.save_labels(test)
        back = json.loads(B.LABELS.read_text())["frames"]
        ok = back["__check__.jpg"]["own"][0] == 0.2 or abs(back["__check__.jpg"]["own"][0] - 0.2) < 1e-6
    finally:
        B.LABELS = real
        shutil.rmtree(tmpd, ignore_errors=True)
    missing = [k for k in labels if not (B.FRAMES / k).exists()]
    if not ok:
        return "FAIL", "labels did not survive a save round-trip"
    return ("WARN" if missing else "PASS",
            f"{done} confirmed by you, {pseudo} self-trained; save round-trip OK"
            + (f"; {len(missing)} labels point at missing frames" if missing else ""))


@check("models load")
def c_models():
    import torch
    import akayuki_coach as C
    import akayuki_duel as D
    out, st = [], "PASS"
    if C.MODEL_PATH.exists():
        net = C.Net()
        net.load_state_dict(torch.load(C.MODEL_PATH, map_location="cpu"))
        out.append("model.pt ok")
    else:
        out.append("no model.pt yet")
        st = "WARN"
    ok, note = D.ready()
    out.append(f"duel.pt: {note}")
    if D.DUEL_PATH.exists() and D.load() is None:
        st = "WARN"
    return st, "; ".join(out)


@check("sessions")
def c_sessions():
    import numpy as np
    import akayuki_vision as V
    import akayuki_coach as C
    files = sorted(C.DATA_DIR.glob("session_*.npz"))
    stubs = [p for p in files if P.is_lfs_pointer(p)]
    files = [p for p in files if p not in stubs]
    if not files:
        return "WARN", ("no sessions recorded yet" if not stubs else f"{len(stubs)} sessions in git not downloaded "
                        "(only needed to train on them: git lfs pull --include=\"data/sessions/**\")")
    usable = old = bad = vids = 0
    for p in files:
        try:
            d = np.load(p)
            n = len(d["actions"])
            C.session_rewards(d)
            if "vision" in d.files:
                v = V.upgrade_rows(d["vision"])
                if v is None:
                    old += 1
                elif len(v) == n:
                    usable += 1
                else:
                    bad += 1
            stamp = p.stem.replace("session_", "")
            vids += (P.VIDEO / f"session_{stamp}.mp4").exists()
        except Exception:
            bad += 1
    st = "FAIL" if bad else "PASS"
    return st, (f"{len(files)} sessions: {usable} usable by the sword model, {old} from the old "
                f"30-column vision (skipped), {bad} broken; {vids} with video")


@check("events vs kill feed")
def c_events():
    import numpy as np
    import akayuki_coach as C
    agg = {}
    n = 0
    for acts, vis, ev in C.all_session_events():
        v = C.VIS.upgrade_rows(vis) if vis is not None else None
        _, num = C.event_check(ev, v if v is not None and len(v) == len(acts) else None)
        for k, x in num.items():
            agg.setdefault(k, []).append(x)
        n += 1
    if not agg:
        return "WARN", "no kill-feed / event data to compare yet"
    parts = []
    st = "PASS"
    if "flash_precision" in agg:
        p = float(np.mean(agg["flash_precision"]))
        parts.append(f"impact flashes backed by kill feed {p * 100:.0f}%")
        st = "WARN" if p < 0.5 else st
    if "death_flash" in agg:
        parts.append(f"deaths with red flash {np.mean(agg['death_flash']) * 100:.0f}%")
    if "parry_contradicted" in agg:
        c = float(np.mean(agg["parry_contradicted"]))
        parts.append(f"parries contradicted by a hit {c * 100:.0f}%")
        st = "WARN" if c > 0.3 else st
    return st, f"{n} sessions: " + ", ".join(parts)


@check("coach report", slow=True)
def c_report():
    import numpy as np
    import akayuki_coach as C
    files = sorted(C.DATA_DIR.glob("session_*.npz"))
    if not files:
        return "WARN", "no session to build a report from"
    d = np.load(files[-1])
    tmpd = pathlib.Path(tempfile.mkdtemp())
    real = (C.OUT_DIR, C.ADVICE_LOG)
    try:
        C.OUT_DIR, C.ADVICE_LOG = tmpd, tmpd / "advice_log.json"
        with contextlib.redirect_stdout(io.StringIO()):
            s = C.Session()
            n = len(d["actions"])
            s.cur = (d["frames"], d["actions"], np.arange(n, dtype=np.float32) * C.TICK)
            s.events = [(i, -1 if C.REWARD.get(k, 0) < 0 or k == "manual bad" else 1,
                         "manual" if k.startswith("manual") else k) for i, k in C.session_events(d)]
            v = C.VIS.upgrade_rows(d["vision"]) if "vision" in d.files else None
            s.vision_arr = v if v is not None and len(v) == n else None
            s.mouse_arr = d["mouse"] if "mouse" in d.files else None
            s.stamp = "check"
            path = s.write_report()
        text = path.read_text(encoding="utf-8")
        secs = [l for l in text.splitlines() if l.startswith("## ")]
        return "PASS", f"{files[-1].name}: {len(secs)} sections, {len(text)} characters"
    finally:
        C.OUT_DIR, C.ADVICE_LOG = real
        shutil.rmtree(tmpd, ignore_errors=True)


@check("laptop bundle")
def c_laptop():
    meta_p = P.LAPTOP_MODELS / "meta.json"
    if not meta_p.exists():
        return "PASS", "no laptop models exported (only needed for laptop mode)"
    meta = json.loads(meta_p.read_text())
    exported = meta_p.stat().st_mtime
    try:
        import akayuki_duel as D          # the sword model in use (v1 duel.pt or v2 duel_v2/duel.pt)
        duel_p = D.DUEL_PATH
    except Exception:
        duel_p = P.DUEL_NET
    newer = [p.name for p in (P.BLADE_NET, P.COACH_NET, duel_p)
             if p.exists() and p.stat().st_mtime > exported + 60]
    if newer:
        return "WARN", (f"exported {meta['exported']}, but {', '.join(newer)} trained since: run  "
                        "python tools/akayuki_laptop.py export  and copy the new bundle to the laptop")
    return "PASS", f"FP16 ONNX models exported {meta['exported']}, up to date"


@check("disk")
def c_disk():
    vd = P.VIDEO
    mb = sum(f.stat().st_size for f in vd.glob("*.mp4")) / 1e6 if vd.exists() else 0
    dd = sum(f.stat().st_size for f in P.SESSIONS.glob("*.npz")) / 1e6 if P.SESSIONS.exists() else 0
    free = shutil.disk_usage(P.ROOT).free / 1e9
    return ("WARN" if free < 5 else "PASS",
            f"session data {dd:.0f} MB, session video {mb:.0f} MB, {free:.0f} GB free")


def profile(seconds=30):
    """Profile the running coach with Python 3.15's sampling profiler (all threads, the watcher
    and depth-helper processes too): an HTML flame graph in reports/profiles/, plus who held Python's lock."""
    import subprocess
    pid_file = P.DEBUG / "coach.pid"
    if not pid_file.exists():
        print("Start the coach first (python tools/akayuki_coach.py); it notes its process id in debug/coach.pid.")
        return
    try:
        import profiling.sampling  # noqa: F401  (Python 3.15+)
    except ImportError:
        # The live coach runs on Python 3.13 (.venv-live); profiling.sampling only exists in 3.15 and
        # reads the target interpreter's internals, so profile a coach session started on 3.15.
        print("The sampling profiler needs Python 3.15, and the coach must run on 3.15 too while you "
              "profile it. Start it with the lab environment for that session:\n"
              "    .venv-lab\\Scripts\\python tools\\akayuki_coach.py      (or py -3.15 tools/akayuki_coach.py)\n"
              "then run  py -3.15 tools/akayuki_check.py --profile")
        return
    pid = pid_file.read_text().strip()
    P.REPORTS_PROFILES.mkdir(parents=True, exist_ok=True)
    out = P.REPORTS_PROFILES / f"profile_{time.strftime('%Y%m%d_%H%M%S')}.html"
    base = [sys.executable, "-m", "profiling.sampling", "attach", "-a", "--subprocesses", "-d", str(seconds)]
    print(f"Profiling the coach (process {pid}) for {seconds} s: keep playing ...")
    r = subprocess.run(base + ["--flamegraph", "-o", str(out), pid])
    if r.returncode != 0 or not out.exists():
        print(f"Couldn't profile process {pid}: is the coach still running? (an old debug/coach.pid "
              "is left behind if the coach crashed)")
        return
    print(f"Flame graph: {out.relative_to(P.ROOT).as_posix()}  (open it in a browser)")
    print("\nWho held Python's lock (the vision waits while someone else does):")
    subprocess.run(base[:-2] + ["-d", str(min(seconds, 10)), "--mode", "gil", "--pstats", "--sort", "tottime",
                                "-l", "15", pid])


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI health check")
    ap.add_argument("--quick", action="store_true", help="skip the slow checks")
    ap.add_argument("--profile", type=int, nargs="?", const=30, metavar="SECONDS",
                    help="instead: profile the running coach (Python 3.15 sampling profiler)")
    a = ap.parse_args()
    if a.profile:
        profile(a.profile)
        return
    if sys.platform == "win32":
        import os
        os.system("")                     # enable colours in the Windows console
    checks = [v for v in globals().values() if callable(v) and hasattr(v, "_check")]
    for fn in checks:
        if a.quick and fn._slow:
            continue
        try:
            st, detail = fn()
        except Exception as e:
            st, detail = "FAIL", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        report(st, fn._check, detail)
    nf, nw = results.count("FAIL"), results.count("WARN")
    print(f"\n{len(results) - nf - nw} passed, {nw} warnings, {nf} failed")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
