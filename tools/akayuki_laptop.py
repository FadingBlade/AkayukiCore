#!/usr/bin/env python3
"""
AKAYUKI laptop mode - play on the laptop, train on the desktop.

The laptop (no NVIDIA GPU) runs the coach with the desktop's trained models frozen as FP16
ONNX files on DirectML, and never trains. Everything it records goes to outbox/, you send that
back, and the desktop trains on it and makes a new bundle.

ON THE DESKTOP
    python tools/akayuki_laptop.py export          export the current models (FP16 ONNX), check them,
                                             and build dist/akayuki_laptop_bundle.zip
    python tools/akayuki_laptop.py import FILE.zip add sessions sent back from the laptop to
                                             data/sessions, data/video and data/blade_frames
    python tools/akayuki_laptop.py import FILE.zip --train
                                             ...then re-read them with the desktop vision,
                                             retrain the coach + sword model, and export a new
                                             bundle for the laptop

ON THE LAPTOP (unzip the bundle into a folder, install setup/requirements_laptop.txt)
    python tools/akayuki_laptop.py check           is DirectML working, and how fast is everything
    python tools/akayuki_coach.py --laptop         play with the coach (no training)
    python tools/akayuki_laptop.py pack            zip what outbox/ recorded since the last pack
                                             -> dist/akayuki_sessions_<time>.zip: send it to the desktop
"""
import argparse
import json
import pathlib
import shutil
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

OUTBOX = P.OUTBOX
BUNDLE = P.LAPTOP_BUNDLE
# paths relative to the project folder (P.ROOT); the bundle keeps the same layout
CODE = [f"tools/{f}" for f in (
            "akayuki_paths.py", "akayuki_coach.py", "akayuki_watch.py", "akayuki_vision.py", "akayuki_duel.py",
            "akayuki_range.py", "akayuki_timing.py",
            "akayuki_depth.py", "akayuki_depthhelp.py", "akayuki_night.py",   # (desktop jobs; imported by the check)
            "akayuki_bladenet.py", "akayuki_onnx.py", "akayuki_laptop.py", "akayuki_check.py",
            "akayuki_reread.py", "akayuki_agent.py", "akayuki_label.py", "akayuki_autolabel.py",
            # imported at module level by bladenet / reread and by the agent (audit 11 Dec: without them
            # BladeNet never loaded on the laptop, silently). A missing file is skipped by the zip loop.
            "akayuki_videoread.py", "akayuki_still_guard.py")] + [
        "models/range_net.pt",                               # enemy distance (tiny: runs on the CPU)
        "akayuki.py", "assets/game_knowledge.json", "setup/requirements_laptop.txt", "README.md"]
# bundle folders (laptop needs no .pt files, data or backups)
BUNDLE_DIRS = [P.LAPTOP_MODELS, P.TEMPLATES, P.CALIB]
# what goes laptop -> desktop: outbox/<name> on the laptop -> its folder on the desktop
SEND = {"sessions": (P.OUTBOX_SESSIONS, P.SESSIONS), "video": (P.OUTBOX_VIDEO, P.VIDEO),
        "blade_frames": (P.OUTBOX_FRAMES, P.FRAMES),
        "blade_motion": (P.OUTBOX_FRAMES / "motion", P.FRAMES / "motion")}   # motion maps of those frames


# ---------------------------------------------------------------------- desktop
def export_bundle():
    import akayuki_onnx as O
    print("Exporting the current models to FP16 ONNX (models/laptop/):")
    meta = O.export()
    print("Checking the ONNX files against PyTorch...")
    verify(meta)
    BUNDLE.parent.mkdir(exist_ok=True)
    if BUNDLE.exists():
        BUNDLE.unlink()
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            if (P.ROOT / f).exists():
                z.write(P.ROOT / f, f)
        guide = P.DOCS / "LAPTOP.md"
        if guide.exists():
            z.write(guide, "docs/LAPTOP.md")
        for folder in BUNDLE_DIRS:
            for p in sorted(folder.rglob("*")):
                if p.is_file() and not p.name.startswith("_"):
                    z.write(p, p.relative_to(P.ROOT).as_posix())
    print(f"\nBundle: {BUNDLE.relative_to(P.ROOT).as_posix()} ({BUNDLE.stat().st_size / 1e6:.1f} MB). Copy it "
          "to the laptop, unzip it into a folder, and follow docs/LAPTOP.md.")


def verify(meta):
    """the exported graphs must give what PyTorch gives (onnxruntime if this Python has it,
    else onnx's reference runner on the small coach graphs only)"""
    import os
    import numpy as np
    import torch
    import akayuki_onnx as O
    import akayuki_coach as C
    have_ort = bool(O.providers_available())
    if not have_ort:
        os.environ["AKAYUKI_ONNX_REFERENCE"] = "1"
        O._REFERENCE = True
    net = C.Net()
    net.load_state_dict(torch.load(C.MODEL_PATH, map_location="cpu"))
    net.eval()
    x = torch.rand(4, 6, C.FH, C.FW)
    with torch.no_grad():
        e32 = net.embed(x)
    e16 = O.OnnxCoachNet().embed(x)
    d = float((e32 - e16).abs().max() / (e32.abs().max() + 1e-6))
    print(f"  coach network: largest difference {d * 100:.2f}% of its range "
          f"({'onnxruntime' if have_ort else 'onnx reference runner'})")
    if d > 0.02:
        raise SystemExit("ONNX export doesn't match PyTorch: not making a bundle")


def import_sessions(zpath, train=False):
    import numpy as np
    zpath = pathlib.Path(zpath)
    added = {d: 0 for d in SEND}
    skipped = 0
    new_sessions = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            parts = pathlib.PurePosixPath(name).parts
            # only the three folders, plain file names, nothing that climbs out of them
            if info.is_dir() or len(parts) != 2 or parts[0] not in SEND or ".." in parts \
                    or parts[1].startswith((".", "/", "\\")) or ":" in parts[1]:
                continue
            dest = SEND[parts[0]][1] / parts[1]
            if dest.exists():
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            added[parts[0]] += 1
            if parts[0] == "sessions" and parts[1].endswith(".npz"):
                new_sessions.append(dest)
    print(f"Imported from {zpath.name}: {added['sessions']} session files, {added['video']} "
          f"video files, {added['blade_frames']} frames for labelling ({skipped} already here).")
    for p in new_sessions:
        d = np.load(p)
        print(f"  {p.name}: {len(d['actions'])} moments ({len(d['actions']) * 0.25 / 60:.1f} min)")
    if not train:
        print("\nNext:  python tools/akayuki_laptop.py import FILE.zip --train   (or by hand: "
              "akayuki_reread.py, akayuki_coach.py --train-only, akayuki_laptop.py export)")
        return
    if new_sessions:
        import akayuki_reread as RR
        print("\nRe-reading the laptop sessions with the desktop vision (BladeNet + close-ups):")
        for p in new_sessions:
            print(f"  {p.name}: {RR.reread(p, force=True)}")
    import akayuki_coach as C
    print("\nRetraining the coach and sword model on everything:")
    C.Session().retrain(print)
    print()
    export_bundle()


# ----------------------------------------------------------------------- laptop
def pack(all_files=False):
    log_p = OUTBOX / "packed.json"
    done = set(json.loads(log_p.read_text())) if (log_p.exists() and not all_files) else set()
    files = [(k, p) for k, (src, _) in SEND.items() for p in sorted(src.glob("*")) if p.is_file()]
    new = [(k, p) for k, p in files if p.relative_to(OUTBOX).as_posix() not in done]
    if not new:
        print("Nothing new in outbox/ since the last pack (use --all to pack everything again).")
        return
    P.DIST.mkdir(exist_ok=True)
    out = P.DIST / f"akayuki_sessions_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:     # npz / mp4 / jpg are already compressed
        for k, p in new:
            z.write(p, f"{k}/{p.name}")                         # <what>/<file>: see SEND
    done |= {p.relative_to(OUTBOX).as_posix() for _, p in new}
    new = [p for _, p in new]
    log_p.write_text(json.dumps(sorted(done)))
    n = sum(1 for p in new if p.suffix == ".npz")
    print(f"Packed {n} session(s), {len(new)} files -> dist/{out.name} ({out.stat().st_size / 1e6:.0f} MB).")
    print("Send that file to the desktop and run there:  python tools/akayuki_laptop.py import "
          f"{out.name} --train")


def check():
    import numpy as np
    import torch
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})")
    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
        print(f"ONNX Runtime {ort.__version__}: {', '.join(provs)}")
        if "DmlExecutionProvider" not in provs:
            print("  ! DirectML is missing: pip uninstall onnxruntime, then pip install onnxruntime-directml")
    except ImportError:
        print("ONNX Runtime missing: pip install onnxruntime-directml  (needs Python 3.13 or older)")
        return
    import akayuki_onnx as O
    try:
        meta = O.load_meta()
    except FileNotFoundError as e:
        print(e)
        return
    print(f"Models exported {meta['exported']} (FP16): "
          + ", ".join(f"{k} {v} MB" for k, v in meta["files"].items()))
    import akayuki_vision as V
    V.DEV = "cpu"
    V.DETECTOR_FACTORY = lambda: O.OnnxBladeDetector(meta)
    torch.set_num_threads(4)
    from PIL import Image
    R = V.FrameReader()
    print(f"Vision: {R.steel_mode}")
    f = np.array(Image.open(P.CALIB / "snow_fight.png").convert("RGB"))
    for _ in range(3):
        R.read(f)
    t = time.perf_counter()
    for _ in range(15):
        R.read(f)
    ms = (time.perf_counter() - t) / 15 * 1000
    import akayuki_coach as C
    budget = 1000 / C.LAPTOP_VISION_HZ
    print(f"  one reading: {ms:.0f} ms (laptop mode reads {C.LAPTOP_VISION_HZ}/s = {budget:.0f} ms each)"
          + ("  OK" if ms < budget * 0.7 else "  TOO SLOW: lower LAPTOP_VISION_HZ in akayuki_coach.py"))
    cn = O.OnnxCoachNet()
    x = torch.rand(2, 6, C.FH, C.FW)
    t = time.perf_counter()
    for _ in range(20):
        cn.embed(x)
    print(f"  coach network: {(time.perf_counter() - t) / 20 * 1000:.1f} ms per call ({cn.e.provider})")
    print("\nCalibration images (the same checks as the desktop):")
    fails = V.run_calib(P.CALIB)
    print("All good." if not fails else f"{fails} calibration image(s) differ: tell the desktop side.")


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI laptop mode: export / check / pack / import")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export", help="(desktop) FP16 ONNX models + bundle zip for the laptop")
    im = sub.add_parser("import", help="(desktop) add sessions sent back from the laptop")
    im.add_argument("zip")
    im.add_argument("--train", action="store_true", help="then re-read, retrain and re-export")
    pk = sub.add_parser("pack", help="(laptop) zip what outbox/ recorded, to send to the desktop")
    pk.add_argument("--all", action="store_true", help="include files already packed before")
    sub.add_parser("check", help="(laptop) is DirectML working, how fast is it")
    a = ap.parse_args()
    if a.cmd == "export":
        export_bundle()
    elif a.cmd == "import":
        import_sessions(a.zip, a.train)
    elif a.cmd == "pack":
        pack(a.all)
    else:
        check()


if __name__ == "__main__":
    main()
