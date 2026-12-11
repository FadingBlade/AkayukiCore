#!/usr/bin/env python3
"""Test 44 (code audit 11 Dec 2026, reports/code_audit_20261211.md): training tools.

T-H1 the laptop bundle ships every akayuki_* module its tools import (BladeNet needed akayuki_videoread).
T-H2 BladeNet / RangeNet / the bot's agent.pt are saved through a temporary file, and a model in models/ that
     is replaced is backed up first (P.save_model).
T-M2 RangeNet's held-out split also drops depth-helper frames taken within 3 s of a held-out frame.
T-M5 a GPU error while the sword model trains after a session is raised (night school stops), not swallowed.
T-L1 BladeNet's nearness count is of distinct frames, not of frames shown twice.
No GPU, no training: temporary folders and source checks only.
"""
import ast
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_paths as P  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def section(name, fn):
    global fails
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"FAIL {name} crashed: {type(e).__name__}: {e}")


def h1():
    import akayuki_laptop as LT
    shipped = {pathlib.Path(c).stem for c in LT.CODE if c.startswith("tools/") and c.endswith(".py")}
    missing = {}
    for c in LT.CODE:
        if not (c.startswith("tools/") and c.endswith(".py")) or not (ROOT / c).exists():
            continue                                              # the bundle skips missing files too
        tree = ast.parse((ROOT / c).read_text(encoding="utf-8-sig"))
        for node in tree.body:                                    # module-level imports only (run at import)
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                if n.startswith("akayuki_") and n not in shipped and (ROOT / "tools" / f"{n}.py").exists():
                    missing.setdefault(c, set()).add(n)
    check("T-H1 every module-level akayuki_* import of a shipped tool is shipped too", not missing, str(missing))


def h2():
    import torch
    check("T-H2 akayuki_paths.save_model exists", hasattr(P, "save_model"))
    with tempfile.TemporaryDirectory() as td:
        old_models, old_backups = P.MODELS, P.BACKUPS
        P.MODELS, P.BACKUPS = pathlib.Path(td) / "models", pathlib.Path(td) / "backups"
        try:
            import akayuki_night as N
            P.MODELS.mkdir()
            f = P.MODELS / "blade_net.pt"
            torch.save({"v": 1}, f)
            P.save_model({"v": 2}, f)
            check("T-H2 the new model is in place", torch.load(f)["v"] == 2)
            bk = list((P.BACKUPS / "models").glob("blade_net_*.pt"))
            check("T-H2 the replaced model was backed up", len(bk) == 1 and torch.load(bk[0])["v"] == 1, str(bk))
            check("T-H2 no temporary file left", not list(P.MODELS.glob("*.saving")))
            out = pathlib.Path(td) / "debug" / "cand.pt"
            out.parent.mkdir()
            P.save_model({"v": 3}, out)
            P.save_model({"v": 4}, out)
            check("T-H2 files outside models/ (night school candidates) aren't backed up",
                  len(list((P.BACKUPS / "models").glob("cand_*.pt"))) == 0)
        finally:
            P.MODELS, P.BACKUPS = old_models, old_backups
    for rel in ("tools/akayuki_bladenet.py", "tools/akayuki_range.py", "tools/akayuki_agent.py"):
        src = (ROOT / rel).read_text(encoding="utf-8-sig")
        trainer = src.split("\ndef train(", 1)[1].split("\ndef ", 1)[0] if "\ndef train(" in src else src
        check(f"T-H2 {rel} train() saves with P.save_model / C.P.save_model",
              "save_model(" in trainer and "torch.save(" not in trainer)


def m2():
    import akayuki_range as R
    import akayuki_bladenet as B
    held = "live_20261209_180500_3.jpg"
    old = (B.split, B.dataset, R.VIDEO_SAMPLES)
    B.dataset = lambda: []
    B.split = lambda items: ([(pathlib.Path(held), None, None, None)], [])
    R.VIDEO_SAMPLES = pathlib.Path(tempfile.gettempdir()) / "no_such_video_samples.json"
    try:
        s = [(None, None, 0.5, held), (None, None, 0.5, "helper/20261209_180501_000123"),
             (None, None, 0.5, "helper/20261209_181500_000999"), (None, None, 0.5, "live_20261209_190000_0.jpg")]
        tr, va = R._split(s)
    finally:
        B.split, B.dataset, R.VIDEO_SAMPLES = old
    names = [x[3] for x in tr]
    check("T-M2 a helper frame 1 s from a held-out frame is left out of training",
          "helper/20261209_180501_000123" not in names, str(names))
    check("T-M2 a helper frame 10 min away stays in training", "helper/20261209_181500_000999" in names, str(names))


def m5():
    src = (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8")
    block = src.split("net = DUEL.train(", 1)[1].split("allowed_candidates()", 1)[0]
    check("T-M5 a GPU error in the sword-model training is raised again", "is_gpu_error" in block and "raise" in block)


def l1():
    import akayuki_bladenet as B
    items = [(pathlib.Path("a.jpg"), [[0, 0, 1, 1]], None, "you"), (pathlib.Path("b.jpg"), [], None, "you")]
    tr = items + [it for it in items if it[1]]                     # shown twice, as train() does
    old = sys.modules.get("akayuki_depth")

    class T:
        @staticmethod
        def load_teacher():
            return {"a.jpg": {"blades": [[0, 0, 1, 1]], "near": [0.7]}}
    sys.modules["akayuki_depth"] = T
    try:
        _, n = B._with_nearness(tr)
    finally:
        if old is None:
            sys.modules.pop("akayuki_depth", None)
        else:
            sys.modules["akayuki_depth"] = old
    check("T-L1 nearness counts distinct swords (1, not 2)", n == 1, f"got {n}")


for name, fn in (("T-H1", h1), ("T-H2", h2), ("T-M2", m2), ("T-M5", m5), ("T-L1", l1)):
    section(name, fn)
print(f"\nt44 training tools: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
