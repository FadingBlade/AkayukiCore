"""Model packs + the launcher's model picker (tools/akayuki_models.py, akayuki_paths.py, akayuki_qt.py).

    .venv-live\\Scripts\\python tests\\verify\\t30_model_packs.py
    .venv-lab\\Scripts\\python  tests\\verify\\t30_model_packs.py

No game, no GPU, nothing written in the real models/ folder: everything runs on a temporary models
folder. Checks: with no choice made every tool keeps using the files right in models/ (as before);
a pack's files are used once it is picked, and roles it doesn't ship fall back to models/; a locked
pack is never overwritten (training goes to its mine/ folder, used from then on); broken, duplicate,
not-downloaded and too-new packs can't be picked; `new` copies the current models and refuses an
existing folder. If PySide6 is installed: the picker opens, lists the packs, switches (models/active.json
+ AKAYUKI_MODEL for the tools it starts), refuses a pack it can't use, and Esc closes it; --no-motion works.
"""
import json
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
os.environ.pop("AKAYUKI_MODEL", None)
import akayuki_paths as P  # noqa: E402
import akayuki_models as M  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_packs_"))
P.MODELS, P.ACTIVE_MODEL_FILE = tmp, tmp / "active.json"
for f in ("model.pt", "duel.pt", "blade_net.pt"):
    (tmp / f).write_bytes(b"local " + f.encode() * 50)


def pack(folder, files, **m):
    d = tmp / folder
    d.mkdir()
    for f in files.values():
        (d / f).write_bytes(b"pack " + f.encode() * 50)
    (d / "model.json").write_text(json.dumps(dict(m, files=files)), encoding="utf-8")
    return d


def resolve():
    P.PACK_ID, P.PACK_DIR, P.PACK = P.active_pack()
    return {r: P._net(r) for r in P.ROLE_FILES}


# ---- 1. nothing chosen: exactly the old paths
nets = resolve()
check(P.PACK_ID == "local" and all(nets[r] == tmp / f for r, f in P.ROLE_FILES.items()),
      "no choice made: every tool uses the files right in models/ (as before)")
check(P.save_path(tmp / "model.pt") == tmp / "model.pt", "no choice made: training saves where it always did")

# ---- 2. packs
v2 = pack("akayuki_v2", {"coach": "model.pt", "duel": "duel.pt"}, id="akayuki-2", name="Akayuki 2", version="2.0",
          badge="New", order=1)
pack("akayuki_lite_v1", {"coach": "model.pt"}, id="akayuki-lite", name="Akayuki Lite", version="1.0", order=2)
pack("future_v9", {"coach": "model.pt"}, id="future", name="Future", version="9", requires="99.0")
pack("dup_v1", {"coach": "model.pt"}, id="akayuki-lite", name="Copy", version="1")
pack("odd_v1", {"brain": "x.pt"}, id="odd", name="Odd", version="1")
lfs = pack("lfs_v1", {"coach": "model.pt"}, id="lfs", name="Not pulled", version="1")
(lfs / "model.pt").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 9\n")
(tmp / "nojson_v1").mkdir()                       # a folder without model.json is not a pack
(tmp / "broken_v1").mkdir()
(tmp / "broken_v1" / "model.json").write_text("{not json", encoding="utf-8")

ps = {}
for k in M.packs():
    ps.setdefault(k.id, k)                       # the first of two with the same id is the good one
order = [k.id for k in M.packs()]
check(order[0] == "akayuki-2" and order[-1] == "local", f"order: shipped packs by 'order', Your models last ({order})")
check(ps["akayuki-2"].usable and ps["akayuki-lite"].usable, "good packs can be picked")
check(not ps["future"].usable and "update" in ps["future"].problems[0], "a pack for a newer AKAYUKI can't be picked")
check(not ps["odd"].usable and "unknown role" in ps["odd"].problems[0], "unknown roles are refused")
check(not ps["lfs"].usable and "git lfs pull" in ps["lfs"].problems[0], "a not-downloaded (LFS pointer) file is reported")
check(any("used twice" in p for k in M.packs() for p in k.problems), "a duplicate id is reported")
check(not ps["broken_v1"].usable, "an unreadable model.json is reported, not a crash")
check("nojson_v1" not in ps, "a folder without model.json is not listed")
check(ps["local"].usable, "Your models can always be picked (the way back)")

# ---- 3. pick one: its files, fallbacks, locked saves
M.set_active("akayuki-2")
nets = resolve()
check(P.PACK_ID == "akayuki-2" and nets["coach"] == v2 / "model.pt" and nets["duel"] == v2 / "duel.pt",
      "picked pack: its own coach and duel files")
check(nets["blade"] == tmp / "blade_net.pt" and nets["range"] == tmp / "range_net.pt",
      "roles the pack doesn't ship fall back to models/")
before = (v2 / "model.pt").read_bytes()
out = P.save_path(nets["coach"])
check(out == v2 / "mine" / "model.pt", f"locked pack: training saves to its mine/ folder ({out})")
out.write_bytes(b"tuned")
check((v2 / "model.pt").read_bytes() == before, "the shipped file is untouched")
check(resolve()["coach"] == v2 / "mine" / "model.pt" and M.packs()[0].tuned,
      "your trained copy is used from then on (and shown as trained further)")
check(P.save_path(tmp / "blade_net.pt") == tmp / "blade_net.pt", "a fallback role still saves into models/")
check(P.save_path(tmp / "x" / "coach.pt") == tmp / "x" / "coach.pt", "other paths (epoch sweep temp files) unchanged")
os.environ["AKAYUKI_MODEL"] = "akayuki-lite"
check(resolve()["coach"] == tmp / "akayuki_lite_v1" / "model.pt", "AKAYUKI_MODEL overrides models/active.json")
os.environ["AKAYUKI_MODEL"] = "gone"
check(resolve()["coach"] == tmp / "model.pt" and P.PACK_ID == "local", "a missing pack falls back to Your models")
os.environ.pop("AKAYUKI_MODEL")

# ---- 4. the release step: new pack from the current models
dest, m = M.new_pack("akayuki_v3", "Akayuki 3", "3.0", "test", ["coach"])
check((dest / "model.pt").read_bytes() == (tmp / "model.pt").read_bytes() and m["files"] == {"coach": "model.pt"}
      and m["locked"] and m["requires"] == M.APP_VERSION, "new: copies the chosen networks + writes model.json")
try:
    M.new_pack("akayuki_v3", "Again", "3.1")
    check(False, "new refuses an existing folder")
except SystemExit:
    check(True, "new refuses an existing folder (packs are never overwritten)")

# ---- 5. the launcher's picker
try:
    import PySide6  # noqa: F401
    have_qt = True
except ImportError:
    have_qt = False
    print("skip PySide6 isn't installed here: the picker part needs it")
if have_qt:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["AKAYUKI_QT_NOEXEC"] = "1"
    import akayuki_qt as aq
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    M.set_active("local")

    def pump(s=0.4):
        t = time.time()
        while time.time() - t < s:
            QApplication.processEvents()
            time.sleep(0.01)

    for motion in (True, False):
        tag = "motion" if motion else "no-motion"
        aq.run_ui(snow=False, motion=motion)
        w = aq.run_ui.window
        w.resize(1500, 920)
        w.show()
        pump(0.3)
        check("Your models" in w.chip.text(), f"[{tag}] chip shows the model in use")
        QTest.mouseClick(w.chip, Qt.MouseButton.LeftButton)
        pump()
        names = [r.pack.name for r in w.menu.rows]
        check(w.menu.isVisible() and names[0] == "Akayuki 2" and "Your models" in names,
              f"[{tag}] picker lists the packs ({', '.join(names)})")
        row = next(r for r in w.menu.rows if r.pack.id == "akayuki-2")
        QTest.mouseClick(row, Qt.MouseButton.LeftButton)
        pump()
        saved = json.loads(P.ACTIVE_MODEL_FILE.read_text(encoding="utf-8"))["id"]
        check(saved == "akayuki-2" and os.environ.get("AKAYUKI_MODEL") == "akayuki-2" and "Akayuki 2" in w.chip.text()
              and w.toast.isVisible() and not w.menu.scrim.isVisible(),
              f"[{tag}] picking switches: models/active.json, AKAYUKI_MODEL for new runs, chip, toast")
        w.toggle_models()
        pump()
        bad = next(r for r in w.menu.rows if r.pack.id == "future")
        check(not bad.isEnabled(), f"[{tag}] a pack that can't be used is greyed out")
        w.pick_model("future")
        pump()
        check(M.active_id() == "akayuki-2", f"[{tag}] picking it anyway changes nothing")
        w.toggle_models()
        pump()
        QTest.keyClick(w, Qt.Key.Key_Escape)
        pump()
        check(not w.menu.isVisible(), f"[{tag}] Esc closes the picker")
        w.open_sheet(next(c for c in aq.ALL_CARDS if c.key == "coach"))
        pump(0.1)
        w.close_sheet()
        check(not w.sheet.isVisible(), f"[{tag}] the sheet closes at once (its picture slides away)")
        pump()
        ghosts = [c for c in w.bg.children() if type(c).__name__ == "QLabel" and c.pixmap() and not c.pixmap().isNull()
                  and c.objectName() != "toast"]
        check(not ghosts, f"[{tag}] the slide-away picture is gone afterwards")
        check(not w.motion_timer.isActive(), f"[{tag}] nothing animates while idle")
        M.set_active("local")
        os.environ.pop("AKAYUKI_MODEL", None)
        w.close()
        pump(0.1)

print(f"\n{len(FAILS)} FAILED" if FAILS else "\nall passed", f" (Python {sys.version.split()[0]})")
sys.exit(1 if FAILS else 0)
