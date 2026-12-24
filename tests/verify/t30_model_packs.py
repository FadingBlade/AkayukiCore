"""Model packs + the launcher's model picker (tools/akayuki_models.py, akayuki_paths.py, akayuki_qt.py).

    .venv-live\\Scripts\\python tests\\verify\\t30_model_packs.py
    .venv-lab\\Scripts\\python  tests\\verify\\t30_model_packs.py

No game, no GPU, nothing written in the real models/ folder: everything runs on a temporary models
folder. Checks: with no choice made every tool keeps using the files right in models/ (as before);
a pack's files are used once it is picked, and roles it doesn't ship fall back to models/; a locked
pack is never overwritten (training goes to its mine/ folder, used from then on); broken, duplicate,
not-downloaded and too-new packs can't be picked; `new` copies the current models and refuses an
existing folder; zip -> install round trip; unsafe zips refused; reset keeps your copy in backups/;
the update check reads a (local, fake) releases page. If PySide6 is installed: the picker opens, lists the packs, switches (models/active.json
+ AKAYUKI_MODEL for the tools it starts), refuses a pack it can't use, and Esc closes it; --no-motion works.
"""
import atexit
import json
import os
import pathlib
import shutil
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
atexit.register(shutil.rmtree, tmp, ignore_errors=True)
P.MODELS, P.ACTIVE_MODEL_FILE = tmp, tmp / "active.json"
P.DIST, P.BACKUPS = tmp / "_dist", tmp / "_backups"
os.environ["AKAYUKI_SETTINGS"] = str(tmp / "launcher_settings.json")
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

# ---- 4b. share / install / reset / update
import zipfile  # noqa: E402

zp = M.zip_pack("akayuki-2")
names = zipfile.ZipFile(zp).namelist()
check(zp.name == "akayuki_v2.modelpack.zip" and "akayuki_v2/model.json" in names
      and not any("/mine/" in n for n in names), f"zip: shipped files only, not mine/ ({names})")
try:
    M.install(zp)
    check(False, "install refuses a pack that is already installed")
except ValueError as e:
    check("already installed" in str(e), "install refuses a pack that is already installed")
other = pathlib.Path(tempfile.mkdtemp())
atexit.register(shutil.rmtree, other, ignore_errors=True)
with zipfile.ZipFile(other / "new.modelpack.zip", "w") as z:
    z.writestr("akayuki_v4/model.json", json.dumps({"id": "akayuki-4", "name": "Akayuki 4", "version": "4.0",
                                                     "files": {"coach": "model.pt"}}))
    z.writestr("akayuki_v4/model.pt", b"x" * 500)
pk = M.install(other / "new.modelpack.zip")
check(pk.id == "akayuki-4" and pk.folder == tmp / "akayuki_v4" and pk.usable, "install: a new pack from a zip")
check(not any(d.name.startswith(".install_") for d in tmp.iterdir()), "install leaves no temp folder behind")
for nm, members in (("evil", {"../../evil/model.json": "{}"}),
                    ("two", {"a/model.json": "{}", "b/model.json": "{}"}),
                    ("none", {"a/model.pt": "x"}),
                    ("outside", {"p/model.json": json.dumps({"id": "o", "name": "O", "version": "1",
                                                             "files": {"coach": "m.pt"}}), "p/m.pt": "x",
                                 "q/other.txt": "x"})):
    with zipfile.ZipFile(other / f"{nm}.zip", "w") as z:
        for k, v in members.items():
            z.writestr(k, v)
    try:
        M.install(other / f"{nm}.zip")
        check(False, f"unsafe zip refused: {nm}")
    except ValueError:
        check(True, f"unsafe zip refused: {nm}")
check(not (tmp.parent / "evil").exists(), "nothing written outside models/")
dest = M.reset("akayuki-2")
check(dest is not None and (dest / "model.pt").read_bytes() == b"tuned" and not (v2 / "mine").exists()
      and resolve()["coach"] == v2 / "model.pt", "reset: shipped networks again, your copy kept in backups/")
check(M.reset("akayuki-2") is None, "reset with nothing trained further does nothing")

import http.server  # noqa: E402
import threading  # noqa: E402

rel = {"tag_name": "v9.1.0", "html_url": "https://example.invalid/r",
       "assets": [{"name": "akayuki_v5.modelpack.zip", "browser_download_url": "https://example.invalid/a.zip", "size": 9},
                  {"name": "akayuki_v2.modelpack.zip", "browser_download_url": "https://example.invalid/b.zip", "size": 9},
                  {"name": "notes.txt", "browser_download_url": "https://example.invalid/n", "size": 1},
                  {"name": "plain.modelpack.zip", "browser_download_url": "http://example.invalid/p.zip", "size": 1}]}
app_rel = {"tag_name": "v1.2.0", "html_url": "https://github.com/FadingBlade/Akayuki-AI/releases/tag/v1.2.0",
           "assets": []}
model_rel = {"tag_name": "v5.0", "html_url": "https://github.com/korpf002313-jpg/akayuki-ai/releases/tag/v5.0",
             "assets": rel["assets"]}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        release = {"/app": app_rel, "/models": model_rel}.get(self.path, rel)
        body = json.dumps(release).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


srv = http.server.HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["AKAYUKI_UPDATE_URL"] = f"http://127.0.0.1:{srv.server_port}/latest"
u = M.check_update()
check(u and u["newer"] and u["version"] == "9.1.0" and [a["name"] for a in u["packs"]] == ["akayuki_v5.modelpack.zip"],
      f"update check: newer version + only new https packs ({u})")
os.environ.pop("AKAYUKI_UPDATE_URL")
os.environ["AKAYUKI_APP_UPDATE_URL"] = f"http://127.0.0.1:{srv.server_port}/app"
os.environ["AKAYUKI_MODEL_PACK_URL"] = f"http://127.0.0.1:{srv.server_port}/models"
u = M.check_update()
check(u and u["version"] == "1.2.0" and u["newer"] and "FadingBlade" in u["url"]
      and [a["name"] for a in u["packs"]] == ["akayuki_v5.modelpack.zip"],
      f"separate app and model-pack release sources ({u})")
os.environ.pop("AKAYUKI_APP_UPDATE_URL")
os.environ.pop("AKAYUKI_MODEL_PACK_URL")
os.environ["AKAYUKI_UPDATE_URL"] = "http://127.0.0.1:9/none"
check(M.check_update(timeout=1) is None, "update check offline: None, no error")
os.environ.pop("AKAYUKI_UPDATE_URL")
srv.shutdown()
srv.server_close()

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

if have_qt:
    # ---- 6. settings, setup checklist, pinned + recent, own title bar
    aq.SETTINGS_FILE = tmp / "launcher_settings.json"
    aq.save_settings({**aq.SETTINGS_DEFAULT, "titlebar": True, "setup_seen": True})
    aq.run_ui(snow=False, motion=True)
    w = aq.run_ui.window
    w.resize(1500, 920)
    w.show()
    pump(0.3)
    check(hasattr(w, "titlebar") and bool(w.windowFlags() & Qt.WindowType.FramelessWindowHint),
          "own title bar setting: borderless window with the launcher's title bar")
    w.open_settings()
    pump(0.3)
    check(w.sheet.isVisible() and w.sheet_card is None, "Settings opens in the side panel")
    w.open_setup()
    pump(0.3)
    items = w.setup_items()
    check(len(items) >= 6 and "Setup" in w.setup_b.text() and f"/{len(items)}" in w.setup_b.text(),
          f"setup checklist: {sum(i[0] for i in items)}/{len(items)} done, shown in the status bar")
    coach = next(c for c in aq.ALL_CARDS if c.key == "coach")
    w.open_sheet(coach)
    w.toggle_pin(coach)
    pump(0.1)
    st = aq.load_settings()
    quick = [rw.card.key for _it, rw in w.quick if rw is not None]
    check(st["pinned"] == ["coach"] and quick[:1] == ["coach"] and "Pinned" in w.pin_b.text(),
          "pin: saved, shown at the top of All tools")
    w.note_recent(next(c for c in aq.ALL_CARDS if c.key == "health"))
    quick = [rw.card.key for _it, rw in w.quick if rw is not None]
    check(quick == ["coach", "health"] and aq.load_settings()["recent"][0] == "health", "recent runs listed under Pinned")
    w.set_group("play")
    check(all(it.isHidden() for it, _ in w.quick), "Pinned/Recent hide when a group is picked")
    w.set_group("all")
    w.toggle_pin(coach)
    check(aq.load_settings()["pinned"] == [], "unpin")
    w.show_note("hello there")
    check(w.toast.isVisible() and "hello there" in w.toast.text(), "notes pop up as a toast")
    w.close()
    pump(0.1)

print(f"\n{len(FAILS)} FAILED" if FAILS else "\nall passed", f" (Python {sys.version.split()[0]})")
sys.exit(1 if FAILS else 0)
