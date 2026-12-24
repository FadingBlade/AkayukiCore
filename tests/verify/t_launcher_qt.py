"""Launcher test (akayuki_qt.py): presses every button of the PySide6 launcher in an off-screen window.

    .venv-live\\Scripts\\python tests\\verify\\t_launcher_qt.py
    .venv-lab\\Scripts\\python  tests\\verify\\t_launcher_qt.py

No game needed and nothing reaches the game: the window is off-screen (QT_QPA_PLATFORM=offscreen),
clicks are Qt events inside the launcher, and every tool is started with --help added, so it only
prints its usage. Checks: every card's sheet (each switch, choice, number and file option, and the
command preview against akayuki.py), Run on every card and tile, Open on the report cards, search
and group filters, Stop (= Ctrl+C) and Force stop, tabs, Clear finished, closing with a tool
running, and that the launcher source binds no F-keys and sends no keyboard/mouse input.
"""
import os
import pathlib
import re
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["AKAYUKI_QT_NOEXEC"] = "1"
os.environ["AKAYUKI_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "launcher_settings.json")  # not the real one

import akayuki as base                   # noqa: E402
import akayuki_qt as aq                  # noqa: E402
from PySide6.QtCore import Qt            # noqa: E402
from PySide6.QtTest import QTest         # noqa: E402
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFileDialog, QLabel, QLineEdit,  # noqa: E402
                               QMessageBox, QPushButton, QTabBar)

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


# ---- 0. safety: no input to the game, no F-keys, from the launcher itself
src = (ROOT / "akayuki_qt.py").read_text(encoding="utf-8")
bad = re.findall(r"pynput|pyautogui|keyboard\b|SendInput|keybd_event|mouse_event|PostMessage|win32api", src)
check(not bad, f"akayuki_qt.py sends no keyboard/mouse input (found: {bad or 'nothing'})")
check(not re.search(r"QKeySequence\([^)]*F(7|8|9|10)\b|Key_F(7|8|9|10)\b", src), "akayuki_qt.py binds none of F7-F10")

# ---- venvs: found next to the launcher, or in the main project folder when run from a git worktree
for env in ("live", "lab"):
    py, found = aq.env_python(env)
    check(found and base.env_python(env) == (py, found), f"{env}: uses {py}")

# ---- patches: tools print --help only; nothing opens in Explorer; dialogs answer themselves
real_commands = base.Card.commands
base.Card.commands = lambda self, smoke=False: [(e, a + ["--help"]) for e, a in real_commands(self, smoke)]
opened = []
aq.open_path = lambda p: opened.append(pathlib.Path(p))
PICK = str(ROOT / "assets" / "calib" / "snow_fight.png")
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (PICK, ""))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)

app = QApplication.instance() or QApplication([])
aq.run_ui(snow=True)
w = aq.run_ui.window
screen = app.primaryScreen()
if screen:
    available = screen.availableGeometry()
    check(w.width() <= available.width() and w.height() <= available.height(),
          "initial launcher fits the available screen")
w.resize(1500, 920)
w.show()
QApplication.processEvents()


def wait(cond, secs=120):
    t = time.time()
    while time.time() - t < secs:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def click(widget):
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def sheet_widgets(kind):
    return [x for x in w.sheet.findChildren(kind) if x.isVisible()]


def console_text():
    return w.out.toPlainText()


def click_row(card):
    it = w.rows[card.key][0]
    w.list.scrollToItem(it)
    QApplication.processEvents()
    r = w.list.visualItemRect(it)
    QTest.mouseClick(w.list.viewport(), Qt.MouseButton.LeftButton, pos=r.center())
    QApplication.processEvents()


# ---- 1. every card: open its sheet from the list, set every option, Run / Open
for card in base.ALL_CARDS:
    w.set_group("all")
    w.search.clear()
    click_row(card)
    check(w.sheet.isVisible() and w.sheet_card is card, f"[{card.key}] list row opens its sheet")
    if card.action:
        n = len(opened)
        run = [b for b in sheet_widgets(QPushButton) if b.text() == "OPEN"]
        p = card.action()
        before = len(w.jobs)
        click(run[0])
        if p is not None and p.exists():
            check(len(opened) == n + 1 and opened[-1] == p, f"[{card.key}] Open opens {p.name}")
        else:
            check(len(opened) == n and w.toast.isVisible() and "nothing yet" in w.toast.text()
                  and len(w.jobs) == before, f"[{card.key}] Open with nothing yet shows a note")
        continue
    for t in [x for x in sheet_widgets(QAbstractButton) if type(x).__name__ == "Toggle"]:
        was = t.var.get()
        click(t)
        check(t.var.get() is (not was), f"[{card.key}] switch flips")
    segs = [x for x in sheet_widgets(QPushButton) if x.property("kind") == "seg"]
    for b in segs:                       # each choice once; the last one of each group stays chosen
        click(b)
        check(b.isChecked(), f"[{card.key}] choice '{b.text()}' selects")
    nums = [o for o in card.opts if isinstance(o, base.Number)]
    edits = sheet_widgets(QLineEdit)
    check(len(nums) == len(edits), f"[{card.key}] one field per number option")
    for o, e in zip(nums, edits):
        e.clear()
        QTest.keyClicks(e, "x2.5")      # the letter is refused; whole-number fields refuse the dot too
        want = "2.5" if o.flag in aq.FLOAT_FLAGS else "25"
        check(e.text() == want and o.var.get() == want, f"[{card.key}] {o.flag} takes '{want}' (got '{e.text()}')")
    for b in [x for x in sheet_widgets(QPushButton) if x.text() == "Choose…"]:
        click(b)
    check(all(o.value() == PICK for o in card.opts if isinstance(o, base.File)), f"[{card.key}] file pickers fill in")
    prev = [x for x in w.sheet.findChildren(QLabel) if x.objectName() == "preview"]
    check(bool(prev) and prev[0].text() == card.preview(), f"[{card.key}] command preview = akayuki.py's: {card.preview()}")
    run = [b for b in sheet_widgets(QPushButton) if b.text() == "RUN"]
    click(run[0])
    j = w.jobs[-1]
    check(j.card is card and w.job is j and not w.sheet.isVisible(), f"[{card.key}] Run starts it and shows the console")
    check(j.cmds == card.commands(), f"[{card.key}] runs {[' '.join(a[2:]) for _, a in j.cmds]}")
    check(wait(lambda: j.status == "done"), f"[{card.key}] finishes")
    txt = console_text()
    check(j.rc == 0 and "usage:" in txt, f"[{card.key}] exit {j.rc}, usage shown in the console")

# ---- 2. tiles: Run, and clicking the tile opens the sheet
for key, tile in w.tiles.items():
    click(tile.btn)
    j = w.jobs[-1]
    check(j.card is tile.card, f"tile {key}: RUN starts it")
    check(wait(lambda: j.status == "done") and j.rc == 0, f"tile {key}: finishes")
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.rect().topLeft() + tile.rect().center() / 4)
    QApplication.processEvents()
    check(w.sheet.isVisible() and w.sheet_card is tile.card, f"tile {key}: click opens its sheet")
    QTest.keyClick(w, Qt.Key.Key_Escape)
    QApplication.processEvents()
    check(not w.sheet.isVisible(), f"tile {key}: Esc closes the sheet")

# ---- 3. search and filters
w.search.setFocus()
QTest.keyClicks(w.search, "calib")
vis = w.visible_cards()
check([c.key for c in vis][:1] == ["calib"] and set(c.key for c in vis) <= {"calib", "dot"},
      f"search 'calib' finds Vision calibration first, aim dot second ({[c.key for c in vis]})")
QTest.keyClick(w.search, Qt.Key.Key_Return)
check(w.sheet_card is not None and w.sheet_card.key == "calib", "Enter in search opens the first match")
QTest.keyClick(w, Qt.Key.Key_Escape)
QTest.keyClick(w, Qt.Key.Key_Escape)
check(w.search.text() == "" and not w.sheet.isVisible(), "Esc closes the sheet, then clears the search")
for b in w.filters.buttons():
    click(b)
    g = b.property("group")
    want = [c.key for c in base.ALL_CARDS if g == "all" or aq.GROUP_OF[c.key][0] == g]
    check([c.key for c in w.visible_cards()] == want, f"filter {b.text()}: {len(want)} tools")
QTest.keyClick(w, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
check(w.search.hasFocus() or QApplication.focusWidget() is w.search, "Ctrl+K focuses search")

# ---- 4. a missing file shows a note and opens the sheet
bench = next(c for c in base.ALL_CARDS if c.key == "bench")
next(o for o in bench.opts if isinstance(o, base.File)).var.set("")
w.close_sheet()
n = len(w.jobs)
w.run_card(bench)
check(len(w.jobs) == n and w.toast.isVisible() and "choose a file first" in w.toast.text()
      and w.sheet_card is bench, "Run without a video: note + sheet")

# ---- 5. Stop (Ctrl+C) and Force stop with stand-in tools
tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "graceful.py").write_text("import time,sys\nprint('started', flush=True)\ntry:\n    while True: time.sleep(0.1)\n"
                                 "except KeyboardInterrupt:\n    print('caught Ctrl+C: writing report', flush=True); sys.exit(3)\n")
(tmp / "stubborn.py").write_text("import time\nprint('started', flush=True)\nwhile True:\n    try:\n        time.sleep(0.1)\n"
                                 "    except KeyboardInterrupt:\n        print('ignoring Ctrl+C', flush=True)\n")
g = base.Card("t_graceful", "Graceful stand-in", "", str(tmp / "graceful.py"), env="live")
s = base.Card("t_stubborn", "Stubborn stand-in", "", str(tmp / "stubborn.py"), env="live")
w.run_card(g)
jg = w.jobs[-1]
check(wait(lambda: "started" in "".join(c for c, _ in jg.chunks), 30), "stand-in tool runs")
check(w.stop_b.isVisible() and "Stop" in w.stop_b.text(), "console shows Stop while it runs")
click(w.stop_b)
check(wait(lambda: jg.status == "done", 30), "Stop ends it")
check("caught Ctrl+C" in console_text() and w.status_text(jg) == "stopped", "Stop is Ctrl+C for the tool (it can save first)")
w.run_card(s)
js = w.jobs[-1]
wait(lambda: "started" in "".join(c for c, _ in js.chunks), 30)
click(w.stop_b)
check(wait(lambda: "ignoring Ctrl+C" in "".join(c for c, _ in js.chunks), 15) and w.stop_b.text() == "Force stop",
      "a tool that ignores Ctrl+C: button becomes Force stop")
click(w.stop_b)
check(wait(lambda: js.status == "done", 30), "Force stop kills it")

# ---- 6. tabs, tab close, clear finished
check(w.tabs.count() == len(w.jobs), f"one tab per run ({w.tabs.count()})")
w.tabs.setCurrentIndex(0)
QApplication.processEvents()
check(w.job is w.jobs[0], "clicking a tab shows that run")
n = len(w.jobs)
click(w.tabs.tabButton(0, QTabBar.ButtonPosition.RightSide))
check(len(w.jobs) == n - 1, "the tab's ✕ closes a finished run")
w.run_card(g)
jr = w.jobs[-1]
wait(lambda: "started" in "".join(c for c, _ in jr.chunks), 30)  # its Ctrl+C handler is in place
click(w.tabs.tabButton(len(w.jobs) - 1, QTabBar.ButtonPosition.RightSide))
check(jr in w.jobs, "a running tab can't be closed")
click(w.clear_b)
check(w.jobs == [jr], "Clear finished keeps only the running one")

# ---- 7. snow toggle, then closing with a tool running (answers Yes: stops it like Ctrl+C)
on = w.bg.snow
click(w.snow_b)
check(w.bg.snow is (not on) and ("off" in w.snow_b.text()) is on, "snow switch")
w.close()
check(jr.proc is not None and jr.proc.poll() is not None, "closing stops the running tool")
check(jr.proc.returncode == 3, f"closing used Ctrl+C first (the stand-in exits 3 on Ctrl+C; got {jr.proc.returncode})")

print(f"\n{'ALL OK' if not FAILS else str(len(FAILS)) + ' FAILED'}  (Python {sys.version.split()[0]})")
sys.exit(1 if FAILS else 0)
