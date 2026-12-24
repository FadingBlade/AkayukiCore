#!/usr/bin/env python3
"""
AKAYUKI launcher ("Sakura snow, quick start"): the main launcher. py akayuki.py opens it too;
the classic Tk launcher (py akayuki.py --classic) stays, and both run the same cards with the
same commands.

    py akayuki_qt.py                  the launcher (pyw akayuki_qt.py: no console window)
    py akayuki_qt.py --classic        the classic launcher (same as py akayuki.py --classic)
    py akayuki_qt.py --list           print every card and the command it runs
    py akayuki_qt.py --smoke          start every card's tool with --help (no game, no GPU work)
    py akayuki_qt.py --no-snow        no falling snow and petals
    py akayuki_qt.py --no-motion      no animations (sheet slides, hover fades, pulses: all instant)
    py akayuki_qt.py --offline        don't check GitHub for a newer AKAYUKI or new model packs
    py akayuki_qt.py --here           run this copy even from a git worktree (normally a worktree
                                      copy opens the main project folder's launcher: its models/data)
    py akayuki_qt.py --shot F.png     open the window, save a picture of it to F.png, close
    py akayuki_qt.py --shot [group[/card[/seconds|sheet]]:]F.png
                                      pick a group, then Run a card (or open its options sheet)

The cards, their options, the Python each one runs in, Stop (= Ctrl+C for the tool) and
Force stop all come from akayuki.py, so the two launchers can't drift apart. The launcher
sends no input to the game; it only starts the tools. It binds no F-keys: F7-F10 stay the
coach's and the bot's own hotkeys. The model picker (top right, Ctrl+M) chooses the model pack
every tool started from here uses (tools/akayuki_models.py). If PySide6 isn't in the Python that started this file, it
restarts itself in .venv-live, and opens the classic launcher if that isn't possible either.
"""
import html
import math
import os
import pathlib
import queue
import re
import subprocess
import sys
import time

import akayuki as base
sys.path.insert(0, str(base.TOOLS))
import akayuki_models as M  # noqa: E402  (model packs: the model picker)
from akayuki import (ALL_CARDS, ANSI, ANSI_RE, ENVS, GROUPS, ROOT, WORD_RE, WORDS, Choice,
                     File, Flag, Job, Number, Runner, finish_jobs, open_path)


def main_checkout():
    """the main project folder when this file runs from a git worktree (.git is then a file
    'gitdir: <main>/.git/worktrees/<name>'), else None"""
    try:
        line = (ROOT / ".git").read_text(encoding="utf-8").strip()
    except OSError:                       # no .git file: a normal checkout (.git is a folder) or a copy
        return None
    if not line.startswith("gitdir:"):
        return None
    gd = pathlib.Path(line[len("gitdir:"):].strip())
    if not gd.is_absolute():
        gd = (ROOT / gd).resolve()
    if gd.parent.name != "worktrees" or gd.parent.parent.name != ".git":
        return None
    main = gd.parent.parent.parent
    return main if main.is_dir() else None


def venv_dir(env):
    """(folder holding the venv, or None): next to this launcher first, else the main checkout's"""
    sub = pathlib.Path(ENVS[env][0]) / ("Scripts/python.exe" if base.WIN else "bin/python")
    for root in (ROOT, main_checkout()):
        if root is not None and (root / sub).exists():
            return root
    return None


def env_python(env):
    """akayuki.py's env_python (no .venv-lab: .venv-live), but a worktree also finds the main project
    folder's venvs"""
    for e in (env, "live"):
        root = venv_dir(e)
        if root is not None:
            return str(root / ENVS[e][0] / ("Scripts/python.exe" if base.WIN else "bin/python")), e == env
    return sys.executable, False


base.env_python = env_python             # Card.commands and Runner look it up in akayuki's namespace

HERO = ("coach", "label", "health")      # the three big quick-start tiles
SETTINGS_FILE = pathlib.Path(os.environ.get("AKAYUKI_SETTINGS") or ROOT / "launcher_settings.json")  # not in git
SETTINGS_DEFAULT = {"snow": True, "glass": False, "titlebar": False, "check_updates": False, "setup_seen": False,
                    "game_settings_ok": False, "pinned": [], "recent": [], "update_checked": 0, "update": None}
SETTINGS_ERROR = None


def load_settings():
    global SETTINGS_ERROR
    import json
    SETTINGS_ERROR = None
    try:
        got = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        got = {}
    except (OSError, ValueError) as e:
        SETTINGS_ERROR = f"Couldn't read launcher settings; defaults are in use ({type(e).__name__})."
        got = {}
    if not isinstance(got, dict):
        SETTINGS_ERROR = "Launcher settings aren't a JSON object; defaults are in use."
        got = {}

    def invalid(default):
        global SETTINGS_ERROR
        SETTINGS_ERROR = SETTINGS_ERROR or "Some launcher settings were invalid; defaults were used."
        return default

    clean = {}
    for key, default in SETTINGS_DEFAULT.items():
        value = got.get(key, default)
        if key in ("pinned", "recent"):
            clean[key] = list(value) if isinstance(value, list) and all(isinstance(x, str) for x in value) \
                else invalid(list(default))
        elif key == "update":
            clean[key] = value if value is None or isinstance(value, dict) else invalid(None)
        elif key == "update_checked":
            valid_time = (type(value) is int and 0 <= value <= 10**12) or \
                (type(value) is float and math.isfinite(value) and 0 <= value <= 10**12)
            clean[key] = value if valid_time else invalid(0)
        else:
            clean[key] = value if type(value) is type(default) else invalid(default)
    return clean


def save_settings(st):
    import json
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    tmp.replace(SETTINGS_FILE)
FLOAT_FLAGS = {"--minutes", "--seconds"}  # the other Number options are whole numbers
GROUP_OF = {c.key: g for g in GROUPS for c in g[4]}
SHORT = {"play": "Play", "train": "Train", "check": "Check", "laptop": "Laptop", "reports": "Reports"}

# palette: cold snow dusk, sakura pink, blood red (design C); status colours as in akayuki.py
DUSK_TOP, DUSK_MID, DUSK_BOT = "#1b2230", "#121620", "#0b0d12"
SNOW, DIM, FAINT = "#eef0f4", "#9aa1ad", "#5d6676"
BLOOD, BLOOD_HI, BLOOD_D = "#c3202e", "#e03443", "#3a1418"
SAKURA, SAKURA_PALE = "#e7859f", "#f5c6d3"
GOLD = "#d8b66a"
GOOD, BAD, WARN, INFO = base.GOOD, base.BAD, base.WARN, base.INFO
TAGS = {"good": GOOD, "bad": BAD, "warn": WARN, "info": INFO, "cmd": GOLD, "dim": DIM}


class Var:
    """what akayuki.py's options read (.get()), without Tk"""

    def __init__(self, value):
        self._v = value
        self.listeners = []

    def get(self):
        return self._v

    def set(self, v):
        if v != self._v:
            self._v = v
            for f in list(self.listeners):
                f()


def attach_vars():
    """one Var per option, kept for the whole run (the sheet is rebuilt, the values stay)"""
    for c in ALL_CARDS:
        if c.envs and c.env_var is None:
            c.env_var = Var(c.env)
        for o in c.opts:
            if o.var is not None:
                continue
            if isinstance(o, Flag):
                o.var = Var(bool(o.default))
            elif isinstance(o, Choice):
                o.var = Var(int(o.default))
            elif isinstance(o, Number):
                o.var = Var(str(o.default))
            elif isinstance(o, File):
                o.var = Var("")


def card_meta(card):
    """short right-hand text for a card: its Python and what it needs"""
    if card.action:
        p = card.action()
        return "opens " + (p.suffix.lstrip(".") or "folder") if p else "nothing yet"
    env = " / ".join(f"{e} {ENVS[e][1]}" if e in ENVS else e for e in card.envs) if card.envs \
        else f"{card.env} {ENVS[card.env][1]}"
    needs = [base.NEEDS_TEXT[n].replace("NEEDS ", "").lower() for n in ("game", "gpu", "laptop") if n in card.needs]
    return " · ".join([env] + needs)


def search_text(card):
    return " ".join([card.title, card.desc, card.key, card.script or "", GROUP_OF[card.key][1]]).lower()


# ------------------------------------------------------------------ UI
def run_ui(shot=None, snow=True, motion=True, online=True):
    import threading
    from PySide6.QtCore import (QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRect, QRectF,
                                QRegularExpression, QSize, Qt, QTimer, QUrl, QVariantAnimation)
    from PySide6.QtGui import (QBrush, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QLinearGradient,
                               QPainter, QPen,
                               QPixmap, QRegion, QRegularExpressionValidator, QShortcut, QTextCharFormat, QTextCursor)
    from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QFileDialog, QFrame,
                                   QGraphicsDropShadowEffect, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                                   QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                                   QScrollArea, QSizePolicy, QSplitter, QTabBar, QVBoxLayout, QWidget)
    import random

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("AKAYUKI")
    settings = load_settings()
    test_mode = os.environ.get("AKAYUKI_QT_NOEXEC") == "1"
    snow = snow and settings["snow"]
    glass = bool(settings["glass"] and base.WIN)             # blur behind the window (Windows 10/11)
    framed = not (settings["titlebar"] or glass)            # glass needs the launcher's own title bar

    def font(kind="ui", size=10, weight=None, spacing=None):
        f = QFont()
        f.setFamilies({"ui": ["Segoe UI", "Inter", "Helvetica", "Arial"],
                       "thin": ["Segoe UI Light", "Segoe UI", "Inter", "Helvetica"],
                       "semi": ["Segoe UI Semibold", "Segoe UI", "Inter", "Helvetica"],
                       "kanji": ["Yu Mincho", "MS Mincho", "Yu Gothic UI", "Meiryo", "Segoe UI"],
                       "mono": ["Consolas", "Cascadia Mono", "Courier New"]}[kind])
        f.setPointSizeF(size)
        if weight is not None:
            f.setWeight(weight)
        elif kind == "thin":
            f.setWeight(QFont.Weight.Light)
        if spacing is not None:
            f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, spacing)
        return f

    app.setFont(font("ui", 10))

    def app_icon():
        """赤 on a blood-red rounded square, painted at start (no image file to ship)"""
        icon = QIcon()
        for n in (16, 32, 64, 256):
            pm = QPixmap(n, n)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            g = QLinearGradient(0, 0, n, n)
            g.setColorAt(0, QColor(BLOOD_HI))
            g.setColorAt(1, QColor("#7a0f1a"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawRoundedRect(QRectF(0, 0, n, n), n * 0.22, n * 0.22)
            p.setPen(QColor(SNOW))
            p.setFont(font("kanji", max(6.0, n * 0.42), QFont.Weight.Bold))
            p.drawText(QRectF(0, 0, n, n * 0.98), Qt.AlignmentFlag.AlignCenter, "赤")
            p.end()
            icon.addPixmap(pm)
        return icon

    app.setWindowIcon(app_icon())
    app.setStyleSheet(f"""
        QWidget {{ color: {SNOW}; }}
        QToolTip {{ background: #11141b; color: {SNOW}; border: 1px solid #ffffff30; padding: 4px; border-radius: 6px; }}
        QLabel#dim {{ color: {DIM}; }}
        QLabel#faint {{ color: {FAINT}; }}
        QLabel#warnlabel {{ color: {WARN}; }}
        QLabel#path {{ color: {GOLD}; }}
        QLabel#preview {{ color: #b98d99; }}
        QFrame#panel {{ background: rgba(0,0,0,70); border: 1px solid rgba(255,255,255,26); border-radius: 10px; }}
        QFrame#console {{ background: rgba(5,6,10,235); border: 1px solid rgba(255,255,255,26); border-radius: 10px; }}
        QFrame#sheet {{ background: #0e1118; border-left: 1px solid rgba(231,133,159,110);
                        border-bottom: 1px solid rgba(231,133,159,50);
                        border-top-left-radius: 14px; border-bottom-left-radius: 14px; }}
        QFrame#tile {{ border: 1px solid rgba(255,255,255,34); border-radius: 12px;
                       background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 rgba(255,255,255,14), stop:1 rgba(255,255,255,4)); }}
        QFrame#tile[main="true"] {{ border: 1px solid rgba(231,133,159,110);
                       background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 rgba(231,133,159,40), stop:0.6 rgba(195,32,46,20), stop:1 rgba(0,0,0,0)); }}
        QFrame#menu {{ background: #10131a; border: 1px solid rgba(255,255,255,38); border-radius: 12px; }}
        QLabel#toast {{ background: rgba(16,19,26,245); border: 1px solid rgba(255,255,255,34); border-radius: 10px;
                        padding: 9px 16px; }}
        QPushButton {{ border: 1px solid rgba(255,255,255,85); background: rgba(0,0,0,40); padding: 5px 16px;
                       border-radius: 6px; }}
        QPushButton:focus {{ outline: none; border-color: {SAKURA}; }}
        QPushButton:disabled {{ color: {FAINT}; border-color: rgba(255,255,255,22);
                                background: rgba(0,0,0,20); }}
        QPushButton[kind="run"] {{ background: {BLOOD}; border-color: {BLOOD}; color: white; }}
        QPushButton[kind="stop"] {{ background: {BLOOD_D}; border-color: {BLOOD}; color: white; }}
        QPushButton[kind="open"] {{ background: rgba(216,182,106,40); border-color: {GOLD}; }}
        QPushButton[kind="small"] {{ padding: 2px 9px; }}
        QPushButton[kind="winbtn"] {{ border: none; background: transparent; color: {DIM}; padding: 0; border-radius: 0; }}
        QPushButton[kind="winbtn"]:hover {{ background: rgba(255,255,255,22); color: {SNOW}; }}
        QPushButton#winclose:hover {{ background: {BLOOD}; color: white; }}
        QPushButton[kind="chip"] {{ border: 1px solid rgba(255,255,255,46); background: rgba(255,255,255,10);
                                     border-radius: 15px; padding: 0px 16px; min-height: 30px; max-height: 30px; }}
        QPushButton[kind="tabx"] {{ border: none; background: transparent; color: {FAINT}; padding: 0px 2px; }}
        QPushButton[kind="tabx"]:hover {{ color: {BLOOD_HI}; }}
        QPushButton[kind="flat"] {{ border: none; background: transparent; color: {DIM}; padding: 3px 6px; }}
        QPushButton[kind="flat"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="filter"] {{ border: none; background: transparent; color: {DIM}; padding: 7px 9px 6px 9px;
                                       border-bottom: 1px solid transparent; }}
        QPushButton[kind="filter"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="filter"]:checked {{ color: {SNOW}; }}
        QPushButton[kind="seg"] {{ border: none; background: rgba(255,255,255,10); color: {DIM}; padding: 2px 10px;
                                    border-radius: 5px; }}
        QPushButton[kind="seg"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="seg"]:checked {{ background: {BLOOD}; color: white; }}
        QFrame#seg {{ border: 1px solid rgba(255,255,255,40); border-radius: 6px; padding: 1px; }}
        QLineEdit {{ background: rgba(0,0,0,70); border: 1px solid rgba(255,255,255,42); padding: 5px 10px;
                     selection-background-color: {BLOOD}; border-radius: 8px; }}
        QLineEdit:focus {{ border-color: {SAKURA}; }}
        QLineEdit:disabled {{ color: {FAINT}; }}
        QListWidget {{ background: transparent; border: none; outline: none; }}
        QListWidget::item {{ border: none; padding: 0; }}
        QListWidget::item:hover {{ background: rgba(231,133,159,18); }}
        QListWidget::item:selected {{ background: rgba(231,133,159,40); }}
        QPlainTextEdit {{ background: transparent; border: none; selection-background-color: {BLOOD}; }}
        QTabBar::tab {{ background: rgba(255,255,255,8); color: {DIM}; padding: 5px 10px; margin-right: 2px; border: none;
                        border-top-left-radius: 6px; border-top-right-radius: 6px; }}
        QTabBar::tab:selected {{ background: rgba(255,255,255,22); color: {SNOW}; border-top: 2px solid {BLOOD}; }}
        QTabBar::tab:hover {{ color: {SNOW}; }}
        QScrollArea {{ background: transparent; border: none; }}
        QWidget#sheetbody {{ background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 0; }}
        QScrollBar::handle {{ background: rgba(255,255,255,40); min-height: 24px; min-width: 24px; border-radius: 4px; }}
        QScrollBar::handle:hover {{ background: rgba(231,133,159,120); }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
        QSplitter::handle {{ background: transparent; }}
        QMessageBox {{ background: {DUSK_MID}; }}
    """)

    # ---------------------------------------------------------------- motion
    # Every animation is short (120-260 ms), eased, and runs only while something changes: nothing
    # ticks while the launcher sits idle. --no-motion makes them all instant.
    OUT, IN = QEasingCurve.Type.OutCubic, QEasingCurve.Type.InCubic

    def animate(obj, prop, start, end, ms, curve=OUT, done=None):
        """a property animation kept alive on obj (one per property); instant with --no-motion"""
        anims = obj.__dict__.setdefault("_anims", {})
        old = anims.pop(prop, None)
        if old is not None:
            old.stop()
        if not motion or ms <= 0:
            obj.setProperty(prop, end)
            if done:
                done()
            return None
        a = QPropertyAnimation(obj, prop.encode())
        a.setDuration(ms)
        a.setStartValue(start)
        a.setEndValue(end)
        a.setEasingCurve(curve)
        if done:
            a.finished.connect(done)
        anims[prop] = a
        a.start()
        return a

    def fade(widget, start, end, ms, curve=OUT, done=None, keep=False):
        """fade a widget through an opacity effect, removed afterwards (an effect costs a redraw per frame)"""
        eff = QGraphicsOpacityEffect(widget)
        eff.setOpacity(start)
        widget.setGraphicsEffect(eff)

        def fin():
            if not keep:
                try:
                    widget.setGraphicsEffect(None)
                except RuntimeError:          # widget already gone
                    pass
            if done:
                done()
        return animate(eff, "opacity", float(start), float(end), ms, curve, fin)

    class HoverAnim:
        """mixin: self._h eases 0 -> 1 while the mouse is over the widget (paintEvent reads it)"""
        _h = 0.0

        def _hover_to(self, target, ms=150):
            if not motion:
                self._h = float(target)
                self.update()
                return
            a = self.__dict__.get("_ha")
            if a is None:
                a = self._ha = QVariantAnimation(self)
                a.setEasingCurve(OUT)
                a.valueChanged.connect(self._hover_tick)
            a.stop()
            a.setDuration(ms)
            a.setStartValue(float(self._h))
            a.setEndValue(float(target))
            a.start()

        def _hover_tick(self, v):
            self._h = float(v)
            self.update()

        def enterEvent(self, e):
            self._hover_to(1.0)
            super().enterEvent(e)

        def leaveEvent(self, e):
            self._hover_to(0.0, 220)
            super().leaveEvent(e)

    class AnimButton(HoverAnim, QPushButton):
        """QPushButton whose hover light fades in and out, and that darkens while pressed"""
        TEXT_ONLY = ("flat", "filter", "tabx", "seg", "winbtn")

        def paintEvent(self, e):
            super().paintEvent(e)
            kind = self.property("kind") or ""
            if kind in self.TEXT_ONLY or not self.isEnabled():
                return
            down = self.isDown()
            if self._h < 0.01 and not down:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            rad = 15 if kind == "chip" else 6
            p.setPen(QPen(QColor(255, 255, 255, int((70 if kind in ("", "small", "chip") else 40) * self._h)), 1))
            p.setBrush(QColor(255, 255, 255, int(26 * self._h)))
            p.drawRoundedRect(r, rad, rad)
            if down:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 60))
                p.drawRoundedRect(r, rad, rad)

    def set_kind(btn, kind):
        btn.setProperty("kind", kind)
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def label(text="", kind="ui", size=10, name=None, weight=None, spacing=None, wrap=False):
        lab = QLabel(text)
        lab.setFont(font(kind, size, weight, spacing))
        if name:
            lab.setObjectName(name)
        lab.setWordWrap(wrap)
        return lab

    def button(text, kind=None, slot=None, size=None):
        b = AnimButton(text)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        if kind:
            b.setProperty("kind", kind)
        if size:
            b.setFont(font("semi" if kind in ("run", "stop", "open") else "ui", size))
        if slot:
            b.clicked.connect(lambda *_: slot())
        return b

    # ---------------------------------------------------------------- small widgets
    class Toggle(QAbstractButton):
        def __init__(self, var, parent=None):
            super().__init__(parent)
            self.var = var
            self.setCheckable(True)
            self.setChecked(bool(var.get()))
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.toggled.connect(lambda on: var.set(bool(on)))
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def sizeHint(self):
            return QSize(38, 20)

        def paintEvent(self, _e):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(1, 1, self.width() - 2, self.height() - 2)
            on = self.isChecked()
            p.setPen(QPen(QColor(SAKURA) if self.hasFocus() else QColor(255, 255, 255, 0 if on else 64), 1))
            p.setBrush(QColor(BLOOD) if on else QColor(255, 255, 255, 28))
            p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
            d = r.height() - 6
            x = r.right() - 3 - d if on else r.left() + 3
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("white" if on else DIM))
            p.drawEllipse(QRectF(x, r.top() + 3, d, d))

    def segmented(labels, var):
        f = QFrame()
        f.setObjectName("seg")
        lay = QHBoxLayout(f)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        grp = QButtonGroup(f)
        grp.setExclusive(True)
        for i, t in enumerate(labels):
            b = button(t, "seg")
            b.setFont(font("ui", 9))
            b.setCheckable(True)
            b.setChecked(i == var.get())
            grp.addButton(b, i)
            lay.addWidget(b)
        grp.idClicked.connect(var.set)
        f.group = grp
        return f

    def badge(text, color):
        lab = label(text, "semi", 7.5)
        lab.setStyleSheet(f"color: {color}; border: 1px solid {color}; padding: 0px 5px; border-radius: 4px;")
        return lab

    # ---------------------------------------------------------------- backdrop: dusk + snow + petals
    class Backdrop(QWidget):
        def __init__(self):
            super().__init__()
            self.flakes = []
            self.region_h = 300           # flakes fall only behind the header and the tiles
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.step)
            self.snow = snow
            if snow:
                self.timer.start(40)

        EDGE = 6

        def edges_at(self, pos):
            if framed or self.window().isMaximized():
                return Qt.Edge(0)
            e, w, h, m = Qt.Edge(0), self.width(), self.height(), self.EDGE
            if pos.x() < m:
                e |= Qt.Edge.LeftEdge
            if pos.x() > w - m:
                e |= Qt.Edge.RightEdge
            if pos.y() < m:
                e |= Qt.Edge.TopEdge
            if pos.y() > h - m:
                e |= Qt.Edge.BottomEdge
            return e

        def mouseMoveEvent(self, e):
            ed = self.edges_at(e.position().toPoint())
            L, R, T, B = Qt.Edge.LeftEdge, Qt.Edge.RightEdge, Qt.Edge.TopEdge, Qt.Edge.BottomEdge
            if ed in (L | T, R | B):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif ed in (R | T, L | B):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            elif ed in (L, R):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif ed in (T, B):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            else:
                self.unsetCursor()
            super().mouseMoveEvent(e)

        def mousePressEvent(self, e):
            ed = self.edges_at(e.position().toPoint())
            if ed and e.button() == Qt.MouseButton.LeftButton and self.window().windowHandle():
                self.window().windowHandle().startSystemResize(ed)
                return
            super().mousePressEvent(e)

        def set_snow(self, on):
            self.snow = on
            if on:
                self.timer.start(40)
            else:
                self.timer.stop()
                self.flakes = []
            self.update()

        def seed(self):
            w = max(self.width(), 200)
            self.flakes = [[random.uniform(0, w), random.uniform(0, self.region_h), random.uniform(1.2, 3.4),
                            random.uniform(0.25, 0.8), random.random() < 0.32, random.uniform(0, 6.3)]
                           for _ in range(64)]

        def step(self):
            win = self.window()
            if not (self.isVisible() and win.isActiveWindow() and not win.isMinimized()):
                return                    # the game has focus: don't spend a frame on snow
            if not self.flakes:
                self.seed()
            w = self.width()
            dirty = QRegion()                 # repaint only around each flake, not the whole band
            for f in self.flakes:
                dirty += QRect(int(f[0]) - 6, int(f[1]) - 6, 13, 13)
                f[1] += f[3]
                f[0] += 0.3 * math.sin(f[1] / 50 + f[5])
                if f[1] > self.region_h:
                    f[1], f[0] = -4, random.uniform(0, w)
                dirty += QRect(int(f[0]) - 6, int(f[1]) - 6, 13, 13)
            self.update(dirty)

        def paintEvent(self, e):
            p = QPainter(self)
            if self.__dict__.get("_sky") is None or self._sky.size() != self.size():
                self._sky = QPixmap(self.size())   # the dusk gradient, drawn once per window size
                self._sky.fill(Qt.GlobalColor.transparent)
                sp = QPainter(self._sky)
                g = QLinearGradient(0, 0, 0, self.height())
                for at, col in ((0, DUSK_TOP), (0.45, DUSK_MID), (1, DUSK_BOT)):
                    c = QColor(col)
                    c.setAlpha(205 if glass else 255)   # glass: the blurred desktop shows through
                    g.setColorAt(at, c)
                sp.fillRect(self._sky.rect(), QBrush(g))
                sp.end()
            if glass:
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            p.drawPixmap(e.rect(), self._sky, e.rect())
            if glass:
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            if not self.snow:
                return
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            for x, y, s, _v, pink, ph in self.flakes:
                fade = max(0.0, min(1.0, (self.region_h - y) / 60))
                if pink:
                    c = QColor(SAKURA)
                    c.setAlphaF(0.55 * fade)
                    p.setBrush(c)
                    p.save()
                    p.translate(x, y)
                    p.rotate((y / 40 + ph) * 57.3)
                    p.drawEllipse(QPointF(0, 0), s * 1.4, s * 0.8)
                    p.restore()
                else:
                    c = QColor(SNOW)
                    c.setAlphaF(0.35 * fade)
                    p.setBrush(c)
                    p.drawRect(QRectF(x, y, s, s))

    # ---------------------------------------------------------------- own title bar (Settings: custom title bar / glass)
    class TitleBar(QWidget):
        """drag to move (Windows snap still works), double-click to maximise, — ▢ ✕ on the right"""

        def __init__(self, win):
            super().__init__()
            self.win = win
            self.setFixedHeight(30)
            lay = QHBoxLayout(self)
            lay.setContentsMargins(4, 0, 0, 0)
            lay.setSpacing(0)
            ic = QLabel()
            ic.setPixmap(app.windowIcon().pixmap(16, 16))
            lay.addWidget(ic)
            lay.addSpacing(6)
            lay.addWidget(label("AKAYUKI", "semi", 8, "faint", spacing=130))
            lay.addStretch(1)
            from PySide6.QtGui import QFontDatabase
            mdl = "Segoe MDL2 Assets" in QFontDatabase.families()     # Windows 10/11 caption glyphs
            self.glyphs = ({"min": "\ue921", "max": "\ue922", "restore": "\ue923", "close": "\ue8bb"} if mdl else
                           {"min": "—", "max": "□", "restore": "❐", "close": "✕"})
            self.btns = {}
            for key, slot, tip in (("min", win.showMinimized, "Minimise"), ("max", self.toggle_max, "Maximise"),
                                   ("close", win.close, "Close")):
                b = button(self.glyphs[key], "winbtn", slot)
                if mdl:
                    f = QFont("Segoe MDL2 Assets")
                    f.setPointSizeF(7.5)
                    b.setFont(f)
                else:
                    b.setFont(font("ui", 9.5))
                b.setToolTip(tip)
                b.setFixedSize(46, 30)
                if key == "close":
                    b.setObjectName("winclose")
                lay.addWidget(b)
                self.btns[key] = b

        def toggle_max(self):
            self.win.showNormal() if self.win.isMaximized() else self.win.showMaximized()

        def paint_max(self):
            m = self.win.isMaximized()
            self.btns["max"].setText(self.glyphs["restore" if m else "max"])
            self.btns["max"].setToolTip("Restore" if m else "Maximise")

        def mousePressEvent(self, e):
            if e.button() == Qt.MouseButton.LeftButton and self.win.windowHandle():
                self.win.windowHandle().startSystemMove()

        def mouseDoubleClickEvent(self, e):
            if e.button() == Qt.MouseButton.LeftButton:
                self.toggle_max()

    # ---------------------------------------------------------------- a quick-start tile
    class Tile(HoverAnim, QFrame):
        def __init__(self, card, main, on_open, on_run):
            super().__init__()
            self.card, self.on_open = card, on_open
            g = GROUP_OF[card.key]
            self.kanji = g[2]
            self.setObjectName("tile")
            self.setProperty("main", "true" if main else "false")
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.setAccessibleName(f"{card.title}. Open options")
            self.setMinimumHeight(158)
            self.setToolTip("Click for the options. Run uses the options as they are set.")
            lay = QVBoxLayout(self)
            lay.setContentsMargins(18, 14, 18, 14)
            lay.setSpacing(3)
            sub = g[1] + (" · needs game" if "game" in card.needs else "")
            s = label(sub.upper(), "semi", 8, spacing=118)
            s.setStyleSheet(f"color: {SAKURA};")
            lay.addWidget(s)
            self.title_label = label(card.title, "thin", 15.5, wrap=True)
            lay.addWidget(self.title_label)
            lay.addWidget(label(card.desc, "ui", 9, "dim", wrap=True))
            lay.addStretch(1)
            row = QHBoxLayout()
            self.btn = button("RUN", "run" if main else None, lambda: on_run(card), 9.5)
            self.btn.setMinimumWidth(96)
            row.addWidget(self.btn)
            row.addStretch(1)
            self.opts = label("", "ui", 8.5, "faint")
            row.addWidget(self.opts)
            lay.addLayout(row)
            self.main = main

        def mousePressEvent(self, e):
            if e.button() == Qt.MouseButton.LeftButton:
                self.on_open(self.card)

        def keyPressEvent(self, e):
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                self.on_open(self.card)
                e.accept()
                return
            super().keyPressEvent(e)

        def paintEvent(self, e):
            super().paintEvent(e)
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            h = self._h
            if h > 0.01 or self.hasFocus():   # hover/focus: the edge lights up and a soft sheen fades in
                r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
                g = QLinearGradient(0, 0, 0, self.height())
                focus = self.hasFocus()
                g.setColorAt(0, QColor(255, 255, 255, int(16 * max(h, 0.6 if focus else 0))))
                g.setColorAt(0.5, QColor(255, 255, 255, 0))
                edge = QColor(SAKURA if self.main else SNOW)
                edge.setAlpha(int((150 if self.main else 70) * max(h, 0.8 if focus else 0)))
                p.setPen(QPen(edge, 1))
                p.setBrush(QBrush(g))
                p.drawRoundedRect(r, 12, 12)
            c = QColor(SAKURA if self.main else SNOW)
            c.setAlpha(int((36 if self.main else 16) + (30 if self.main else 18) * h))
            p.setPen(c)
            p.setFont(font("kanji", 66))
            p.drawText(QRectF(0, 0, self.width() - 14, self.height() + 18),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, self.kanji)

    class PulseDot(QWidget):
        """status dot: off, steady, or breathing while its tool runs (the launcher's motion clock)"""
        phase = 0.0                           # shared: set by Launcher.tick

        def __init__(self):
            super().__init__()
            self.setFixedSize(10, 10)
            self.color, self.pulse = None, False

        def set(self, color, pulse):
            if (color, pulse) != (self.color, self.pulse):
                self.color, self.pulse = color, pulse
                self.update()

        def paintEvent(self, _e):
            if not self.color:
                return
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(self.color)
            if self.pulse:
                k = 0.5 + 0.5 * math.sin(PulseDot.phase * 4.2)
                halo = QColor(c)
                halo.setAlphaF(0.28 * k)
                p.setBrush(halo)
                p.drawEllipse(QRectF(0, 0, 10, 10))
                c.setAlphaF(0.65 + 0.35 * k)
            p.setBrush(c)
            p.drawEllipse(QRectF(2, 2, 6, 6))

    class ActivityBar(QWidget):
        """2 px bar under the console title: a light sweeps along it while the shown tool runs"""

        def __init__(self):
            super().__init__()
            self.setFixedHeight(2)
            self.on = False

        def set_on(self, on):
            if on != self.on:
                self.on = on
                self.update()

        def paintEvent(self, _e):
            p = QPainter(self)
            w = self.width()
            if not self.on:
                p.fillRect(0, 0, w, 2, QColor(255, 255, 255, 14))
                return
            p.fillRect(0, 0, w, 2, QColor(195, 32, 46, 60))
            seg = w * 0.32
            x = ((PulseDot.phase * 0.55) % 1.0) * (w + seg) - seg
            g = QLinearGradient(x, 0, x + seg, 0)
            g.setColorAt(0, QColor(231, 133, 159, 0))
            g.setColorAt(0.5, QColor(SAKURA))
            g.setColorAt(1, QColor(231, 133, 159, 0))
            p.fillRect(QRectF(x, 0, seg, 2), QBrush(g))

    class Toast(QLabel):
        """a short note that fades in at the bottom right and fades out by itself"""

        def __init__(self, parent):
            super().__init__(parent)
            self.setObjectName("toast")
            self.setFont(font("ui", 9.5))
            self.setTextFormat(Qt.TextFormat.RichText)
            self.setWordWrap(True)
            self.setAccessibleName("AKAYUKI notification")
            self.hide()
            self.timer = QTimer(self)
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(lambda: fade(self, 1, 0, 320, IN, self.hide))

        def pop(self, text, color=SAKURA, secs=3.2):
            text = str(text)
            if len(text) > 300:
                text = text[:297] + "…"
            self.setText(f"<span style='color:{color}'>●</span>&nbsp;&nbsp;{html.escape(text)}")
            par = self.parentWidget()
            self.setMaximumWidth(max(180, par.width() - 16))
            self.adjustSize()
            x = max(8, min(par.width() - self.width() - 8, par.width() - self.width() - 30))
            y = max(8, par.height() - self.height() - 46)
            self.move(x, y)
            self.show()
            self.raise_()
            fade(self, 0, 1, 180)
            self.timer.start(int(secs * 1000))

    # ---------------------------------------------------------------- the model picker
    class PackRow(HoverAnim, QAbstractButton):
        """one model pack in the picker: name, version, badge, tagline; a check on the one in use"""

        def __init__(self, pack, active):
            super().__init__()
            self.pack, self.active = pack, active
            self.setCursor(Qt.CursorShape.PointingHandCursor if pack.usable else Qt.CursorShape.ArrowCursor)
            self.setEnabled(pack.usable)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            note = "; ".join(pack.problems) or pack.warning
            tip = [pack.description, f"Uses: {pack.roles_text()}"]
            if pack.folder is not None:
                tip.append(f"Folder: models/{pack.folder.name}" + ("  (your training: mine/)" if pack.tuned else ""))
            if pack.released:
                tip.append(f"Released {pack.released}")
            self.setToolTip("\n".join(t for t in tip + [note] if t))
            self.note = note
            self.setFixedHeight(64 if note or pack.tuned else 50)
            self.reset_b = None
            if pack.tuned:
                self.reset_b = button("Reset", "small", None, 8)
                self.reset_b.setParent(self)
                self.reset_b.setToolTip("Back to the shipped networks. Your trained copy moves to "
                                        "backups/model_packs/ (kept, not deleted).")

        def resizeEvent(self, e):
            super().resizeEvent(e)
            if self.reset_b is not None:
                self.reset_b.adjustSize()
                self.reset_b.move(self.width() - self.reset_b.width() - (50 if self.active else 16),
                                  (self.height() - self.reset_b.height()) // 2)

        def sizeHint(self):
            return QSize(380, self.height())

        def keyPressEvent(self, e):
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.click()
            else:
                super().keyPressEvent(e)

        def paintEvent(self, _e):
            pk = self.pack
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(self.rect()).adjusted(6, 1, -6, -1)
            lit = max(self._h, 0.55 if self.hasFocus() else 0.0)
            if lit > 0.01 or self.active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(231, 133, 159, int(14 * self.active + 22 * lit)))
                p.drawRoundedRect(r, 8, 8)
            on = pk.usable
            x = r.left() + 14
            p.setFont(font("semi", 10.5))
            p.setPen(QColor(SNOW if on else FAINT))
            p.drawText(QPointF(x, r.top() + 21), pk.name)
            x += p.fontMetrics().horizontalAdvance(pk.name) + 8
            if pk.version:
                p.setFont(font("ui", 8.5))
                p.setPen(QColor(FAINT))
                v = pk.version if pk.local else "v" + pk.version.lstrip("v")
                p.drawText(QPointF(x, r.top() + 20), v)
                x += p.fontMetrics().horizontalAdvance(v) + 8
            if pk.badge:
                p.setFont(font("semi", 7))
                bw = p.fontMetrics().horizontalAdvance(pk.badge.upper()) + 12
                br = QRectF(x, r.top() + 9, bw, 15)
                p.setPen(QPen(QColor(SAKURA), 1))
                p.setBrush(QColor(231, 133, 159, 30))
                p.drawRoundedRect(br, 7.5, 7.5)
                p.drawText(br, Qt.AlignmentFlag.AlignCenter, pk.badge.upper())
            p.setFont(font("ui", 9))
            p.setPen(QColor(DIM if on else FAINT))
            p.drawText(QRectF(r.left() + 14, r.top() + 27, r.width() - 50, 18),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(pk.tagline or pk.roles_text(), Qt.TextElideMode.ElideRight,
                                                  int(r.width() - 50)))
            extra = self.note or ("Trained further on your sessions (mine/)" if pk.tuned else "")
            if extra:
                p.setFont(font("ui", 8))
                p.setPen(QColor(WARN if self.note else GOLD))
                p.drawText(QRectF(r.left() + 14, r.top() + 44, r.width() - 50, 16),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           p.fontMetrics().elidedText(extra, Qt.TextElideMode.ElideRight, int(r.width() - 50)))
            if self.active:                   # a check mark in a sakura circle
                cx, cy = r.right() - 22, r.top() + 22
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(SAKURA))
                p.drawEllipse(QPointF(cx, cy), 9, 9)
                pen = QPen(QColor("#10131a"), 2)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen)
                p.drawPolyline([QPointF(cx - 4, cy), QPointF(cx - 1, cy + 3), QPointF(cx + 4.5, cy - 3)])

    class ModelMenu(QFrame):
        """the drop-down under the model chip; a see-through scrim behind it closes it on a click outside"""

        def __init__(self, parent, on_pick, host):
            super().__init__(parent)
            self.setObjectName("menu")
            self.on_pick = on_pick
            self.host = host                      # the Launcher: install / reset / downloads
            self.scrim = QWidget(parent)
            self.scrim.hide()
            self.scrim.mousePressEvent = lambda _e: self.close_menu()
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            self.scroll = QScrollArea(self)
            self.scroll.setWidgetResizable(True)
            self.scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QWidget()
            self.lay = QVBoxLayout(content)
            self.lay.setContentsMargins(0, 12, 0, 10)
            self.lay.setSpacing(2)
            self.scroll.setWidget(content)
            outer.addWidget(self.scroll)
            self.rows = []
            self.hide()

        def rebuild(self):
            while self.lay.count():
                it = self.lay.takeAt(0)
                if it.widget():
                    it.widget().deleteLater()
                elif it.layout():
                    while it.layout().count():
                        w2 = it.layout().takeAt(0).widget()
                        if w2:
                            w2.deleteLater()
            head = label("MODEL", "semi", 7.5, "faint", spacing=120)
            head.setContentsMargins(20, 0, 20, 0)
            self.lay.addWidget(head)
            sub = label("Every tool you start from here uses it.", "ui", 8.5, "dim")
            sub.setContentsMargins(20, 0, 20, 6)
            self.lay.addWidget(sub)
            cur = M.active_id()
            self.rows = []
            all_packs = M.packs()
            for i, pk in enumerate(all_packs):
                if pk.local and i:            # your own models below a thin line
                    sep = QFrame()
                    sep.setFixedHeight(1)
                    sep.setStyleSheet("background: rgba(255,255,255,20); margin: 0 14px;")
                    self.lay.addSpacing(4)
                    self.lay.addWidget(sep)
                    self.lay.addSpacing(4)
                row = PackRow(pk, pk.id == cur)
                row.clicked.connect(lambda *_, pid=pk.id: self.on_pick(pid))
                if row.reset_b is not None:
                    row.reset_b.clicked.connect(lambda *_, pid=pk.id: self.host.reset_pack(pid))
                self.lay.addWidget(row)
                self.rows.append(row)
            upd = self.host.settings.get("update") or {}
            if upd.get("packs"):                  # new packs in the latest GitHub release
                head2 = label("ON GITHUB", "semi", 7.5, "faint", spacing=120)
                head2.setContentsMargins(20, 10, 20, 2)
                self.lay.addWidget(head2)
                for a in upd["packs"]:
                    r = QHBoxLayout()
                    r.setContentsMargins(20, 0, 14, 0)
                    r.addWidget(label(f"{a['name'].replace(M.PACK_ZIP, '')}  ·  {a['size'] / 1e6:.0f} MB",
                                      "ui", 9, "dim"), 1)
                    r.addWidget(button("Get", "small", lambda a=a: self.host.get_pack(a), 8.5))
                    self.lay.addLayout(r)
            foot = QHBoxLayout()
            foot.setContentsMargins(20, 8, 14, 0)
            foot.addWidget(label("Add one: drop its .zip on this window", "ui", 8, "faint"), 1)
            foot.addWidget(button("Install zip…", "flat", self.host.install_dialog, 8))
            foot.addWidget(button("Folder", "flat", lambda: open_path(M.P.MODELS), 8))
            self.lay.addLayout(foot)
            self.adjustSize()

        def open_at(self, anchor):
            self.rebuild()
            par = self.parentWidget()
            self.setFixedWidth(max(1, min(410, par.width() - 20)))
            self.setMaximumHeight(max(1, par.height() - 20))
            self.adjustSize()
            tl = anchor.mapTo(par, QPoint(0, 0))
            x = max(10, min(tl.x() + anchor.width() - self.width(), par.width() - self.width() - 10))
            y = tl.y() + anchor.height() + 8
            if y + self.height() > par.height() - 10:
                y = tl.y() - self.height() - 8
            y = max(10, min(y, par.height() - self.height() - 10))
            self.scrim.setGeometry(par.rect())
            self.scrim.show()
            self.scrim.raise_()
            self.move(x, y - 8)
            self.show()
            self.raise_()
            animate(self, "pos", QPoint(x, y - 8), QPoint(x, y), 200)
            fade(self, 0, 1, 170, done=self.add_shadow)

        def add_shadow(self):
            """a soft shadow once the fade is over (a widget holds one effect at a time)"""
            if self.isVisible() and self.graphicsEffect() is None:
                sh = QGraphicsDropShadowEffect(self)
                sh.setBlurRadius(36)
                sh.setOffset(0, 10)
                sh.setColor(QColor(0, 0, 0, 150))
                self.setGraphicsEffect(sh)
            act = next((r for r in self.rows if r.active), self.rows[0] if self.rows else None)
            if act is not None:
                act.setFocus()

        def close_menu(self):
            self.scrim.hide()
            if self.isVisible():
                fade(self, 1, 0, 120, IN, self.hide)

        def keyPressEvent(self, e):
            rows = [r for r in self.rows if r.isEnabled()]
            if e.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up) and rows:
                i = next((k for k, r in enumerate(rows) if r.hasFocus()), -1)
                i = (i + (1 if e.key() == Qt.Key.Key_Down else -1)) % len(rows)
                rows[i].setFocus()
            elif e.key() == Qt.Key.Key_Escape:
                self.close_menu()
            else:
                super().keyPressEvent(e)

    # ---------------------------------------------------------------- one row in "All tools"
    class Row(QWidget):
        def __init__(self, card):
            super().__init__()
            self.card = card
            lay = QHBoxLayout(self)
            lay.setContentsMargins(12, 6, 12, 6)
            lay.setSpacing(8)
            self.dot = PulseDot()
            lay.addWidget(self.dot)
            self.title = label(card.title, "ui", 10)
            lay.addWidget(self.title, 1)
            self.state = label("", "mono", 8.5)
            self.state.setStyleSheet(f"color: {SAKURA};")
            lay.addWidget(self.state)
            meta = label(card_meta(card), "ui", 8.5, "dim")
            lay.addWidget(meta)
            if "game" in card.needs:
                lay.addWidget(badge("GAME", BLOOD_HI))

    # ---------------------------------------------------------------- the window
    class Launcher(QMainWindow):
        def __init__(self):
            super().__init__()
            attach_vars()
            self.runner = Runner()
            self.jobs = []
            self.job = None                # the job shown in the console
            self.cr = False                # last write ended on a lone \r
            self.sheet_card = None
            self.rows = {}                 # card key -> (QListWidgetItem, Row)
            self.tiles = {}
            self.sheet_run = None
            self.tick = 0.0
            self.setWindowTitle("AKAYUKI · 赤雪 · launcher")
            screen = app.primaryScreen()
            available = screen.availableGeometry() if screen else None
            width = min(1500, max(1, available.width() - 32)) if available else 1500
            height = min(920, max(1, available.height() - 32)) if available else 920
            self.setMinimumSize(min(1020, width), min(660, height))
            if available:
                self.setGeometry(available.x() + (available.width() - width) // 2,
                                 available.y() + (available.height() - height) // 2, width, height)
            else:
                self.resize(width, height)

            self.settings = settings
            self.tasks = queue.Queue()            # (callback, result) from background threads
            self.bg = Backdrop()
            self.setCentralWidget(self.bg)
            if not framed:
                self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
                self.bg.setMouseTracking(True)    # resize cursors at the edges
            if glass:
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            shell = QVBoxLayout(self.bg)
            shell.setContentsMargins(6 if not framed else 0, 0 if framed else 4, 6 if not framed else 0, 0)
            shell.setSpacing(0)
            if not framed:
                self.titlebar = TitleBar(self)
                shell.addWidget(self.titlebar)
            outer = QVBoxLayout()
            shell.addLayout(outer, 1)
            outer.setContentsMargins(24 if not framed else 30, 6 if not framed else 18, 24 if not framed else 30, 0)
            outer.setSpacing(14)
            self.setAcceptDrops(True)              # drop a model pack .zip to install it

            # header: kanji line + thin title, search on the right
            head = QHBoxLayout()
            tb = QVBoxLayout()
            tb.setSpacing(0)
            k = label("赤雪  ·  STEEL BLOSSOMS RED  ·  COACH", "kanji", 10, spacing=112)
            k.setStyleSheet(f"color: {SAKURA};")
            self.brand_kicker = k
            tb.addWidget(k)
            t = label("AKAYUKI", "thin", 27, weight=QFont.Weight.ExtraLight, spacing=150)
            tb.addWidget(t)
            head.addLayout(tb)
            head.addStretch(1)
            sb = QHBoxLayout()
            sb.setSpacing(12)
            sb.setAlignment(Qt.AlignmentFlag.AlignBottom)
            self.chip = button("", "chip", self.toggle_models, 9)
            self.chip.setToolTip("The model every tool started from here uses  (Ctrl+M)")
            self.chip.setAccessibleName("Choose the model pack used for new runs")
            self.chip.setMinimumWidth(120)
            self.chip.setMaximumWidth(230)
            sb.addWidget(self.chip, 0, Qt.AlignmentFlag.AlignBottom)
            self.search = QLineEdit()
            self.search.setPlaceholderText('Find a tool…   e.g. "calib", "night", "bench"      Ctrl+K')
            self.search.setAccessibleName("Find tools")
            self.search.setClearButtonEnabled(True)
            self.search.setMinimumWidth(160)
            self.search.setMaximumWidth(420)
            self.search.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.search.setFont(font("ui", 9.5))
            self.search.textChanged.connect(self.apply_filter)
            self.search.returnPressed.connect(self.search_enter)
            sb.addWidget(self.search, 0, Qt.AlignmentFlag.AlignBottom)
            head.addLayout(sb)
            outer.addLayout(head)

            # three quick-start tiles
            self.hero_widget = QWidget()
            hero = QHBoxLayout(self.hero_widget)
            hero.setSpacing(14)
            for i, key in enumerate(HERO):
                card = next(c for c in ALL_CARDS if c.key == key)
                tile = Tile(card, i == 0, self.open_sheet, self.run_card)
                self.tiles[key] = tile
                hero.addWidget(tile, 13 if i == 0 else 10)
            outer.addWidget(self.hero_widget)

            # lower: all tools | console
            split = self.split = QSplitter(Qt.Orientation.Horizontal)
            split.setHandleWidth(14)
            split.setChildrenCollapsible(False)
            tools = QFrame()
            tools.setObjectName("panel")
            tl = QVBoxLayout(tools)
            tl.setContentsMargins(0, 0, 0, 0)
            tl.setSpacing(0)
            self.filter_scroll = QScrollArea()
            self.filter_scroll.setWidgetResizable(True)
            self.filter_scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.filter_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self.filter_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.filter_scroll.setStyleSheet(
                "QScrollArea, QScrollArea QWidget { background-color: transparent; border: none; }")
            self.filter_scroll.viewport().setAutoFillBackground(False)
            self.filter_scroll.viewport().setStyleSheet("background-color: transparent;")
            self.fbw = QWidget()
            self.fbw.setAutoFillBackground(False)
            self.fbw.setStyleSheet("background-color: transparent;")
            fb = QHBoxLayout(self.fbw)
            fb.setContentsMargins(6, 2, 6, 0)
            fb.setSpacing(0)
            self.underline = QFrame(self.fbw)
            self.underline.setStyleSheet(f"background: {SAKURA}; border-radius: 1px;")
            self.underline.setFixedHeight(2)
            self.filters = QButtonGroup(self)
            for i, (gk, name) in enumerate([("all", "All tools")] + [(g[0], SHORT.get(g[0], g[1])) for g in GROUPS]):
                b = button(name.upper(), "filter")
                b.setFont(font("semi", 8, spacing=114))
                b.setCheckable(True)
                b.setChecked(i == 0)
                b.setProperty("group", gk)
                self.filters.addButton(b, i)
                fb.addWidget(b)
            fb.addStretch(1)
            self.fbw.setMinimumSize(self.fbw.sizeHint())
            self.filter_scroll.setFixedHeight(self.fbw.sizeHint().height() +
                                              self.filter_scroll.horizontalScrollBar().sizeHint().height())
            self.filter_scroll.setWidget(self.fbw)
            self.filters.idClicked.connect(lambda *_: (self.apply_filter(), self.place_underline()))
            tl.addWidget(self.filter_scroll)
            line = QFrame()
            line.setFixedHeight(1)
            line.setStyleSheet("background: rgba(255,255,255,20);")
            tl.addWidget(line)
            self.list = QListWidget()
            self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
            self.list.itemClicked.connect(self.item_clicked)
            self.list.itemActivated.connect(self.item_clicked)
            self.list.itemDoubleClicked.connect(self.item_double)
            self.headers = {}
            for key, name, kanji, desc, cards in GROUPS:
                hi = QListWidgetItem()
                hi.setFlags(Qt.ItemFlag.NoItemFlags)
                hw = QWidget()
                hl = QHBoxLayout(hw)
                hl.setContentsMargins(12, 10, 12, 2)
                kj = label(kanji, "kanji", 12)
                kj.setStyleSheet(f"color: {SAKURA};")
                hl.addWidget(kj)
                hl.addWidget(label(name.upper(), "semi", 8, "faint", spacing=118))
                hl.addStretch(1)
                hi.setSizeHint(hw.sizeHint())
                self.list.addItem(hi)
                self.list.setItemWidget(hi, hw)
                self.headers[key] = hi
                for c in cards:
                    it = QListWidgetItem()
                    it.setData(Qt.ItemDataRole.UserRole, c.key)
                    it.setToolTip(c.desc)
                    rw = Row(c)
                    it.setSizeHint(QSize(rw.sizeHint().width(), max(34, rw.sizeHint().height())))
                    self.list.addItem(it)
                    self.list.setItemWidget(it, rw)
                    self.rows[c.key] = (it, rw)
            tl.addWidget(self.list, 1)
            hint = label("Click a tool for its options  ·  double-click runs it  ·  Esc closes", "ui", 8, "faint")
            hint.setContentsMargins(12, 4, 12, 6)
            tl.addWidget(hint)
            split.addWidget(tools)

            con = QFrame()
            con.setObjectName("console")
            cl = QVBoxLayout(con)
            cl.setContentsMargins(8, 6, 8, 8)
            cl.setSpacing(4)
            ch = QHBoxLayout()
            ch.addWidget(label("CONSOLE", "thin", 10, spacing=135))
            k2 = label("出力", "kanji", 10)
            k2.setStyleSheet(f"color: {SAKURA};")
            ch.addWidget(k2)
            self.tabs = QTabBar()
            self.tabs.setTabsClosable(False)   # own ✕ buttons (rebuild_tabs), styled to match
            self.tabs.setExpanding(False)
            self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
            self.tabs.setUsesScrollButtons(True)
            self.tabs.setDrawBase(False)
            self.tabs.setFont(font("ui", 9))
            self.tabs.currentChanged.connect(self.tab_changed)
            self.tabs.tabCloseRequested.connect(self.tab_close)
            ch.addWidget(self.tabs, 1)
            self.clear_b = button("Clear finished", "flat", self.clear_finished, 8.5)
            ch.addWidget(self.clear_b)
            cl.addLayout(ch)
            jt = QHBoxLayout()
            self.job_title = label("Nothing running yet. Pick a tool and press Run.", "semi", 10)
            jt.addWidget(self.job_title, 1)
            self.stop_b = button("■  Stop", "stop", self.stop_selected, 9)
            self.stop_b.hide()
            jt.addWidget(self.stop_b)
            cl.addLayout(jt)
            self.activity = ActivityBar()
            cl.addWidget(self.activity)
            self.out = QPlainTextEdit()
            self.out.setReadOnly(True)
            self.out.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.out.setFont(font("mono", 9.5))
            self.out.setMaximumBlockCount(40000)
            cl.addWidget(self.out, 1)
            split.addWidget(con)
            split.setStretchFactor(0, 4)
            split.setStretchFactor(1, 6)
            split.setSizes([560, 840])
            outer.addWidget(split, 1)

            # status bar: both Pythons, the hotkeys, snow
            sbar = self.status_layout = QHBoxLayout()
            sbar.setContentsMargins(0, 2, 0, 6)
            sbar.setSpacing(18)
            self.env_labels = []
            for env in ("live", "lab"):
                name, ver, what = ENVS[env]
                ok = env_python(env)[1]
                where = "" if not ok or venv_dir(env) == ROOT else " (main project folder)"
                lab = label(f"<span style='color:{GOOD if ok else BAD}'>●</span>&nbsp; {env.upper()} {ver}"
                            f"{'' if ok else f'&nbsp; <span style={chr(39)}color:{FAINT}{chr(39)}>missing</span>'}",
                            "ui", 8.5)
                lab.setToolTip(f"{name}{where}: {what}" + ("" if ok else f". Missing: tools use {env_python(env)[0]}"))
                lab.setTextFormat(Qt.TextFormat.RichText)
                self.env_labels.append(lab)
                sbar.addWidget(lab)
            self.model_lab = label("", "ui", 8.5)
            self.model_lab.setTextFormat(Qt.TextFormat.RichText)
            self.model_lab.setAccessibleName("Active model pack")
            sbar.addWidget(self.model_lab)
            sbar.addStretch(1)
            keys = label("F7 HUD  ·  F8 / F9 marks  ·  F10 stop", "ui", 8.5, "dim")
            keys.setToolTip("Stop here = Ctrl+C for the tool: the coach still trains and writes its report")
            self.status_keys = keys
            sbar.addWidget(keys)
            self.update_b = button("", "flat", self.open_update, 8.5)
            self.update_b.setStyleSheet(f"color: {GOLD};")
            self.update_b.hide()
            sbar.addWidget(self.update_b)
            self.setup_b = button("", "flat", self.open_setup, 8.5)
            sbar.addWidget(self.setup_b)
            self.snow_b = button("", "flat", self.toggle_snow, 8.5)
            sbar.addWidget(self.snow_b)
            sbar.addWidget(button("⚙  Settings", "flat", self.open_settings, 8.5))
            self.version_label = label(f"v{M.APP_VERSION}", "ui", 8.5, "faint")
            sbar.addWidget(self.version_label)
            outer.addLayout(sbar)
            self.hero_region()
            self.paint_snow_button()

            # options sheet (over the right side)
            self.sheet = QFrame(self.bg)
            self.sheet.setObjectName("sheet")
            self.sheet.hide()
            sl = QVBoxLayout(self.sheet)
            sl.setContentsMargins(0, 0, 0, 0)
            self.sheet_scroll = QScrollArea()
            self.sheet_scroll.setWidgetResizable(True)
            self.sheet_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.sheet_scroll.viewport().setAutoFillBackground(False)
            self.sheet_scroll.setStyleSheet("QScrollArea { background: transparent; }")
            sl.addWidget(self.sheet_scroll)

            self.toast = Toast(self.bg)
            if SETTINGS_ERROR:
                self.toast.pop(SETTINGS_ERROR, WARN, 7)
            self.menu = ModelMenu(self.bg, self.pick_model, self)
            self.paint_chip()
            self.apply_responsive_layout()
            QShortcut(QKeySequence("Ctrl+M"), self, activated=self.toggle_models)
            QShortcut(QKeySequence("Ctrl+K"), self, activated=self.focus_search)
            QShortcut(QKeySequence("Ctrl+F"), self, activated=self.focus_search)
            QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.escape)

            # motion clock: runs only while a tool runs and the launcher is the active window
            self.motion_timer = QTimer(self)
            self.motion_timer.timeout.connect(self.motion_tick)
            self.apply_filter()
            self.refresh_all()
            self.poll_timer = QTimer(self)
            self.poll_timer.timeout.connect(self.poll)
            self.poll_timer.start(60)
            self.quick = []                       # (item, row) of the Pinned / Recent sections
            self.rebuild_quick()
            self.paint_setup_button()
            self.paint_update_button()
            if online and settings["check_updates"] and not shot and not test_mode \
                    and time.time() - float(settings.get("update_checked") or 0) > 20 * 3600:
                self.run_bg(M.check_update, self.update_checked)     # at most once a day, in the background
            if not settings["setup_seen"] and not shot and not test_mode:
                QTimer.singleShot(500, self.open_setup)              # first start: the setup checklist

        # ------------------------------------------------ layout helpers
        def hero_region(self):
            t = self.tiles.get(HERO[0])
            if t is not None:
                self.bg.region_h = max(200, t.geometry().bottom() + 10)

        def changeEvent(self, e):
            super().changeEvent(e)
            if e.type() == e.Type.WindowStateChange and not framed:
                self.titlebar.paint_max()     # maximise <-> restore glyph

        def resizeEvent(self, e):
            super().resizeEvent(e)
            if hasattr(self, "status_layout"):
                self.apply_responsive_layout()
            QTimer.singleShot(0, self.hero_region)
            QTimer.singleShot(0, lambda: self.place_underline(False))
            self.place_sheet()
            if self.menu.isVisible():
                self.menu.close_menu()

        def apply_responsive_layout(self, width=None, height=None):
            width = self.width() if width is None else width
            height = self.height() if height is None else height
            compact = width < 1100
            stacked = width < 900
            self.brand_kicker.setVisible(not compact)
            self.search.setMinimumWidth(150 if compact else 320)
            self.search.setPlaceholderText("Find a tool…   Ctrl+K" if compact else
                                           'Find a tool…   e.g. "calib", "night", "bench"      Ctrl+K')
            self.hero_widget.setVisible(width >= 720 and height >= 660)
            self.split.setOrientation(Qt.Orientation.Vertical if stacked else Qt.Orientation.Horizontal)
            self.split.setStretchFactor(0, 1 if stacked else 4)
            self.split.setStretchFactor(1, 1 if stacked else 6)
            if stacked and self.split.height() > 0:
                self.split.setSizes([max(1, int(self.split.height() * 0.45)),
                                     max(1, int(self.split.height() * 0.55))])
            for item in self.env_labels:
                item.setVisible(not stacked)
            self.model_lab.setVisible(not compact)
            self.status_keys.setVisible(not compact)
            self.version_label.setVisible(not compact)
            self.status_layout.setSpacing(8 if compact else 18)

        def showEvent(self, e):
            super().showEvent(e)
            QTimer.singleShot(0, lambda: self.place_underline(False))

        def place_underline(self, slide=True):
            b = self.filters.checkedButton()
            if b is None:
                return
            g = b.geometry()
            to = QRect(g.x() + 9, g.bottom() - 1, max(8, g.width() - 18), 2)
            if slide and self.underline.isVisible():
                animate(self.underline, "geometry", self.underline.geometry(), to, 260)
            else:
                animate(self.underline, "geometry", to, to, 0)

        def motion_tick(self):
            win = self.window()
            if not win.isActiveWindow() or win.isMinimized():
                return                        # the game has focus: spend nothing
            PulseDot.phase = time.monotonic()
            for _it, rw in list(self.rows.values()) + [q for q in self.quick if q[1] is not None]:
                if rw.dot.pulse:
                    rw.dot.update()
            if self.activity.on:
                self.activity.update()

        # ------------------------------------------------ the model picker
        def paint_chip(self):
            pid = M.active_id()
            pk = next((k for k in M.packs() if k.id == pid), None)
            name = pk.name if pk else pid
            ver = f"  <span style='color:{FAINT}'>v{pk.version.lstrip('v')}</span>" if pk and pk.version else ""
            self.chip.setText(f"◆   {name}    ▾")
            self.model_lab.setText(f"<span style='color:{SAKURA}'>◆</span>&nbsp; MODEL&nbsp; "
                                   f"<span style='color:{FAINT}'>{name}{ver}</span>")

        def toggle_models(self):
            if self.menu.isVisible() and self.menu.scrim.isVisible():
                self.menu.close_menu()
            else:
                self.menu.open_at(self.chip)

        def pick_model(self, pid):
            pk = next((k for k in M.packs() if k.id == pid), None)
            self.menu.close_menu()
            if pk is None or not pk.usable:
                self.toast.pop(f"Can't use that model: {'; '.join(pk.problems) if pk else 'it is gone'}", WARN)
                return
            os.environ["AKAYUKI_MODEL"] = pid     # every tool started from now on (Runner copies os.environ)
            try:
                M.set_active(pid)                  # and the command line, next time
            except OSError as e:
                self.toast.pop(f"Using {pk.name} here; couldn't save the choice ({e.__class__.__name__})", WARN)
            else:
                busy = any(j.status in ("starting", "running", "stopping") for j in self.jobs)
                self.toast.pop(f"Now using {pk.name}" + (" for new runs" if busy else ""))
            self.paint_chip()

        def place_sheet(self):
            if not self.sheet.isVisible():
                return
            w = min(max(1, self.bg.width() - 16), max(360, min(520, int(self.bg.width() * 0.36))))
            t = self.tiles.get(HERO[0])
            top = max(0, t.geometry().top() - 4) if t is not None else 74
            bottom = self.split.geometry().bottom() + 1 if self.split.isVisible() else self.bg.height()
            self.sheet.setGeometry(max(0, self.bg.width() - w - 8), top, w, max(200, bottom - top))

        def paint_snow_button(self):
            self.snow_b.setText("❄  snow: on" if self.bg.snow else "❄  snow: off")

        def toggle_snow(self):
            self.bg.set_snow(not self.bg.snow)
            self.paint_snow_button()
            self.save({"snow": self.bg.snow})

        def save(self, changes):
            self.settings.update(changes)
            try:
                save_settings(self.settings)
            except OSError as e:
                self.toast.pop(f"Couldn't save launcher settings ({type(e).__name__}); changes last until exit.",
                               WARN, 6)

        # ------------------------------------------------ background work (installs, downloads, update check)
        def run_bg(self, fn, done, *args):
            """fn(*args) on a thread; done(result or exception) back on the UI thread (poll)"""
            def work():
                try:
                    r = fn(*args)
                except Exception as e:            # handed to done, which reports it
                    r = e
                self.tasks.put((done, r))
            threading.Thread(target=work, daemon=True).start()

        # ------------------------------------------------ drag a model pack in
        def dragEnterEvent(self, e):
            urls = e.mimeData().urls() if e.mimeData().hasUrls() else []
            if len(urls) == 1 and urls[0].isLocalFile():
                pth = pathlib.Path(urls[0].toLocalFile())
                if pth.suffix.lower() == ".zip" or (pth / "model.json").exists():
                    e.acceptProposedAction()
                    return
            e.ignore()

        def dropEvent(self, e):
            self.install_from(pathlib.Path(e.mimeData().urls()[0].toLocalFile()))
            e.acceptProposedAction()

        def install_dialog(self):
            self.menu.close_menu()
            pth, _ = QFileDialog.getOpenFileName(self, "Install a model pack", str(pathlib.Path.home()),
                                                 "Model pack (*.zip)")
            if pth:
                self.install_from(pathlib.Path(pth))

        def install_from(self, pth):
            self.toast.pop(f"Installing {pth.name}…", GOLD, 60)
            self.run_bg(M.install, self.installed, pth)

        def installed(self, r):
            if isinstance(r, Exception):
                self.toast.pop(f"Not installed: {r}", WARN, 6)
                return
            self.toast.pop(f"Installed {r.name} {r.version}. Pick it with the model chip (Ctrl+M).", GOOD, 5)
            self.paint_setup_button()

        def get_pack(self, asset):
            self.menu.close_menu()
            self.toast.pop(f"Downloading {asset['name']}…", GOLD, 600)
            self.run_bg(M.download_and_install, self.got_pack, asset)

        def got_pack(self, r):
            if not isinstance(r, Exception):
                upd = self.settings.get("update") or {}
                upd["packs"] = [a for a in upd.get("packs", []) if a["name"][:-len(M.PACK_ZIP)] != r.folder.name]
                self.save({"update": upd})
            self.installed(r)

        def reset_pack(self, pid):
            self.menu.close_menu()
            pk = next((k for k in M.packs() if k.id == pid), None)
            if pk is None:
                return
            r = QMessageBox.question(self, "AKAYUKI", f"Go back to the shipped {pk.name}? What you trained on top "
                                     "of it moves to backups/model_packs/ (kept, not deleted).")
            if r != QMessageBox.StandardButton.Yes:
                return
            try:
                dest = M.reset(pid)
            except OSError as e:
                self.toast.pop(f"Couldn't reset: {e}", WARN, 6)
                return
            self.toast.pop(f"{pk.name} is back to the shipped networks" + (f" (yours: backups/{dest.parent.name}/"
                           f"{dest.name})" if dest else ""), GOOD, 5)

        # ------------------------------------------------ update check (GitHub releases)
        def update_checked(self, r):
            if isinstance(r, Exception) or r is None:
                return                            # offline / no public release: say nothing
            self.save({"update_checked": time.time(), "update": r})
            self.paint_update_button()
            if r["newer"]:
                self.toast.pop(f"AKAYUKI {r['version']} is out: see the status bar", GOLD, 5)
            elif r["packs"]:
                self.toast.pop(f"{len(r['packs'])} new model pack(s) on GitHub: open the model chip", GOLD, 5)

        def paint_update_button(self):
            u = self.settings.get("update") or {}
            if u.get("newer") and M.vtuple(u.get("version", "0")) > M.vtuple(M.APP_VERSION):
                self.update_b.setText(f"⬆  Update {u['version']}")
                self.update_b.setToolTip("Open the release page")
                self.update_b.show()
            else:
                self.update_b.hide()

        def open_update(self):
            u = self.settings.get("update") or {}
            if str(u.get("url", "")).startswith("https://"):
                QDesktopServices.openUrl(QUrl(u["url"]))

        # ------------------------------------------------ shared right-hand panel (options, settings, setup)
        def new_panel(self, kanji, kicker, title):
            body = QWidget()
            body.setObjectName("sheetbody")
            lay = QVBoxLayout(body)
            lay.setContentsMargins(26, 18, 26, 22)
            lay.setSpacing(8)
            top = QHBoxLayout()
            kj = label(kanji, "kanji", 22)
            kj.setStyleSheet(f"color: {SAKURA};")
            top.addWidget(kj)
            top.addWidget(label(kicker.upper(), "semi", 8, "dim", spacing=118))
            top.addStretch(1)
            body.top = top
            close = button("✕", "flat", self.close_sheet, 11)
            close.setAccessibleName("Close panel")
            close.setToolTip("Close panel (Esc)")
            top.addWidget(close)
            lay.addLayout(top)
            lay.addWidget(label(title, "thin", 20))
            return body, lay

        def show_panel(self, body, was_open):
            self.sheet_scroll.setWidget(body)
            self.sheet.show()
            self.sheet.raise_()
            self.place_sheet()
            if was_open:
                fade(body, 0, 1, 160)
            else:
                end = self.sheet.pos()
                animate(self.sheet, "pos", end + QPoint(56, 0), end, 260)
                fade(self.sheet, 0, 1, 200)

        def switch_row(self, lay, text, on, slot, note=""):
            r = QHBoxLayout()
            r.setSpacing(8)
            col = QVBoxLayout()
            col.setSpacing(1)
            col.addWidget(label(text, "ui", 9.5, wrap=True))
            if note:
                col.addWidget(label(note, "ui", 8.5, "faint", wrap=True))
            r.addLayout(col, 1)
            v = Var(bool(on))
            t = Toggle(v)
            v.listeners.append(lambda: slot(v.get()))
            r.addWidget(t, 0, Qt.AlignmentFlag.AlignTop)
            lay.addLayout(r)
            lay.addSpacing(4)
            return t

        def open_settings(self):
            was_open = self.sheet.isVisible()
            self.sheet_card, self.sheet_run = None, None
            body, lay = self.new_panel("設", "Launcher", "Settings")
            lay.addSpacing(6)
            st = self.settings
            self.switch_row(lay, "Falling snow and petals", self.bg.snow, lambda on: self.toggle_snow()
                            if on != self.bg.snow else None, "Pauses by itself while the game has focus.")
            self.switch_row(lay, "Check GitHub for updates and new model packs", st["check_updates"],
                            lambda on: self.save({"check_updates": on}),
                            "Once a day at most: checks the AKAYUKI and model-pack release pages. No personal data "
                            "is sent. Off by default; results appear when public releases are available.")
            lay.addSpacing(6)
            lay.addWidget(label("WINDOW  (applies next time the launcher opens)", "semi", 7.5, "faint", spacing=118))
            self.switch_row(lay, "Launcher's own title bar", st["titlebar"], lambda on: self.save({"titlebar": on}),
                            "Dark, borderless window. Drag the bar to move (snapping still works), drag the edges "
                            "to resize. Off: the normal Windows frame, made dark.")
            self.switch_row(lay, "Glass: see the desktop blurred through the window", st["glass"],
                            lambda on: self.save({"glass": on}),
                            "Windows 10/11 blur (not acrylic, which lags when you drag the window on Windows 10). "
                            "Uses the launcher's own title bar. Costs a little GPU while the launcher is visible.")
            lay.addSpacing(6)
            lay.addWidget(label("MORE", "semi", 7.5, "faint", spacing=118))
            r = QHBoxLayout()
            r.addWidget(button("Setup checklist", "small", self.open_setup, 9))
            r.addWidget(button("Model packs  (Ctrl+M)", "small", self.toggle_models, 9))
            r.addStretch(1)
            lay.addLayout(r)
            lay.addSpacing(10)
            lay.addWidget(label(f"AKAYUKI {M.APP_VERSION}  ·  settings: {SETTINGS_FILE.name}", "ui", 8, "faint"))
            lay.addStretch(1)
            self.show_panel(body, was_open)

        # ------------------------------------------------ first-run setup checklist
        def setup_items(self):
            """(done?, title, detail, button text, action) for each step"""
            items = []
            for env in ("live", "lab"):
                ok, (name, ver, what) = env_python(env)[1], ENVS[env]
                items.append((ok, f"{name} (Python {ver})", f"for {what}" if ok else
                              f"Not found. setup/setup_envs.bat makes it (needs Python {ver} installed).",
                              None if ok else "Run setup", lambda: open_path(ROOT / "setup" / "setup_envs.bat")))
            live = venv_dir("live")
            site = (live / ENVS["live"][0] / "Lib" / "site-packages" / "PySide6") if live and base.WIN else None
            ok = site is None or site.exists()
            items.append((ok, "This launcher's look in .venv-live", "PySide6 is installed" if ok else
                          "PySide6 missing: setup_envs.bat installs it", None if ok else "Run setup",
                          lambda: open_path(ROOT / "setup" / "setup_envs.bat")))
            pid = M.active_id()
            pk = next((k for k in M.packs() if k.id == pid), None)
            pulled = pk is not None and not pk.problems and "git lfs" not in pk.warning
            items.append((pulled, "Model files downloaded", "ok" if pulled else
                          "Some model files are Git LFS placeholders: run  git lfs pull  in the project folder",
                          None if pulled else "Copy command", lambda: QApplication.clipboard().setText("git lfs pull")))
            have = pk is not None and bool(pk.paths())
            items.append((have, "A model to coach with", f"{pk.name}: {pk.roles_text()}" if have else
                          "Nothing trained yet: play a coach session, or pick or install a model pack",
                          None if have else "Model packs", self.toggle_models))
            dot = (ROOT / "assets" / "dot_profile.json").exists()
            items.append((dot, "Aim dot calibrated", "assets/dot_profile.json found" if dot else
                          "Run once with Roblox open, and again whenever you change your aim dot",
                          None if dot else "Open",
                          lambda: self.open_sheet(next(c for c in ALL_CARDS if c.key == "dot"))))
            g = bool(self.settings["game_settings_ok"])
            items.append((g, "Roblox settings for recording", "Text size 100%, your own aim dot, Tanto outline on, "
                          "chat bubbles off, invert look/swing off, borderless 2560x1440 at 180 fps",
                          None if g else "They're set", lambda: (self.save({"game_settings_ok": True}), self.open_setup())))
            return items

        def paint_setup_button(self):
            items = self.setup_items()
            done = sum(1 for i in items if i[0])
            col = GOOD if done == len(items) else WARN
            self.setup_b.setText(f"● Setup {done}/{len(items)}")
            self.setup_b.setStyleSheet(f"color: {col};")

        def open_setup(self):
            was_open = self.sheet.isVisible()
            self.sheet_card, self.sheet_run = None, None
            items = self.setup_items()
            done = sum(1 for i in items if i[0])
            body, lay = self.new_panel("始", "First steps", "Set up AKAYUKI")
            lay.addWidget(label(f"{done} of {len(items)} done. Everything here can also wait: the launcher works "
                                "without it.", "ui", 9.5, "dim", wrap=True))
            lay.addSpacing(8)
            for ok, title, detail, btext, act in items:
                r = QHBoxLayout()
                r.setSpacing(10)
                mark = label("✓" if ok else "○", "semi", 12)
                mark.setStyleSheet(f"color: {GOOD if ok else FAINT};")
                mark.setFixedWidth(18)
                r.addWidget(mark, 0, Qt.AlignmentFlag.AlignTop)
                col = QVBoxLayout()
                col.setSpacing(1)
                col.addWidget(label(title, "semi" if not ok else "ui", 10, None if not ok else "dim"))
                col.addWidget(label(detail, "ui", 8.5, "faint", wrap=True))
                r.addLayout(col, 1)
                if btext:
                    r.addWidget(button(btext, "small", act, 8.5), 0, Qt.AlignmentFlag.AlignTop)
                lay.addLayout(r)
                lay.addSpacing(6)
            lay.addSpacing(6)
            r = QHBoxLayout()
            r.addWidget(button("Run the health check", "run", lambda: self.run_card(
                next(c for c in ALL_CARDS if c.key == "health")), 9.5))
            r.addWidget(button("Done", None, self.close_sheet, 9.5))
            r.addStretch(1)
            lay.addLayout(r)
            lay.addStretch(1)
            self.save({"setup_seen": True})
            self.show_panel(body, was_open)
            self.paint_setup_button()

        # ------------------------------------------------ pinned + recent
        def toggle_pin(self, card):
            pins = [k for k in self.settings["pinned"] if k != card.key]
            if card.key not in self.settings["pinned"]:
                pins.insert(0, card.key)
            self.save({"pinned": pins})
            self.rebuild_quick()
            if self.sheet_card is card:
                self.paint_pin(card)
            self.toast.pop(("Pinned " if card.key in pins else "Unpinned ") + card.title, SAKURA, 2)

        def paint_pin(self, card):
            b = getattr(self, "pin_b", None)
            if b is not None:
                try:
                    on = card.key in self.settings["pinned"]
                    b.setText("★  Pinned" if on else "☆  Pin")
                    b.setStyleSheet(f"color: {GOLD};" if on else "")
                except RuntimeError:
                    self.pin_b = None

        def note_recent(self, card):
            rec = [card.key] + [k for k in self.settings["recent"] if k != card.key]
            if rec[:5] != self.settings["recent"][:5]:
                self.save({"recent": rec[:5]})
                self.rebuild_quick()

        def rebuild_quick(self):
            """Pinned and Recent sections at the top of All tools"""
            for it, _rw in self.quick:
                self.list.takeItem(self.list.row(it))
            self.quick = []
            keys = {c.key for c in ALL_CARDS}
            pinned = [k for k in self.settings["pinned"] if k in keys]
            recent = [k for k in self.settings["recent"] if k in keys and k not in pinned][:3]
            pos = 0
            for title, kanji, ks in (("Pinned", "★", pinned), ("Recent", "近", recent)):
                if not ks:
                    continue
                hi = QListWidgetItem()
                hi.setFlags(Qt.ItemFlag.NoItemFlags)
                hw = QWidget()
                hl = QHBoxLayout(hw)
                hl.setContentsMargins(12, 10, 12, 2)
                kj = label(kanji, "kanji", 12)
                kj.setStyleSheet(f"color: {GOLD if title == 'Pinned' else SAKURA};")
                hl.addWidget(kj)
                hl.addWidget(label(title.upper(), "semi", 8, "faint", spacing=118))
                hl.addStretch(1)
                hi.setSizeHint(hw.sizeHint())
                self.list.insertItem(pos, hi)
                self.list.setItemWidget(hi, hw)
                self.quick.append((hi, None))
                pos += 1
                for k in ks:
                    c = next(x for x in ALL_CARDS if x.key == k)
                    it = QListWidgetItem()
                    it.setData(Qt.ItemDataRole.UserRole, c.key)
                    it.setToolTip(c.desc)
                    rw = Row(c)
                    it.setSizeHint(QSize(rw.sizeHint().width(), max(34, rw.sizeHint().height())))
                    self.list.insertItem(pos, it)
                    self.list.setItemWidget(it, rw)
                    self.quick.append((it, rw))
                    pos += 1
            self.apply_filter()
            self.refresh_all()

        def focus_search(self):
            self.search.setFocus()
            self.search.selectAll()

        def escape(self):
            if self.menu.isVisible():
                self.menu.close_menu()
            elif self.sheet.isVisible():
                self.close_sheet()
            elif self.search.text():
                self.search.clear()

        # ------------------------------------------------ filter + search
        def current_group(self):
            b = self.filters.checkedButton()
            return b.property("group") if b else "all"

        def set_group(self, key):
            for b in self.filters.buttons():
                if b.property("group") == key:
                    b.setChecked(True)
            self.apply_filter()
            self.place_underline()

        def apply_filter(self, *_):
            words = self.search.text().lower().split()
            grp = self.current_group()
            shown = {}
            for c in ALL_CARDS:
                gk = GROUP_OF[c.key][0]
                ok = (grp == "all" or gk == grp) if not words else all(w in search_text(c) for w in words)
                self.rows[c.key][0].setHidden(not ok)
                shown[gk] = shown.get(gk, 0) + ok
            for gk, hi in self.headers.items():
                hi.setHidden(not shown.get(gk))
            for it, _rw in getattr(self, "quick", []):
                it.setHidden(bool(words) or grp != "all")

        def visible_cards(self):
            return [c for c in ALL_CARDS if not self.rows[c.key][0].isHidden()]   # Pinned/Recent repeat these

        def search_enter(self):
            v = self.visible_cards()
            if v:
                self.open_sheet(v[0])

        def item_clicked(self, it):
            key = it.data(Qt.ItemDataRole.UserRole)
            if key:
                self.open_sheet(next(c for c in ALL_CARDS if c.key == key))

        def item_double(self, it):
            key = it.data(Qt.ItemDataRole.UserRole)
            if key:
                c = next(c for c in ALL_CARDS if c.key == key)
                if c.action:
                    self.open_card(c)
                elif self.running_job(c) is not None:
                    self.open_sheet(c)            # already running: show it; Stop is a deliberate click (audit L4)
                else:
                    self.run_card(c)

        # ------------------------------------------------ the options sheet
        def open_sheet(self, card):
            was_open = self.sheet.isVisible()
            self.sheet_card = card
            g = GROUP_OF[card.key]
            body, lay = self.new_panel(g[2], g[1], card.title)
            self.pin_b = button("", "flat", lambda: self.toggle_pin(card), 8.5)
            self.pin_b.setToolTip("Pinned tools sit at the top of All tools")
            body.top.insertWidget(body.top.count() - 1, self.pin_b)
            self.paint_pin(card)
            badges = QHBoxLayout()
            badges.setSpacing(6)
            for n in ("game", "gpu", "laptop"):
                if n in card.needs:
                    badges.addWidget(badge(base.NEEDS_TEXT[n], BLOOD_HI if n == "game" else (INFO if n == "laptop" else DIM)))
            if card.script and not card.envs:
                ok = env_python(card.env)[1]
                badges.addWidget(badge(f"{card.env.upper()} {ENVS[card.env][1]}", GOLD if ok else BAD))
            badges.addStretch(1)
            lay.addLayout(badges)
            lay.addWidget(label(card.desc, "ui", 9.5, "dim", wrap=True))
            sep = QFrame()
            sep.setFixedHeight(1)
            sep.setStyleSheet("background: rgba(255,255,255,24);")
            lay.addSpacing(4)
            lay.addWidget(sep)
            lay.addSpacing(2)

            preview = label("", "mono", 8.5, "preview", wrap=True)
            preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

            def changed():
                if card.script and preview is not None:
                    try:
                        preview.setText(card.preview())
                    except RuntimeError:      # sheet already rebuilt
                        return
                self.refresh_tiles()

            def row(text, warn=False):
                r = QHBoxLayout()
                r.setSpacing(8)
                lab = label(text, "ui", 9.5, "warnlabel" if warn else None, wrap=True)
                r.addWidget(lab, 1)
                lay.addLayout(r)
                return r

            def listen(var):
                var.listeners = [f for f in var.listeners if getattr(f, "_sheet", None) is None]
                changed._sheet = True
                var.listeners.append(changed)

            if card.envs:
                r = row("Python")
                r.addWidget(segmented([f"{e} {ENVS[e][1]}" if e in ENVS else "both" for e in card.envs],
                                      _EnvIndex(card)))
                listen(card.env_var)
            for o in card.opts:
                if isinstance(o, Flag):
                    r = row(o.label + ("  (practice only)" if o.warn else ""), o.warn)
                    r.addWidget(Toggle(o.var))
                elif isinstance(o, Choice):
                    r = row(o.label)
                    r.addWidget(segmented([t for t, _ in o.options], o.var))
                elif isinstance(o, Number):
                    r = row(o.label)
                    e = QLineEdit(o.var.get())
                    e.setFont(font("mono", 9.5))
                    e.setAlignment(Qt.AlignmentFlag.AlignRight)
                    e.setFixedWidth(max(60, 13 * o.width))
                    pat = r"\d*(\.\d*)?" if o.flag in FLOAT_FLAGS else r"\d*"
                    e.setValidator(QRegularExpressionValidator(QRegularExpression(pat), e))
                    e.textChanged.connect(o.var.set)
                    r.addWidget(e)
                    if o.unit:
                        r.addWidget(label(o.unit, "ui", 8.5, "dim"))
                elif isinstance(o, File):
                    r = row(o.label)
                    pl = label(pathlib.Path(o.var.get()).name if o.var.get() else "none chosen", "mono", 8.5, "path")
                    pl.setToolTip(o.var.get())
                    r.addWidget(pl)
                    r.addWidget(button("Choose…", "small", lambda o=o, pl=pl: self.pick_file(o, pl), 8.5))
                listen(o.var)

            lay.addSpacing(6)
            run_row = QHBoxLayout()
            if card.script:
                lay.addWidget(label("COMMAND", "semi", 7.5, "faint", spacing=118))
                lay.addWidget(preview)
                changed()
                b = button("RUN", "run", lambda: self.sheet_run_clicked(card), 10)
                b.setMinimumWidth(130)
                self.sheet_run = b
            else:
                p = card.action()
                pl = label(p.relative_to(ROOT).as_posix() if p else "nothing yet", "mono", 8.5, "path", wrap=True)
                lay.addWidget(pl)
                b = button("OPEN", "open", lambda: self.open_card(card), 10)
                b.setMinimumWidth(130)
                self.sheet_run = None
            run_row.addWidget(b)
            run_row.addStretch(1)
            lay.addSpacing(4)
            lay.addLayout(run_row)
            if "game" in card.needs:
                coach = card.script == "tools/akayuki_coach.py"     # F10 is the coach's own stop key
                lay.addWidget(label("Open Roblox first." + (" F10 ends the session; Stop here does the same."
                                                            if coach else ""), "ui", 8.5, "faint", wrap=True))
            lay.addStretch(1)
            self.show_panel(body, was_open)
            self.refresh_all()
            it = self.rows[card.key][0]
            self.list.setCurrentItem(it)

        def close_sheet(self):
            if motion and self.sheet.isVisible() and self.sheet.width() > 0:
                ghost = QLabel(self.bg)           # the sheet hides at once; a picture of it slides away
                ghost.setPixmap(self.sheet.grab())
                ghost.setGeometry(self.sheet.geometry())
                ghost.show()
                ghost.raise_()
                animate(ghost, "pos", ghost.pos(), ghost.pos() + QPoint(56, 0), 180, IN)
                fade(ghost, 1, 0, 180, IN, ghost.deleteLater, keep=True)
            self.sheet.hide()
            self.sheet_card = None
            self.sheet_run = None

        def pick_file(self, o, pl):
            types = ";;".join(f"{n} ({p})" for n, p in o.types)
            start = str(o.initial) if o.initial and pathlib.Path(o.initial).exists() else str(ROOT)
            p, _ = QFileDialog.getOpenFileName(self, o.label, start, types)
            if p:
                o.var.set(str(pathlib.Path(p)))
                pl.setText(pathlib.Path(p).name)
                pl.setToolTip(str(pathlib.Path(p)))

        def sheet_run_clicked(self, card):
            started = self.running_job(card) is None
            self.run_card(card)
            if started and self.running_job(card) is not None:
                self.close_sheet()          # show the console with the new run

        # ------------------------------------------------ jobs
        def running_job(self, card):
            return next((j for j in self.jobs if j.card is card and j.status in ("starting", "running", "stopping")), None)

        def run_card(self, card):
            """Run; on a running card: Stop (Ctrl+C), then Force stop. Same as akayuki.py."""
            j = self.running_job(card)
            if j:
                Runner.stop(j, force=j.stopping)
                j.status = "stopping"
                self.refresh_all()
                return
            miss = card.missing()
            if miss:
                self.show_note(f"{card.title}: choose a file first ({miss[0]}).")
                if self.sheet_card is not card:
                    self.open_sheet(card)
                return
            j = Job(card, card.commands())
            if card.script:
                pid = M.active_id()
                if pid != M.P.LOCAL_PACK:
                    j.chunks.append((f"model: {pid}\n", "dim"))
            self.jobs.append(j)
            self.select_job(j)
            self.runner.start(j)
            self.note_recent(card)
            self.refresh_all()

        def open_card(self, card):
            p = card.action()
            if p is None or not p.exists():
                self.show_note(f"{card.title}: nothing yet.")
                return
            open_path(p)
            if p.suffix == ".md":            # also show it here
                j = Job(card, [])
                j.status, j.rc, j.t1 = "done", 0, time.time()
                j.chunks = [(f"{p.relative_to(ROOT).as_posix()}\n\n", "cmd"),
                            (p.read_text(encoding="utf-8", errors="replace"), None)]
                self.jobs.append(j)
                self.select_job(j)
                self.refresh_all()

        def show_note(self, msg):
            """a short note as a toast (it used to be a console tab)"""
            self.toast.pop(msg, WARN, 5)

        def stop_selected(self):
            j = self.job
            if j and j.status in ("starting", "running", "stopping"):
                self.run_card(j.card)

        def clear_finished(self):
            self.jobs[:] = [j for j in self.jobs if j.status in ("starting", "running", "stopping")]
            if self.job not in self.jobs:
                self.job = self.jobs[-1] if self.jobs else None
            self.rebuild_tabs()
            self.render_job()
            self.refresh_all()

        def tab_close(self, i):
            if not 0 <= i < len(self.jobs):
                return
            j = self.jobs[i]
            if j.status in ("starting", "running", "stopping"):
                self.job_title.setText(f"{j.title} is still running: press Stop first.")
                return
            del self.jobs[i]
            if self.job is j:
                self.job = self.jobs[min(i, len(self.jobs) - 1)] if self.jobs else None
            self.rebuild_tabs()
            self.render_job()
            self.refresh_all()

        def select_job(self, j):
            self.job = j
            self.rebuild_tabs()
            self.render_job()

        def tab_changed(self, i):
            if getattr(self, "_building", False) or not 0 <= i < len(self.jobs):
                return
            if self.jobs[i] is not self.job:
                self.job = self.jobs[i]
                self.render_job()
                self.refresh_all()

        def rebuild_tabs(self):
            self._building = True
            try:
                while self.tabs.count():
                    self.tabs.removeTab(0)
                for j in self.jobs:
                    i = self.tabs.addTab(self.tab_text(j))
                    x = button("✕", "tabx", lambda j=j: self.tab_close(self.jobs.index(j)) if j in self.jobs else None, 8)
                    x.setToolTip("Close this tab (finished runs only)")
                    self.tabs.setTabButton(i, QTabBar.ButtonPosition.RightSide, x)
                self.tabs.setCurrentIndex(self.jobs.index(self.job) if self.job in self.jobs else -1)
            finally:
                self._building = False
            self.paint_tabs()

        def tab_text(self, j):
            env = "+".join(e for e, _ in j.cmds)
            return f"●  {j.title}" + (f"  [{env}]" if env else "")

        def paint_tabs(self):
            for i, j in enumerate(self.jobs):
                if i < self.tabs.count():
                    self.tabs.setTabTextColor(i, QColor(self.status_color(j)))
                    self.tabs.setTabToolTip(i, f"{j.title}: {self.status_text(j)}  {j.elapsed()}")

        def status_color(self, j):
            return {"starting": GOLD, "running": SAKURA, "stopping": WARN}.get(
                j.status, GOOD if j.rc == 0 else (WARN if j.stopping else BAD))

        def status_text(self, j):
            if j.status != "done":
                return j.status
            return "finished" if j.rc == 0 else ("stopped" if j.stopping else f"failed (exit {j.rc})")

        def refresh_all(self):
            for it, rw in list(self.rows.values()) + [q for q in getattr(self, "quick", []) if q[1] is not None]:
                c = rw.card
                j = self.running_job(c)
                rw.dot.set(self.status_color(j) if j else None, j is not None and j.status != "done")
                rw.state.setText(f"{j.status} {j.elapsed()}" if j else "")
            self.refresh_tiles()
            if self.sheet_run is not None and self.sheet_card is not None:
                try:
                    self.style_run(self.sheet_run, self.running_job(self.sheet_card), "RUN", "run")
                except RuntimeError:
                    self.sheet_run = None
            j = self.job
            live = bool(j and j.status in ("starting", "running", "stopping"))
            if live:
                self.stop_b.setText("Force stop" if j.stopping else "■  Stop")
                self.stop_b.show()
            else:
                self.stop_b.hide()
            self.activity.set_on(live)
            want = motion and any(x.status != "done" for x in self.jobs)
            if want and not self.motion_timer.isActive():
                self.motion_timer.start(33)
            elif not want and self.motion_timer.isActive():
                self.motion_timer.stop()
            if j:
                self.job_title.setText(f"{j.title}   ·   {self.status_text(j)}   {j.elapsed()}")
                self.job_title.setStyleSheet(f"color: {self.status_color(j) if j.status == 'done' else SNOW};")
            else:
                self.job_title.setText("Nothing running yet. Pick a tool and press Run.")
                self.job_title.setStyleSheet("")
            self.paint_tabs()

        def refresh_tiles(self):
            for tile in self.tiles.values():
                self.style_run(tile.btn, self.running_job(tile.card), "RUN", "run" if tile.main else None)
                tile.opts.setText(self.opt_summary(tile.card))

        def style_run(self, b, j, idle_text, idle_kind):
            if j is None:
                b.setText(idle_text)
                set_kind(b, idle_kind or "")
            else:
                b.setText("FORCE STOP" if j.stopping else "■  STOP")
                set_kind(b, "stop")

        def opt_summary(self, card):
            bits = []
            if card.envs:
                bits.append(card.env_var.get())
            for o in card.opts:
                if isinstance(o, Choice):
                    bits.append(o.options[o.var.get()][0])
            return " · ".join(bits)

        # ------------------------------------------------ console output
        def fmt(self, tag):
            f = QTextCharFormat()
            if tag in TAGS:
                f.setForeground(QColor(TAGS[tag]))
            if tag == "cmd":
                f.setFontWeight(QFont.Weight.Bold)
            return f

        def write(self, text, tag=None):
            """append tool output: ANSI colours become formats, a lone \\r rewrites the line (progress bars)"""
            cur = self.out.textCursor()
            cur.movePosition(QTextCursor.MoveOperation.End)
            col = tag
            pos = 0
            segs = []
            for m in ANSI_RE.finditer(text):
                segs.append((text[pos:m.start()], col))
                if m.group(2) == "m":
                    for c in m.group(1).split(";"):
                        if c in ANSI:
                            col = ANSI[c] if ANSI[c] else tag
                pos = m.end()
            segs.append((text[pos:], col))
            for s, t in segs:
                for piece in re.split(r"(\r\n|\r|\n)", s):
                    if not piece:
                        continue
                    if piece == "\r":
                        self.cr = True
                        continue
                    if piece in ("\n", "\r\n"):
                        self.cr = False
                        cur.insertText("\n", self.fmt(None))
                        continue
                    if self.cr:
                        cur.movePosition(QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor)
                        cur.removeSelectedText()
                        self.cr = False
                    m = None if t else WORD_RE.match(piece)
                    if m and cur.positionInBlock() == 0:      # PASS / WARN / FAIL / ok starting a line
                        cur.insertText(m.group(1), self.fmt(WORDS[m.group(1)]))
                        piece = piece[m.end(1):]
                    cur.insertText(piece, self.fmt(t))

        def at_end(self):
            sb = self.out.verticalScrollBar()
            return sb.value() >= sb.maximum() - 2

        def scroll_end(self):
            sb = self.out.verticalScrollBar()
            sb.setValue(sb.maximum())

        def render_job(self):
            self.out.clear()
            self.cr = False
            j = self.job
            if j:
                self.out.setUpdatesEnabled(False)
                for text, tag in j.chunks:
                    self.write(text, tag)
                self.out.setUpdatesEnabled(True)
                self.scroll_end()

        def poll(self):
            while True:
                try:
                    done, r = self.tasks.get_nowait()
                except queue.Empty:
                    break
                done(r)
            dirty = set()
            try:
                for _ in range(400):
                    job, kind, val, tag = self.runner.q.get_nowait()
                    if kind == "text":
                        job.chunks.append((val, tag))
                        job.size += len(val)
                        if job.size > 2_000_000:             # keep the last ~2 MB
                            while job.size > 1_500_000 and len(job.chunks) > 1:
                                job.size -= len(job.chunks.pop(0)[0])
                        if job is self.job:
                            end = self.at_end()
                            self.write(val, tag)
                            if end:
                                self.scroll_end()
                    elif kind == "status":
                        job.status = "stopping" if job.stopping else val
                        dirty.add(job)
                    elif kind == "done":
                        job.status, job.rc, job.t1 = "done", val, time.time()
                        end = "finished" if val == 0 else ("stopped" if job.stopping else f"exit code {val}")
                        job.chunks.append((f"\n── {end} after {job.elapsed()} ──\n", "good" if val == 0 else "warn"))
                        if job is self.job:
                            self.write(*job.chunks[-1])
                            self.scroll_end()
                        dirty.add(job)
            except queue.Empty:
                pass
            now = time.time()
            if dirty or (any(j.status != "done" for j in self.jobs) and now - self.tick > 0.5):
                self.tick = now
                self.refresh_all()

        # ------------------------------------------------ closing
        def closeEvent(self, e):
            live = [j for j in self.jobs if j.status in ("starting", "running", "stopping")]
            if live:
                r = QMessageBox.question(self, "AKAYUKI", f"{len(live)} tool(s) still running. Stop them "
                                                          "(like Ctrl+C), let them finish saving / training / "
                                                          "the report, and close?")
                if r != QMessageBox.StandardButton.Yes:
                    e.ignore()
                    return
                self.setEnabled(False)            # no new jobs while the old ones finish
                finish_jobs(live, QApplication.processEvents, lambda: QMessageBox.question(
                    self, "AKAYUKI", "Still finishing (saving, training or writing the report). Keep waiting?\n"
                                     "No = force stop now (that work is lost).") == QMessageBox.StandardButton.Yes)
            self.poll_timer.stop()
            self.motion_timer.stop()
            self.bg.timer.stop()
            e.accept()

    class _EnvIndex:
        """index <-> env name for the Python segmented control"""

        def __init__(self, card):
            self.card = card

        def get(self):
            return self.card.envs.index(self.card.env_var.get())

        def set(self, i):
            self.card.env_var.set(self.card.envs[i])

    w = Launcher()
    run_ui.window = w                     # for tests
    if base.WIN:
        import akayuki_winlook as winlook
        if framed:
            winlook.dark_title_bar(w)
        if glass and not winlook.blur_behind(w):
            print("Glass isn't available on this Windows: plain background")
    if shot:
        spec, wait = "", 1.8
        if ":" in shot and not re.match(r"^[A-Za-z]:[\\/]", shot):
            spec, shot = shot.split(":", 1)
        parts = spec.split("/") if spec else []
        if parts:
            QTimer.singleShot(300, lambda: w.set_group(parts[0]))
        if len(parts) > 1:
            card = next(c for c in ALL_CARDS if c.key == parts[1])
            if len(parts) > 2 and parts[2] == "sheet":
                QTimer.singleShot(600, lambda: w.open_sheet(card))
            else:
                QTimer.singleShot(600, lambda: w.open_card(card) if card.action else w.run_card(card))
                wait = float(parts[2]) if len(parts) > 2 else 8

        def grab():
            w.grab().save(shot)
            w.close()
        QTimer.singleShot(int(wait * 1000), grab)
    if os.environ.get("AKAYUKI_QT_NOSHOW") != "1":
        fade_in = motion and not shot and app.platformName() not in ("offscreen", "minimal")
        if fade_in:
            w.setWindowOpacity(0.0)
        w.show()
        if fade_in:
            animate(w, "windowOpacity", 0.0, 1.0, 260)
    if os.environ.get("AKAYUKI_QT_NOEXEC") == "1":
        return w
    return app.exec()


# ------------------------------------------------------------------ start-up
def have_pyside():
    try:
        import PySide6.QtWidgets  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    a = sys.argv[1:]
    if a[:1] == ["--list"]:
        base.cli_list()
        return 0
    if a[:1] == ["--smoke"]:
        return base.cli_smoke()
    if a[:1] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    main_dir = main_checkout()
    if "--here" in a:
        a.remove("--here")
    elif main_dir is not None and (main_dir / "akayuki_qt.py").exists():
        # a worktree copy has no models/ or data/ (they're not in git): open the main folder's launcher
        py = pathlib.Path(env_python("live")[0])
        if pathlib.Path(sys.executable).name.lower().startswith("pythonw") and py.with_name("pythonw.exe").exists():
            py = py.with_name("pythonw.exe")
        print(f"This is a worktree copy ({ROOT}); its tools would find no models or data.\n"
              f"Opening the launcher in the main project folder instead: {main_dir}\n"
              f"  (add --here to keep this copy)")
        return subprocess.call([str(py), str(main_dir / "akayuki_qt.py")] + a, cwd=str(main_dir))
    if a[:1] == ["--classic"]:
        base.run_ui()
        return 0
    if not have_pyside():
        py, found = env_python("live")
        if found and pathlib.Path(py).resolve() != pathlib.Path(sys.executable).resolve() \
                and os.environ.get("AKAYUKI_QT_RELAUNCHED") != "1":
            if pathlib.Path(sys.executable).name.lower().startswith("pythonw"):
                py = str(pathlib.Path(py).with_name("pythonw.exe"))
            print(f"PySide6 isn't in {sys.executable}: starting the launcher in .venv-live")
            return subprocess.call([py, str(pathlib.Path(__file__).resolve())] + a,
                                   env=dict(os.environ, AKAYUKI_QT_RELAUNCHED="1"))
        print("PySide6 isn't installed here: opening the classic launcher.\n"
              "  To get the new one: .venv-live\\Scripts\\python -m pip install PySide6_Essentials==6.12.1")
        base.run_ui()
        return 0
    snow = "--no-snow" not in a
    motion = "--no-motion" not in a and os.environ.get("AKAYUKI_QT_NOMOTION") != "1"
    online = "--offline" not in a and os.environ.get("AKAYUKI_OFFLINE") != "1"
    shot = a[a.index("--shot") + 1] if "--shot" in a and a.index("--shot") + 1 < len(a) else None
    return run_ui(shot=shot, snow=snow, motion=motion, online=online) or 0


if __name__ == "__main__":
    sys.exit(main())
