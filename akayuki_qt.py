#!/usr/bin/env python3
"""
AKAYUKI launcher, PySide6 version ("Sakura snow, quick start"). The classic Tk launcher,
akayuki.py, stays as it is; both run the same cards with the same commands.

    py akayuki_qt.py                  the new launcher (pyw akayuki_qt.py: no console window)
    py akayuki_qt.py --classic        the classic launcher (same as py akayuki.py)
    py akayuki_qt.py --list           print every card and the command it runs
    py akayuki_qt.py --smoke          start every card's tool with --help (no game, no GPU work)
    py akayuki_qt.py --no-snow        no falling snow and petals
    py akayuki_qt.py --here           run this copy even from a git worktree (normally a worktree
                                      copy opens the main project folder's launcher: its models/data)
    py akayuki_qt.py --shot F.png     open the window, save a picture of it to F.png, close
    py akayuki_qt.py --shot [group[/card[/seconds|sheet]]:]F.png
                                      pick a group, then Run a card (or open its options sheet)

The cards, their options, the Python each one runs in, Stop (= Ctrl+C for the tool) and
Force stop all come from akayuki.py, so the two launchers can't drift apart. The launcher
sends no input to the game; it only starts the tools. It binds no F-keys: F7-F10 stay the
coach's and the bot's own hotkeys. If PySide6 isn't in the Python that started this file, it
restarts itself in .venv-live, and opens the classic launcher if that isn't possible either.
"""
import math
import os
import pathlib
import queue
import re
import subprocess
import sys
import time

import akayuki as base
from akayuki import (ALL_CARDS, ANSI, ANSI_RE, ENVS, GROUPS, ROOT, WORD_RE, WORDS, Card, Choice,
                     File, Flag, Job, Number, Runner, open_path)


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
    """akayuki.py's env_python, but a worktree also finds the main project folder's venvs"""
    root = venv_dir(env)
    if root is None:
        return sys.executable, False
    return str(root / ENVS[env][0] / ("Scripts/python.exe" if base.WIN else "bin/python")), True


base.env_python = env_python             # Card.commands and Runner look it up in akayuki's namespace

HERO = ("coach", "label", "health")      # the three big quick-start tiles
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
def run_ui(shot=None, snow=True):
    from PySide6.QtCore import QPointF, QRectF, QRegularExpression, QSize, Qt, QTimer
    from PySide6.QtGui import (QBrush, QColor, QFont, QKeySequence, QLinearGradient, QPainter, QPen,
                               QRegularExpressionValidator, QShortcut, QTextCharFormat, QTextCursor)
    from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QFileDialog, QFrame,
                                   QHBoxLayout, QLabel, QLineEdit, QListWidget,
                                   QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                                   QScrollArea, QSizePolicy, QSplitter, QTabBar, QVBoxLayout, QWidget)
    import random

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("AKAYUKI")

    def font(kind="ui", size=10, weight=None, spacing=None):
        f = QFont()
        f.setFamilies({"ui": ["Segoe UI", "Helvetica", "Arial"],
                       "thin": ["Segoe UI Light", "Segoe UI", "Helvetica"],
                       "semi": ["Segoe UI Semibold", "Segoe UI", "Helvetica"],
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
    app.setStyleSheet(f"""
        QWidget {{ color: {SNOW}; }}
        QToolTip {{ background: #11141b; color: {SNOW}; border: 1px solid #ffffff30; padding: 4px; }}
        QLabel#dim {{ color: {DIM}; }}
        QLabel#faint {{ color: {FAINT}; }}
        QLabel#warnlabel {{ color: {WARN}; }}
        QLabel#path {{ color: {GOLD}; }}
        QLabel#preview {{ color: #b98d99; }}
        QFrame#panel {{ background: rgba(0,0,0,70); border: 1px solid rgba(255,255,255,26); }}
        QFrame#console {{ background: rgba(5,6,10,235); border: 1px solid rgba(255,255,255,26); }}
        QFrame#sheet {{ background: #0e1118; border-left: 1px solid rgba(231,133,159,110); }}
        QFrame#tile {{ border: 1px solid rgba(255,255,255,34);
                       background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 rgba(255,255,255,14), stop:1 rgba(255,255,255,4)); }}
        QFrame#tile:hover {{ border: 1px solid rgba(255,255,255,80); }}
        QFrame#tile[main="true"] {{ border: 1px solid rgba(231,133,159,110);
                       background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 rgba(231,133,159,40), stop:0.6 rgba(195,32,46,20), stop:1 rgba(0,0,0,0)); }}
        QFrame#tile[main="true"]:hover {{ border: 1px solid {SAKURA}; }}
        QPushButton {{ border: 1px solid rgba(255,255,255,85); background: rgba(0,0,0,40); padding: 5px 16px; }}
        QPushButton:hover {{ border-color: {SNOW}; background: rgba(255,255,255,18); }}
        QPushButton:focus {{ outline: none; border-color: {SAKURA}; }}
        QPushButton[kind="run"] {{ background: {BLOOD}; border-color: {BLOOD}; color: white; }}
        QPushButton[kind="run"]:hover {{ background: {BLOOD_HI}; border-color: {BLOOD_HI}; }}
        QPushButton[kind="stop"] {{ background: {BLOOD_D}; border-color: {BLOOD}; color: white; }}
        QPushButton[kind="stop"]:hover {{ background: {BLOOD}; }}
        QPushButton[kind="open"] {{ background: rgba(216,182,106,40); border-color: {GOLD}; }}
        QPushButton[kind="small"] {{ padding: 2px 9px; }}
        QPushButton[kind="tabx"] {{ border: none; background: transparent; color: {FAINT}; padding: 0px 2px; }}
        QPushButton[kind="tabx"]:hover {{ color: {BLOOD_HI}; }}
        QPushButton[kind="flat"] {{ border: none; background: transparent; color: {DIM}; padding: 3px 6px; }}
        QPushButton[kind="flat"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="filter"] {{ border: none; background: transparent; color: {DIM}; padding: 7px 9px 6px 9px;
                                       border-bottom: 1px solid transparent; }}
        QPushButton[kind="filter"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="filter"]:checked {{ color: {SNOW}; border-bottom: 1px solid {SAKURA}; }}
        QPushButton[kind="seg"] {{ border: none; background: rgba(255,255,255,10); color: {DIM}; padding: 2px 10px; }}
        QPushButton[kind="seg"]:hover {{ color: {SNOW}; }}
        QPushButton[kind="seg"]:checked {{ background: {BLOOD}; color: white; }}
        QFrame#seg {{ border: 1px solid rgba(255,255,255,40); }}
        QLineEdit {{ background: rgba(0,0,0,70); border: 1px solid rgba(255,255,255,42); padding: 5px 10px;
                     selection-background-color: {BLOOD}; }}
        QLineEdit:focus {{ border-color: {SAKURA}; }}
        QListWidget {{ background: transparent; border: none; outline: none; }}
        QListWidget::item {{ border: none; padding: 0; }}
        QListWidget::item:hover {{ background: rgba(231,133,159,18); }}
        QListWidget::item:selected {{ background: rgba(231,133,159,40); }}
        QPlainTextEdit {{ background: transparent; border: none; selection-background-color: {BLOOD}; }}
        QTabBar::tab {{ background: rgba(255,255,255,8); color: {DIM}; padding: 5px 10px; margin-right: 2px; border: none; }}
        QTabBar::tab:selected {{ background: rgba(255,255,255,22); color: {SNOW}; border-top: 2px solid {BLOOD}; }}
        QTabBar::tab:hover {{ color: {SNOW}; }}
        QScrollArea {{ background: transparent; border: none; }}
        QWidget#sheetbody {{ background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 0; }}
        QScrollBar::handle {{ background: rgba(255,255,255,40); min-height: 24px; min-width: 24px; }}
        QScrollBar::handle:hover {{ background: rgba(231,133,159,120); }}
        QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
        QSplitter::handle {{ background: transparent; }}
        QMessageBox {{ background: {DUSK_MID}; }}
    """)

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
        b = QPushButton(text)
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
        lab.setStyleSheet(f"color: {color}; border: 1px solid {color}; padding: 0px 5px;")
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
            for f in self.flakes:
                f[1] += f[3]
                f[0] += 0.3 * math.sin(f[1] / 50 + f[5])
                if f[1] > self.region_h:
                    f[1], f[0] = -4, random.uniform(0, w)
            self.update(0, 0, w, self.region_h + 8)

        def paintEvent(self, e):
            p = QPainter(self)
            g = QLinearGradient(0, 0, 0, self.height())
            g.setColorAt(0, QColor(DUSK_TOP))
            g.setColorAt(0.45, QColor(DUSK_MID))
            g.setColorAt(1, QColor(DUSK_BOT))
            p.fillRect(e.rect(), QBrush(g))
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

    # ---------------------------------------------------------------- a quick-start tile
    class Tile(QFrame):
        def __init__(self, card, main, on_open, on_run):
            super().__init__()
            self.card, self.on_open = card, on_open
            g = GROUP_OF[card.key]
            self.kanji = g[2]
            self.setObjectName("tile")
            self.setProperty("main", "true" if main else "false")
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setMinimumHeight(158)
            self.setToolTip("Click for the options. Run uses the options as they are set.")
            lay = QVBoxLayout(self)
            lay.setContentsMargins(18, 14, 18, 14)
            lay.setSpacing(3)
            sub = g[1] + (" · needs game" if "game" in card.needs else "")
            s = label(sub.upper(), "semi", 8, spacing=118)
            s.setStyleSheet(f"color: {SAKURA};")
            lay.addWidget(s)
            lay.addWidget(label(card.title, "thin", 17))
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

        def paintEvent(self, e):
            super().paintEvent(e)
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            c = QColor(SAKURA if self.main else SNOW)
            c.setAlpha(36 if self.main else 16)
            p.setPen(c)
            p.setFont(font("kanji", 66))
            p.drawText(QRectF(0, 0, self.width() - 14, self.height() + 18),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, self.kanji)

    # ---------------------------------------------------------------- one row in "All tools"
    class Row(QWidget):
        def __init__(self, card):
            super().__init__()
            self.card = card
            lay = QHBoxLayout(self)
            lay.setContentsMargins(12, 6, 12, 6)
            lay.setSpacing(8)
            self.dot = label("●", "ui", 8)
            self.dot.setStyleSheet("color: transparent;")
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
            self.resize(1500, 920)
            self.setMinimumSize(1020, 660)

            self.bg = Backdrop()
            self.setCentralWidget(self.bg)
            outer = QVBoxLayout(self.bg)
            outer.setContentsMargins(30, 18, 30, 0)
            outer.setSpacing(14)

            # header: kanji line + thin title, search on the right
            head = QHBoxLayout()
            tb = QVBoxLayout()
            tb.setSpacing(0)
            k = label("赤雪  ·  STEEL BLOSSOMS RED  ·  COACH", "kanji", 10, spacing=112)
            k.setStyleSheet(f"color: {SAKURA};")
            tb.addWidget(k)
            t = label("AKAYUKI", "thin", 27, weight=QFont.Weight.ExtraLight, spacing=150)
            tb.addWidget(t)
            head.addLayout(tb)
            head.addStretch(1)
            sb = QVBoxLayout()
            sb.addStretch(1)
            self.search = QLineEdit()
            self.search.setPlaceholderText('Find a tool…   e.g. "calib", "night", "bench"      Ctrl+K')
            self.search.setClearButtonEnabled(True)
            self.search.setMinimumWidth(360)
            self.search.setFont(font("ui", 9.5))
            self.search.textChanged.connect(self.apply_filter)
            self.search.returnPressed.connect(self.search_enter)
            sb.addWidget(self.search)
            head.addLayout(sb)
            outer.addLayout(head)

            # three quick-start tiles
            hero = QHBoxLayout()
            hero.setSpacing(14)
            for i, key in enumerate(HERO):
                card = next(c for c in ALL_CARDS if c.key == key)
                tile = Tile(card, i == 0, self.open_sheet, self.run_card)
                self.tiles[key] = tile
                hero.addWidget(tile, 13 if i == 0 else 10)
            outer.addLayout(hero)

            # lower: all tools | console
            split = QSplitter(Qt.Orientation.Horizontal)
            split.setHandleWidth(14)
            split.setChildrenCollapsible(False)
            tools = QFrame()
            tools.setObjectName("panel")
            tl = QVBoxLayout(tools)
            tl.setContentsMargins(0, 0, 0, 0)
            tl.setSpacing(0)
            fb = QHBoxLayout()
            fb.setContentsMargins(6, 2, 6, 0)
            fb.setSpacing(0)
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
            self.filters.idClicked.connect(lambda *_: self.apply_filter())
            tl.addLayout(fb)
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
            sbar = QHBoxLayout()
            sbar.setContentsMargins(0, 2, 0, 6)
            sbar.setSpacing(18)
            for env in ("live", "lab"):
                name, ver, what = ENVS[env]
                ok = env_python(env)[1]
                where = "" if not ok or venv_dir(env) == ROOT else " (main project folder)"
                lab = label(f"<span style='color:{GOOD if ok else BAD}'>●</span>&nbsp; {env.upper()} {ver}"
                            f"&nbsp; <span style='color:{FAINT}'>{name}{where}{'' if ok else '  missing: using this Python'}"
                            f" · {what}</span>", "ui", 8.5)
                lab.setTextFormat(Qt.TextFormat.RichText)
                sbar.addWidget(lab)
            sbar.addStretch(1)
            sbar.addWidget(label("F7 HUD  ·  F8 / F9 marks  ·  F10 stop  ·  Stop here = Ctrl+C: it still trains "
                                 "and writes its report", "ui", 8.5, "dim"))
            self.snow_b = button("", "flat", self.toggle_snow, 8.5)
            sbar.addWidget(self.snow_b)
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

            QShortcut(QKeySequence("Ctrl+K"), self, activated=self.focus_search)
            QShortcut(QKeySequence("Ctrl+F"), self, activated=self.focus_search)
            QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.escape)

            self.apply_filter()
            self.refresh_all()
            self.poll_timer = QTimer(self)
            self.poll_timer.timeout.connect(self.poll)
            self.poll_timer.start(60)

        # ------------------------------------------------ layout helpers
        def hero_region(self):
            t = self.tiles.get(HERO[0])
            if t is not None:
                self.bg.region_h = max(200, t.geometry().bottom() + 10)

        def resizeEvent(self, e):
            super().resizeEvent(e)
            QTimer.singleShot(0, self.hero_region)
            self.place_sheet()

        def place_sheet(self):
            if not self.sheet.isVisible():
                return
            w = max(420, min(520, int(self.bg.width() * 0.36)))
            t = self.tiles.get(HERO[0])
            top = max(0, t.geometry().top() - 4) if t is not None else 74
            self.sheet.setGeometry(self.bg.width() - w, top, w, self.bg.height() - top)

        def paint_snow_button(self):
            self.snow_b.setText("❄  snow: on" if self.bg.snow else "❄  snow: off")

        def toggle_snow(self):
            self.bg.set_snow(not self.bg.snow)
            self.paint_snow_button()

        def focus_search(self):
            self.search.setFocus()
            self.search.selectAll()

        def escape(self):
            if self.sheet.isVisible():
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

        def visible_cards(self):
            return [c for c in ALL_CARDS if not self.rows[c.key][0].isHidden()]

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
                else:
                    self.run_card(c)

        # ------------------------------------------------ the options sheet
        def open_sheet(self, card):
            self.sheet_card = card
            g = GROUP_OF[card.key]
            body = QWidget()
            body.setObjectName("sheetbody")
            lay = QVBoxLayout(body)
            lay.setContentsMargins(26, 18, 26, 22)
            lay.setSpacing(8)
            top = QHBoxLayout()
            kj = label(g[2], "kanji", 22)
            kj.setStyleSheet(f"color: {SAKURA};")
            top.addWidget(kj)
            top.addWidget(label(g[1].upper(), "semi", 8, "dim", spacing=118))
            top.addStretch(1)
            top.addWidget(button("✕", "flat", self.close_sheet, 11))
            lay.addLayout(top)
            lay.addWidget(label(card.title, "thin", 20))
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
                lay.addWidget(label("Open Roblox first. F10 ends the session; Stop here does the same.",
                                    "ui", 8.5, "faint", wrap=True))
            lay.addStretch(1)
            self.sheet_scroll.setWidget(body)
            self.sheet.show()
            self.sheet.raise_()
            self.place_sheet()
            self.refresh_all()
            it = self.rows[card.key][0]
            self.list.setCurrentItem(it)

        def close_sheet(self):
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
            self.jobs.append(j)
            self.select_job(j)
            self.runner.start(j)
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
            j = Job(Card("note", "Note", ""), [])
            j.status, j.rc, j.t1 = "done", 0, time.time()
            j.title = "Note"
            j.chunks = [(msg + "\n", "warn")]
            self.jobs.append(j)
            self.select_job(j)
            self.refresh_all()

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
            for key, (it, rw) in self.rows.items():
                c = rw.card
                j = self.running_job(c)
                rw.dot.setStyleSheet(f"color: {self.status_color(j) if j else 'transparent'};")
                rw.state.setText(f"{j.status} {j.elapsed()}" if j else "")
            self.refresh_tiles()
            if self.sheet_run is not None and self.sheet_card is not None:
                try:
                    self.style_run(self.sheet_run, self.running_job(self.sheet_card), "RUN", "run")
                except RuntimeError:
                    self.sheet_run = None
            j = self.job
            if j and j.status in ("starting", "running", "stopping"):
                self.stop_b.setText("Force stop" if j.stopping else "■  Stop")
                self.stop_b.show()
            else:
                self.stop_b.hide()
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
                                                          "(like Ctrl+C) and close?")
                if r != QMessageBox.StandardButton.Yes:
                    e.ignore()
                    return
                for j in live:
                    Runner.stop(j)
                deadline = time.time() + 20
                while any(j.proc and j.proc.poll() is None for j in live) and time.time() < deadline:
                    QApplication.processEvents()
                    time.sleep(0.1)
                for j in live:
                    Runner.stop(j, force=True)
            self.poll_timer.stop()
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
        w.show()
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
    shot = a[a.index("--shot") + 1] if "--shot" in a and a.index("--shot") + 1 < len(a) else None
    return run_ui(shot=shot, snow=snow) or 0


if __name__ == "__main__":
    sys.exit(main())
