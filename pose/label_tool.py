#!/usr/bin/env python3
"""Guided labeller for the fighter pose dataset (Prompt 3). Env: .venv-live or .venv-lab (PySide6).

A simpler replacement for X-AnyLabeling for this one job: one fighter at a time, keyboard-driven,
the next step always shown in big text at the top. Reads and writes the same LabelMe /
X-AnyLabeling JSON next to each image, so pose/build_dataset.py, pose/prelabel.py and
X-AnyLabeling (pose/label.bat, the fallback) keep working on the same files.

    pose\\label_tool.bat                           data\\pose\\frames
    pose\\label_tool.bat data\\pose_trial\\frames
    python pose/label_tool.py [frames_dir] [--start NAME]

Per fighter: drag a box (body + head, not the blade) -> class key 1-7 / T / L -> click the points
in order (head, chest, hips, left_hand, right_hand, hilt, tip). F1 shows all keys. Enter marks
the frame done (top-level "checked": true, which common.reviewed() accepts) and opens the next.
Files are only written when you changed something, or by Enter on a frame not done yet.
"""
import argparse
import copy
import json
import math
import os
import pathlib
import re
import shutil
import signal
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap  # noqa: E402
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow,  # noqa: E402
                               QVBoxLayout, QWidget)

OWN = 99                                   # your own fighter (prelabel.py uses 99 for your blade)
TANTO_KPTS = ("hilt", "tip")
CLASS_KEYS = {Qt.Key_1: 0, Qt.Key_2: 1, Qt.Key_3: 2, Qt.Key_4: 3, Qt.Key_5: 4, Qt.Key_6: 5,
              Qt.Key_7: 6, Qt.Key_T: 7, Qt.Key_L: 8}
KEY_NAME = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6", 6: "7", 7: "T", 8: "L"}
KPT_SHORT = {"head": "head", "chest": "chest", "hips": "hips", "left_hand": "L hand",
             "right_hand": "R hand", "hilt": "hilt", "tip": "tip"}
KPT_PROMPT = {"head": "HEAD (centre of the head)",
              "chest": "CHEST (centre of the torso, between the shoulders)",
              "hips": "HIPS (centre of the pelvis)",
              "left_hand": "LEFT HAND (the character's own left)",
              "right_hand": "RIGHT HAND (the character's own right)",
              "hilt": "HILT (where the blade meets the guard)",
              "tip": "TIP (end of the steel, not the trail)"}
PALETTE = [QColor(255, 99, 71), QColor(80, 160, 255), QColor(255, 210, 0), QColor(200, 110, 255),
           QColor(0, 220, 220), QColor(255, 150, 40), QColor(255, 120, 200), QColor(170, 230, 90)]
OWN_COLOR = QColor(40, 230, 100)

HELP = """<h3 style='margin:2px'>Keys</h3><table cellspacing=3>
<tr><td colspan=2><b>Fighter</b></td></tr>
<tr><td>drag</td><td>box around the whole body + head, NOT the blade</td></tr>
<tr><td>1 - 7</td><td>katana, katana_dual, katana_iai, tachi, tachi_onehand, tanto, unknown</td></tr>
<tr><td>T / L</td><td>thrown_tanto / landed_tanto (only hilt + tip)</td></tr>
<tr><td>M</td><td>this is me (group 99) / not me</td></tr>
<tr><td>G</td><td>right after drawing: attach the box to another group (a pre-labelled blade)</td></tr>
<tr><td>N</td><td>next fighter (goes to a blade that still needs a box first)</td></tr>
<tr><td colspan=2><b>Points</b></td></tr>
<tr><td>click</td><td>place the point asked for (Shift+click = hidden)</td></tr>
<tr><td>H</td><td>hidden: the next click places it as hidden (or marks the shown one hidden)</td></tr>
<tr><td>S / Enter</td><td>keep the pre-labelled point / skip a point you can't place</td></tr>
<tr><td>Backspace</td><td>undo the last step</td></tr>
<tr><td>Esc</td><td>stop this fighter</td></tr>
<tr><td colspan=2><b>Edit</b></td></tr>
<tr><td>click / drag</td><td>select, move a point, resize a box by its edge or corner</td></tr>
<tr><td>Ctrl+drag</td><td>move a whole box</td></tr>
<tr><td>1-7/T/L</td><td>on a selected fighter: set its class and walk its points</td></tr>
<tr><td>Delete</td><td>remove the selected shape (Shift+Delete: the whole fighter)</td></tr>
<tr><td>Ctrl+Z</td><td>undo</td></tr>
<tr><td colspan=2><b>Frame</b></td></tr>
<tr><td>Enter</td><td>frame done (saves, marks it checked) and next frame</td></tr>
<tr><td>PgDn / PgUp</td><td>next / previous frame (saves changes, doesn't mark done)</td></tr>
<tr><td>J</td><td>jump to the next frame that still needs you</td></tr>
<tr><td>A</td><td>show / hide frames that are properly labelled (hidden by default)</td></tr>
<tr><td>X X</td><td>not gameplay: move the frame to frames_skipped</td></tr>
<tr><td>Ctrl+S</td><td>save now</td></tr>
<tr><td colspan=2><b>View</b></td></tr>
<tr><td>wheel</td><td>zoom at the cursor; right or middle drag = pan; F = fit</td></tr>
<tr><td>V</td><td>magnifier on / off</td></tr>
<tr><td>F1 / Esc</td><td>close this help</td></tr></table>"""


def canon(shapes):
    return json.dumps(shapes, sort_keys=True)


def rect_of(s):
    xs = [q[0] for q in s["points"]]
    ys = [q[1] for q in s["points"]]
    return min(xs), min(ys), max(xs), max(ys)


def set_rect(s, x0, y0, x1, y1):
    """2 points (LabelMe, prelabel.py) stay 2 points; 4 corners (X-AnyLabeling) stay 4 corners"""
    x0, x1 = sorted((round(float(x0), 1), round(float(x1), 1)))
    y0, y1 = sorted((round(float(y0), 1), round(float(y1), 1)))
    if len(s.get("points", [])) == 4:
        s["points"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    else:
        s["points"] = [[x0, y0], [x1, y1]]


def new_point(label, x, y, gid, hidden):
    return {"label": label, "points": [[round(float(x), 1), round(float(y), 1)]], "group_id": gid,
            "shape_type": "point", "description": "", "difficult": bool(hidden), "flags": {}}


def new_rect(label, x0, y0, x1, y1, gid):
    s = {"label": label, "points": [], "group_id": gid, "shape_type": "rectangle",
         "description": "", "difficult": False, "flags": {}}
    set_rect(s, x0, y0, x1, y1)
    return s


def short_class(label):
    return label[len("fighter_"):] if label.startswith("fighter_") else label


def gname(gid):
    return "me (99)" if gid == OWN else ("no group" if gid is None else f"g{gid}")


def group_color(gid):
    if gid == OWN:
        return OWN_COLOR
    if not isinstance(gid, int):
        return QColor(170, 170, 170)
    return PALETTE[(gid - 1) % len(PALETTE)]


def kpts_for(label):
    return TANTO_KPTS if label in (C.CLASSES[7], C.CLASSES[8]) else C.KPTS


PRELABEL_SRC = ("BladeNet", "pose model", "claude", "labels.json")   # descriptions prelabel.py / pre-fills write


def group_shapes(shapes):
    """gid -> {'box': index or None, 'boxes': n, 'pts': {label: index}, 'dup': [labels]}"""
    g = {}
    for i, s in enumerate(shapes):
        d = g.setdefault(s.get("group_id"), {"box": None, "boxes": 0, "pts": {}, "dup": []})
        if s.get("shape_type") == "rectangle":
            d["boxes"] += 1
            if d["box"] is None:
                d["box"] = i
        elif s.get("shape_type") == "point":
            if s.get("label") in d["pts"]:
                d["dup"].append(s.get("label"))
            d["pts"].setdefault(s.get("label"), i)
    return g


def frame_issues(shapes, done, w=None, h=None):
    """What in a frame still needs you -> (errors, todo), lists of (weight, text).
    errors: wrong whatever its state (a done frame with errors is not properly labelled);
    todo: work left on a frame that isn't done yet (pre-labels to check, points to place)."""
    errors, todo = [], []
    for gid, d in group_shapes(shapes).items():
        name = gname(gid)
        if gid is None:
            errors.append((5, "shapes without a group id"))
            continue
        if d["boxes"] > 1:
            errors.append((5, f"{name}: {d['boxes']} boxes in one group"))
        if d["dup"]:
            errors.append((4, f"{name}: two {', '.join(sorted(set(d['dup'])))} points"))
        bad = sorted({shapes[i].get("label") for i in d["pts"].values()} - set(C.KPTS), key=str)
        if bad:
            errors.append((4, f"{name}: unknown point {', '.join(map(str, bad))}"))
        if d["box"] is None:
            if d["pts"]:
                what = "blade" if set(d["pts"]) <= {"hilt", "tip"} else "points"
                (errors if done else todo).append(
                    (4 if done else 2, f"{name}: {what} without a box" + (" (left out of the dataset)" if done else "")))
            continue
        b = shapes[d["box"]]
        label = b.get("label")
        if label not in C.CLASSES:
            errors.append((5, f"{name}: unknown box label {label}"))
            continue
        x0, y0, x1, y1 = rect_of(b)
        if x1 - x0 < 2 or y1 - y0 < 2:
            errors.append((4, f"{name}: box has no size"))
        if w and h and (x0 < -1 or y0 < -1 or x1 > w + 1 or y1 > h + 1):
            errors.append((3, f"{name}: box outside the image"))
        want = kpts_for(label)
        if want == TANTO_KPTS and set(d["pts"]) & set(C.KPTS[:5]):
            errors.append((3, f"{name}: {label} has body points"))
        if done:
            continue
        missing = [k for k in want if k not in d["pts"]]
        pre = all((shapes[i].get("description") or "").startswith(PRELABEL_SRC)
                  for i in [d["box"]] + list(d["pts"].values()))
        txt = f"{name} {short_class(label)}: " + (f"{len(want) - len(missing)} of {len(want)} points"
                                                   if missing else "all points there")
        if pre:
            txt += ", pre-label to check"
        if label == C.CLASSES[6] and pre:
            txt += ", blade type not set"
        todo.append((3 + len(missing), txt))
    if not done:
        for s in shapes:
            m = re.match(r"BladeNet (0\.\d+)", s.get("description") or "")
            if m and s.get("label") == "hilt" and float(m.group(1)) < 0.7:
                todo.append((1, f"{gname(s.get('group_id'))}: unsure BladeNet blade ({m.group(1)}), check it"))
        if not shapes:
            todo.append((0.5, "nothing pre-labelled: any fighters?"))
    return errors, todo


def save_json_durable(path, obj):
    """common.save_json (tmp + os.replace), plus the data is on disk before the rename. A freeze or
    power cut right after a save otherwise can leave a file of zero bytes (seen 7 Dec 2026)."""
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Frame:
    """one image and its LabelMe JSON; every key of the file is kept, only 'shapes' is edited"""

    def __init__(self, img_path):
        self.img = pathlib.Path(img_path)
        self.json = self.img.with_suffix(".json")
        self.doc, self.error = None, None
        if self.json.exists():
            try:
                self.doc = json.loads(self.json.read_text(encoding="utf-8"))
            except Exception as e:                   # never overwrite a file we couldn't read
                self.error = f"{self.json.name} can't be read ({e}): fix it by hand, nothing is saved"
        self.shapes = copy.deepcopy((self.doc or {}).get("shapes", []))
        self.orig = canon(self.shapes)

    def dirty(self):
        return canon(self.shapes) != self.orig

    def save(self, w, h, checked=False):
        if self.error:
            return False
        if self.doc is None:                         # an image without pre-labels
            doc = {"version": "5.4.1", "flags": {}, "shapes": [], "imagePath": self.img.name,
                   "imageData": None, "imageHeight": h, "imageWidth": w}
        else:
            doc = dict(self.doc)
        doc["shapes"] = copy.deepcopy(self.shapes)
        doc.setdefault("imagePath", self.img.name)
        doc.setdefault("imageData", None)
        if not doc.get("imageHeight") or not doc.get("imageWidth"):
            doc["imageHeight"], doc["imageWidth"] = h, w
        if checked:
            doc["checked"] = True
        save_json_durable(self.json, doc)            # tmp file + fsync + os.replace
        self.doc = doc
        self.orig = canon(self.shapes)
        return True


class Canvas(QWidget):
    """the image with zoom / pan, the shapes, a magnifier around the cursor and the help overlay"""

    def __init__(self, lab):
        super().__init__()
        self.lab = lab
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(480, 320)
        self.pix = None
        self.s, self.off = 1.0, QPointF(0, 0)
        self.fitted = True
        self._small = None
        self.cursor = None
        self.pan = None
        self.mag = True
        self.help = QLabel(self)
        self.help.setTextFormat(Qt.RichText)
        self.help.setText(HELP)
        self.help.setStyleSheet("QLabel{background:rgba(10,10,10,225);color:#eee;padding:12px;"
                                "border:1px solid #888;font-size:13px}")
        self.help.adjustSize()
        self.help.hide()

    # view
    def set_image(self, qimg):
        self.pix = QPixmap.fromImage(qimg) if qimg is not None else None
        self._small = None
        self.fit()

    def fit(self):
        self.fitted = True
        self._small = None
        if self.pix is None or self.width() < 2:
            self.update()
            return
        iw, ih = self.pix.width(), self.pix.height()
        self.s = max(min(self.width() / iw, self.height() / ih), 0.01)
        self.off = QPointF((self.width() - iw * self.s) / 2, (self.height() - ih * self.s) / 2)
        self.update()

    def resizeEvent(self, e):
        if self.fitted:
            self.fit()
        self.place_help()

    def place_help(self):
        self.help.move(max(0, (self.width() - self.help.width()) // 2),
                       max(0, (self.height() - self.help.height()) // 2))

    def to_img(self, pos):
        return (pos.x() - self.off.x()) / self.s, (pos.y() - self.off.y()) / self.s

    def to_w(self, x, y):
        return QPointF(x * self.s + self.off.x(), y * self.s + self.off.y())

    def wheelEvent(self, e):
        d = e.angleDelta().y()
        if not d or self.pix is None:
            return
        pos = e.position()
        x, y = self.to_img(pos)
        self.s = min(max(self.s * 1.25 ** (d / 120), 0.05), 40.0)
        self.off = QPointF(pos.x() - x * self.s, pos.y() - y * self.s)
        self.fitted = False
        self._small = None
        self.update()

    # mouse / keys go to the labeller (image coordinates)
    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan = (e.position(), QPointF(self.off))
        elif e.button() == Qt.LeftButton and self.pix is not None:
            self.lab.press(*self.to_img(e.position()), e.modifiers())

    def mouseMoveEvent(self, e):
        self.cursor = e.position()
        if self.pan is not None:
            start, off0 = self.pan
            self.off = off0 + (e.position() - start)
            self.fitted = False
            self.update()
            return
        if self.pix is not None:
            self.lab.move(*self.to_img(e.position()))
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan = None
        elif e.button() == Qt.LeftButton and self.pix is not None:
            self.lab.release(*self.to_img(e.position()))

    def leaveEvent(self, e):
        self.cursor = None
        self.update()

    def keyPressEvent(self, e):
        self.lab.handle_key(e)

    # drawing
    def blit(self, p, s, off, clip):
        """draw the part of the image that falls in the widget rectangle clip, at scale s"""
        x0 = max(0.0, (clip.left() - off.x()) / s)
        y0 = max(0.0, (clip.top() - off.y()) / s)
        x1 = min(float(self.pix.width()), (clip.right() + 1 - off.x()) / s)
        y1 = min(float(self.pix.height()), (clip.bottom() + 1 - off.y()) / s)
        if x1 > x0 and y1 > y0:
            p.drawPixmap(QRectF(x0 * s + off.x(), y0 * s + off.y(), (x1 - x0) * s, (y1 - y0) * s),
                         self.pix, QRectF(x0, y0, x1 - x0, y1 - y0))

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(22, 22, 22))
        if self.pix is None:
            p.setPen(QColor(230, 230, 230))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.lab.empty_text())
            return
        if self.s < 1.0:                              # smooth, cached downscale
            if self._small is None or self._small[0] != self.s:
                self._small = (self.s, self.pix.scaled(max(1, round(self.pix.width() * self.s)),
                                                       max(1, round(self.pix.height() * self.s)),
                                                       Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
            p.drawPixmap(self.off, self._small[1])
        else:                                         # zoomed in: only the visible part, sharp pixels
            self.blit(p, self.s, self.off, QRectF(self.rect()))
        p.setRenderHint(QPainter.Antialiasing)
        self.lab.draw_shapes(p, self.to_w)
        if self.mag and self.cursor is not None:
            self.draw_mag(p)

    def draw_mag(self, p):
        R, margin = 260, 10
        ms = max(self.s * 3.0, 1.5)
        rect = QRectF(self.width() - R - margin, margin, R, R)
        if rect.adjusted(-30, -30, 30, 30).contains(self.cursor):
            rect.moveLeft(margin)
        cx, cy = self.to_img(self.cursor)
        off = QPointF(rect.center().x() - cx * ms, rect.center().y() - cy * ms)
        p.save()
        p.setClipRect(rect)
        p.fillRect(rect, QColor(0, 0, 0))
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.blit(p, ms, off, rect)
        self.lab.draw_shapes(p, lambda x, y: QPointF(x * ms + off.x(), y * ms + off.y()))
        c = rect.center()
        p.setPen(QPen(QColor(255, 255, 255, 160), 1))
        p.drawLine(QPointF(c.x() - 12, c.y()), QPointF(c.x() - 4, c.y()))
        p.drawLine(QPointF(c.x() + 4, c.y()), QPointF(c.x() + 12, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - 12), QPointF(c.x(), c.y() - 4))
        p.drawLine(QPointF(c.x(), c.y() + 4), QPointF(c.x(), c.y() + 12))
        p.restore()
        p.setPen(QPen(QColor(220, 220, 220), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)


class Labeller(QMainWindow):
    def __init__(self, fdir, start=None, show_all=False, order="attention"):
        super().__init__()
        self.fdir = pathlib.Path(fdir).resolve()
        self.root = self.fdir.parent
        self.state = {}
        sp = self.root / "prelabel.json"              # read only: prelabel.py owns it
        if sp.exists():
            try:
                self.state = json.loads(sp.read_text(encoding="utf-8")).get("frames", {})
            except Exception:
                self.state = {}
        self.all_names = sorted(p.name for p in self.fdir.glob("*.jpg"))
        self.done = {n: self.is_done(n) for n in self.all_names}
        self.info = {n: self.assess(n) for n in self.all_names}
        self.show_all, self.order = show_all, order
        self.names = []
        self.build_list()

        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        self.prompt.setStyleSheet("QLabel{font-size:22px;font-weight:bold;color:#fff;"
                                  "background:#203048;padding:8px 12px}")
        self.sub = QLabel()
        self.sub.setWordWrap(True)
        self.sub.setStyleSheet("QLabel{font-size:14px;color:#dde;background:#203048;padding:0 12px 8px 12px}")
        self.prompt.setFixedHeight(76)                # 2 lines: the image doesn't jump when the text changes
        self.sub.setFixedHeight(46)
        self.status = QLabel()
        self.status.setStyleSheet("QLabel{font-size:13px;color:#ccc;background:#181818;padding:4px 12px}")
        self.side = QLabel()
        self.side.setTextFormat(Qt.RichText)
        self.side.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.side.setWordWrap(True)
        self.side.setFixedWidth(270)
        self.side.setStyleSheet("QLabel{font-size:13px;color:#ddd;background:#181818;padding:8px}")
        self.canvas = Canvas(self)
        mid = QHBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)
        mid.addWidget(self.canvas, 1)
        mid.addWidget(self.side)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.prompt)
        box.addWidget(self.sub)
        box.addLayout(mid, 1)
        box.addWidget(self.status)
        w = QWidget()
        w.setLayout(box)
        w.setStyleSheet("background:#181818")
        self.setCentralWidget(w)
        self.resize(1600, 950)

        self.i, self.fr, self.W, self.H, self.img_ok = -1, None, 1, 1, False
        self.reset_steps()
        if self.names:
            j = None
            if start:
                j = next((k for k, n in enumerate(self.names) if n == start or pathlib.Path(n).stem == start), None)
            if j is None:
                j = next((k for k, n in enumerate(self.names) if self.info[n][0] < 3), 0)
            self.load(j)
        else:
            self.refresh()
        self.canvas.setFocus()

    # ---------- frames
    def is_done(self, name):
        jp = self.fdir / (pathlib.Path(name).stem + ".json")
        if not jp.exists():
            return False
        try:
            return bool(C.reviewed(jp, self.state.get(name)))
        except Exception:
            return False

    def assess(self, name, shapes=None, doc=None):
        """-> (tier, score, reasons). tier 0 = file can't be read, 1 = marked done but has errors,
        2 = not done yet, 3 = properly labelled (done, no errors: hidden unless A / --all)"""
        jp = self.fdir / (pathlib.Path(name).stem + ".json")
        if shapes is None:
            if not jp.exists():
                return 2, 0.5, ["no .json yet: any fighters?"]
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
                shapes = doc.get("shapes", [])
            except Exception:
                return 0, 100, [f"{jp.name} can't be read (zero bytes after a crash?): restore it, "
                                "e.g. git checkout -- that file"]
        doc = doc or {}
        errors, todo = frame_issues(shapes, self.done.get(name, False), doc.get("imageWidth"), doc.get("imageHeight"))
        if self.done.get(name):
            tier = 1 if errors else 3
        else:
            tier = 2
        items = sorted(errors + todo, key=lambda t: -t[0])
        return tier, sum(t[0] for t in errors) * 10 + sum(t[0] for t in todo), [t[1] for t in items]

    def build_list(self, keep=None):
        """the frames to go through: by attention (tier, then most work first) or by name"""
        names = [n for n in self.all_names if self.show_all or self.info[n][0] < 3]
        if self.order == "attention":
            names.sort(key=lambda n: (self.info[n][0], -self.info[n][1], n))
        self.names = names
        if keep is not None:
            self.i = self.names.index(keep) if keep in self.names else min(max(self.i, 0), len(names) - 1)

    def note_saved(self, name):
        self.done[name] = self.is_done(name)
        self.info[name] = self.assess(name)

    def toggle_all(self):
        cur = self.fr.img.name if self.fr is not None else None
        self.autosave()
        self.show_all = not self.show_all
        self.build_list()
        if not self.names:
            self.msg = "every frame is properly labelled: A shows them all"
            return
        j = self.names.index(cur) if cur in self.names else 0
        self.load(j)
        self.msg = ("showing all frames (properly labelled ones last)" if self.show_all
                    else "hiding frames that are properly labelled")

    def reset_steps(self):
        self.step = "idle"            # idle | class | kpts
        self.active = None            # group being labelled (class / kpts)
        self.kp_list, self.kp_i = C.KPTS, 0
        self.hidden_next = False
        self.target = None            # boxless group the next box goes to
        self.sel = None               # selected shape index (idle)
        self.cycle = None             # groups G cycles through after a new box
        self.last_done = None
        self.drag = None
        self.undo_stack = []
        self.msg = ""
        self.x_armed = self.enter_armed = False

    def load(self, j):
        self.i = j
        self.fr = Frame(self.fdir / self.names[j])
        img = QImage(str(self.fr.img))
        self.reset_steps()
        self.img_ok = not img.isNull()
        if not self.img_ok:
            self.msg = f"{self.fr.img.name} can't be opened: X X moves it to frames_skipped"
            self.canvas.set_image(None)
        else:
            self.W, self.H = img.width(), img.height()
            self.canvas.set_image(img)
        if self.fr.error:
            self.msg = self.fr.error
        self.refresh()

    def autosave(self):
        if self.fr is not None and self.fr.dirty() and self.fr.save(self.W, self.H):
            self.note_saved(self.fr.img.name)

    def go(self, j):
        if not self.names:
            return
        if not 0 <= j < len(self.names):
            self.msg = "first frame" if j < 0 else "last frame in the list: J jumps to one that still needs you"
            return
        self.autosave()
        self.load(j)

    def done_next(self):
        if self.fr.error or not self.img_ok:
            self.msg = self.fr.error or f"{self.fr.img.name} can't be opened: X X moves it to frames_skipped"
            return
        nb = [g for g in self.boxless() if g is not None]
        if nb and not self.enter_armed:
            self.enter_armed = True
            self.msg = (f"{', '.join(gname(g) for g in nb)}: blade still needs a box (N goes there). "
                        "Enter again = frame done anyway (those points are left out of the dataset)")
            return
        name = self.fr.img.name
        if self.fr.dirty() or not self.done[name]:
            self.fr.save(self.W, self.H, checked=True)
            self.note_saved(name)
        if self.i + 1 < len(self.names):
            self.load(self.i + 1)
        else:
            self.msg = "frame done. That was the last frame in the list: J jumps to one that still needs you"

    def jump(self):
        n = len(self.names)
        for d in range(1, n + 1):
            j = (self.i + d) % n
            if self.info[self.names[j]][0] < 3:
                if j == self.i:
                    self.msg = "this is the only frame that still needs you"
                    return
                self.autosave()
                self.load(j)
                return
        self.msg = "every frame in the list is properly labelled"

    def skip_frame(self):
        if not self.x_armed:
            self.x_armed = True
            self.msg = "X again = not gameplay: move this frame (.jpg + .json) to frames_skipped"
            return
        dest = self.root / "frames_skipped"
        dest.mkdir(exist_ok=True)
        name = self.fr.img.name
        files = [f for f in (self.fr.img, self.fr.json) if f.exists()]
        if any((dest / f.name).exists() for f in files):
            self.msg = f"{name} is already in {dest}: nothing moved"
            return
        for f in files:
            shutil.move(str(f), str(dest / f.name))
        del self.names[self.i]
        self.all_names.remove(name)
        del self.done[name]
        del self.info[name]
        if self.names:
            self.load(min(self.i, len(self.names) - 1))
        else:
            self.fr = None
            self.canvas.set_image(None)
        self.msg = f"moved {name} to frames_skipped"

    # ---------- shapes
    @property
    def shapes(self):
        return self.fr.shapes if self.fr is not None else []

    def groups(self):
        """gid -> {'box': index or None, 'pts': {label: index}} (ungrouped shapes under None)"""
        return group_shapes(self.shapes)

    def boxless(self):
        return sorted((k for k, d in self.groups().items() if d["box"] is None and d["pts"] and k is not None),
                      key=lambda k: (k == OWN, not isinstance(k, int), k if isinstance(k, int) else 0, str(k)))

    def new_gid(self):
        ids = [s.get("group_id") for s in self.shapes]
        return max([k for k in ids if isinstance(k, int) and k != OWN] + [0]) + 1

    def box_of(self, gid):
        d = self.groups().get(gid)
        return None if d is None else d["box"]

    def pt_index(self, gid, label):
        d = self.groups().get(gid)
        return None if d is None else d["pts"].get(label)

    def sel_group(self):
        if self.sel is None or self.sel >= len(self.shapes):
            return None
        return self.shapes[self.sel].get("group_id")

    def active_group(self):
        return self.active if self.step != "idle" else self.sel_group()

    def clamp(self, x, y, point=False):
        e = 0.5 if point else 0.0
        return min(max(x, 0.0), self.W - e), min(max(y, 0.0), self.H - e)

    # ---------- undo
    def snapshot(self):
        return {"shapes": copy.deepcopy(self.shapes), "step": self.step, "active": self.active,
                "kp_list": self.kp_list, "kp_i": self.kp_i, "hidden_next": self.hidden_next,
                "target": self.target, "cycle": self.cycle, "last_done": self.last_done}

    def push(self):
        self.undo_stack.append(self.snapshot())
        del self.undo_stack[:-300]

    def undo(self):
        if not self.undo_stack:
            self.msg = "nothing to undo"
            return
        sn = self.undo_stack.pop()
        self.fr.shapes[:] = sn.pop("shapes")
        for k, v in sn.items():
            setattr(self, k, v)
        self.sel = None
        self.drag = None
        self.msg = "undone"

    # ---------- hit tests (tolerances in screen pixels)
    def hit_point(self, x, y, only=None):
        tol = 9 / self.canvas.s
        best, bd = None, tol
        for i, s in enumerate(self.shapes):
            if s.get("shape_type") != "point" or (only is not None and i not in only) or not s.get("points"):
                continue
            d = math.hypot(s["points"][0][0] - x, s["points"][0][1] - y)
            if d <= bd:
                best, bd = i, d
        return best

    def rect_indices(self):
        r = [i for i, s in enumerate(self.shapes) if s.get("shape_type") == "rectangle" and s.get("points")]
        return sorted(r, key=lambda i: (lambda a: (a[2] - a[0]) * (a[3] - a[1]))(rect_of(self.shapes[i])))

    def hit_handle(self, x, y, only=None):
        """box edge / corner under the cursor -> (index, x side 0/1/None, y side 0/1/None)"""
        tol = 7 / self.canvas.s
        for i in self.rect_indices():
            if only is not None and i not in only:
                continue
            x0, y0, x1, y1 = rect_of(self.shapes[i])
            sx = 0 if abs(x - x0) <= tol else 1 if abs(x - x1) <= tol else None
            sy = 0 if abs(y - y0) <= tol else 1 if abs(y - y1) <= tol else None
            if (sx is not None or sy is not None) and x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
                return i, sx, sy
        return None

    def inside_box(self, x, y):
        for i in self.rect_indices():
            x0, y0, x1, y1 = rect_of(self.shapes[i])
            if x0 <= x <= x1 and y0 <= y <= y1:
                return i
        return None

    # ---------- mouse
    def press(self, x, y, mods):
        if self.fr is None or self.fr.error:
            return
        self.x_armed = self.enter_armed = False
        shift, ctrl = bool(mods & Qt.ShiftModifier), bool(mods & Qt.ControlModifier)
        x, y = self.clamp(x, y)
        if self.step == "kpts":
            label = self.kp_list[self.kp_i]
            idx = self.pt_index(self.active, label)
            if idx is not None and self.hit_point(x, y, only={idx}) is not None:
                self.push()
                self.drag = ("pt", idx, True)
            else:
                idx = self.place_point(x, y, shift or self.hidden_next)
                self.drag = ("pt", idx, False)          # keep the button down to fine-tune it
        elif self.step == "class":
            h = self.hit_handle(x, y, only={self.box_of(self.active)})
            if h is not None:
                self.push()
                self.drag = ("resize", h[0], h[1], h[2], rect_of(self.shapes[h[0]]))
            else:
                self.msg = "pick the class first: 1-7, T or L (Esc keeps fighter_unknown)"
        else:
            self.last_done = None
            inside = self.inside_box(x, y)
            if ctrl and inside is not None:
                self.push()
                self.sel = inside
                self.drag = ("move", inside, (x, y), rect_of(self.shapes[inside]))
                return
            i = self.hit_point(x, y)
            if i is not None:
                self.sel = i
                gid = self.shapes[i].get("group_id")
                if gid in self.boxless():
                    self.target = gid
                self.push()
                self.drag = ("pt", i, True)
                return
            h = self.hit_handle(x, y)
            if h is not None:
                self.sel = h[0]
                self.push()
                self.drag = ("resize", h[0], h[1], h[2], rect_of(self.shapes[h[0]]))
                return
            self.drag = ("new", (x, y), (x, y), inside)

    def move(self, x, y):
        if self.drag is None:
            return
        kind = self.drag[0]
        if kind == "new":
            self.drag = ("new", self.drag[1], self.clamp(x, y), self.drag[3])
        elif kind == "pt":
            x, y = self.clamp(x, y, point=True)
            self.shapes[self.drag[1]]["points"] = [[round(x, 1), round(y, 1)]]
        elif kind == "resize":
            _, i, sx, sy, (x0, y0, x1, y1) = self.drag
            x, y = self.clamp(x, y)
            if sx == 0:
                x0 = x
            elif sx == 1:
                x1 = x
            if sy == 0:
                y0 = y
            elif sy == 1:
                y1 = y
            set_rect(self.shapes[i], x0, y0, x1, y1)
        elif kind == "move":
            _, i, (sx, sy), (x0, y0, x1, y1) = self.drag
            dx = min(max(x - sx, -x0), self.W - x1)
            dy = min(max(y - sy, -y0), self.H - y1)
            set_rect(self.shapes[i], x0 + dx, y0 + dy, x1 + dx, y1 + dy)

    def release(self, x, y):
        d = self.drag
        if d is None:
            return
        if d[0] != "new":
            self.move(x, y)
        self.drag = None
        if d[0] == "new":
            (ax, ay), (bx, by) = d[1], self.clamp(x, y)
            if abs(bx - ax) * self.canvas.s >= 6 and abs(by - ay) * self.canvas.s >= 6:
                self.finish_box(ax, ay, bx, by)
            else:                                     # a click: select the box under it, or nothing
                self.sel = d[3]
                if d[3] is None:
                    self.target = None
        elif d[0] in ("resize", "move") or (d[0] == "pt" and d[2]):
            if self.undo_stack and canon(self.undo_stack[-1]["shapes"]) == canon(self.shapes):
                self.undo_stack.pop()               # a click without a change
        self.refresh()

    # ---------- steps
    def finish_box(self, ax, ay, bx, by):
        x0, x1 = sorted((ax, bx))
        y0, y1 = sorted((ay, by))
        boxless = self.boxless()
        new = self.new_gid()
        why = ""
        if self.target in boxless:
            gid = self.target
            why = f" (the highlighted blade of {gname(gid)})"
        else:
            gid, best = new, None
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for g in boxless:
                pts = self.groups()[g]["pts"]
                k = pts.get("hilt", pts.get("tip"))
                if k is None:
                    continue
                px, py = self.shapes[k]["points"][0]
                if x0 - mx <= px <= x1 + mx and y0 - my <= py <= y1 + my:
                    dd = abs(px - cx) + abs(py - cy)
                    if best is None or dd < best:
                        gid, best = g, dd
            if gid != new:
                why = f" (the pre-labelled blade inside it, {gname(gid)})"
        self.push()
        self.shapes.append(new_rect(C.CLASSES[6], x0, y0, x1, y1, gid))
        self.cycle = [gid] + [g for g in boxless + [new] if g != gid]
        self.step, self.active, self.target, self.sel = "class", gid, None, None
        self.msg = f"box added to {gname(gid)}{why}"

    def cycle_group(self):
        if self.step != "class" or not self.cycle or len(self.cycle) < 2:
            self.msg = "G works right after drawing a box: it moves the box to another group"
            return
        i = self.box_of(self.active)
        nxt = self.cycle[(self.cycle.index(self.active) + 1) % len(self.cycle)]
        self.push()
        self.shapes[i]["group_id"] = nxt
        self.active = nxt
        self.msg = f"box now in {gname(nxt)}" + (" (new fighter)" if nxt not in self.groups() or
                                                 not self.groups()[nxt]["pts"] else "")

    def set_class(self, ci):
        label = C.CLASSES[ci]
        if self.step in ("class", "kpts"):
            gid = self.active
        elif self.sel_group() is not None or self.sel is not None:
            gid = self.sel_group()
            if gid is None:
                self.msg = "this shape has no group id: delete it and draw the fighter again"
                return
            if self.box_of(gid) is None:
                self.target = gid
                self.msg = f"{gname(gid)} has no box yet: drag a box around the fighter holding this blade"
                return
        else:
            self.msg = "draw a box first"
            return
        self.push()
        self.shapes[self.box_of(gid)]["label"] = label
        kp = kpts_for(label)
        if not (self.step == "kpts" and kp == self.kp_list):
            self.kp_i = 0
        self.step, self.active, self.kp_list, self.sel = "kpts", gid, kp, None
        self.hidden_next = False
        self.last_done = None
        self.msg = f"{gname(gid)} = {label}"

    def place_point(self, x, y, hidden):
        x, y = self.clamp(x, y, point=True)
        label = self.kp_list[self.kp_i]
        self.push()
        idx = self.pt_index(self.active, label)
        if idx is None:
            self.shapes.append(new_point(label, x, y, self.active, hidden))
            idx = len(self.shapes) - 1
        else:
            self.shapes[idx]["points"] = [[round(x, 1), round(y, 1)]]
            self.shapes[idx]["difficult"] = bool(hidden)
        self.advance()
        return idx

    def advance(self):
        self.kp_i += 1
        self.hidden_next = False
        if self.kp_i >= len(self.kp_list):
            self.end_walk(f"{gname(self.active)} done")

    def end_walk(self, msg):
        self.last_done = self.active
        self.step, self.active, self.sel, self.hidden_next = "idle", None, None, False
        self.msg = msg

    def skip(self):
        if self.step != "kpts":
            self.msg = "S skips a point while you place points"
            return
        self.push()
        self.advance()

    def hidden(self):
        if self.step != "kpts":
            self.msg = "H marks a point hidden while you place points"
            return
        idx = self.pt_index(self.active, self.kp_list[self.kp_i])
        if idx is not None:
            self.push()
            self.shapes[idx]["difficult"] = True
            self.advance()
        else:
            self.hidden_next = not self.hidden_next

    def toggle_me(self):
        gid = self.active_group()
        if gid is None:
            self.msg = "select a fighter first (click its box), or press M right after drawing its box"
            return
        G = self.groups()
        if gid == OWN:
            new = self.new_gid()
            self.push()
            for s in self.shapes:
                if s.get("group_id") == OWN:
                    s["group_id"] = new
        else:
            g99 = G.get(OWN)
            if g99 and g99["box"] is not None and G[gid]["box"] is not None:
                self.msg = "me (99) already has a box: select it and press M to make it not-you first"
                return
            self.push()
            mine = {s.get("label") for s in self.shapes if s.get("group_id") == gid}
            self.fr.shapes[:] = [s for s in self.shapes if not (s.get("group_id") == OWN and s.get("label") in mine)]
            for s in self.shapes:
                if s.get("group_id") == gid:
                    s["group_id"] = OWN
            new = OWN
        if self.active == gid:
            self.active = new
        if self.target == gid:
            self.target = None
        self.cycle = None
        self.sel = self.box_of(new) if self.step == "idle" else None
        self.msg = f"{gname(gid)} -> {gname(new)}"

    def next_fighter(self):
        if self.step != "idle":
            self.end_walk("")
        self.sel, self.last_done = None, None
        bl = self.boxless()
        self.target = bl[0] if bl else None
        self.msg = ""

    def delete(self, whole):
        if self.step == "kpts" and not whole:
            idx = self.pt_index(self.active, self.kp_list[self.kp_i])
            if idx is None:
                self.msg = "no point to delete here"
                return
            self.push()
            del self.shapes[idx]
            self.msg = f"{self.kp_list[self.kp_i]} removed: click it again or S to leave it out"
            return
        if self.step == "class":
            self.push()
            del self.shapes[self.box_of(self.active)]
            self.end_walk("box removed")
            self.last_done = None
            return
        if self.step == "kpts":                       # Shift+Delete: the whole fighter
            gid = self.active
            self.push()
            self.end_walk("")
            self.last_done = None
        else:
            if self.sel is None:
                self.msg = "click a shape first"
                return
            gid = self.sel_group()
            self.push()
        if whole and gid is not None:
            self.fr.shapes[:] = [s for s in self.shapes if s.get("group_id") != gid]
            self.msg = f"{gname(gid)} removed"
        else:
            s = self.shapes.pop(self.sel)
            self.msg = f"{s.get('label')} removed"
        self.sel = None

    def escape(self):
        if self.canvas.help.isVisible():
            self.canvas.help.hide()
        elif self.step in ("class", "kpts"):
            self.end_walk(f"stopped {gname(self.active)}")
        else:
            self.sel = self.target = self.last_done = None
            self.hidden_next = False

    # ---------- keys
    def handle_key(self, e):
        k = e.key()
        mods = e.modifiers()
        ctrl, shift = bool(mods & Qt.ControlModifier), bool(mods & Qt.ShiftModifier)
        if e.isAutoRepeat() and k in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_X, Qt.Key_N, Qt.Key_J):
            return
        if k != Qt.Key_X:
            self.x_armed = False
        if k not in (Qt.Key_Return, Qt.Key_Enter):
            self.enter_armed = False
        if self.drag is not None:
            return                                    # finish the drag first
        if k == Qt.Key_Escape and self.canvas.help.isVisible():
            self.canvas.help.hide()
        elif k == Qt.Key_F1:
            self.canvas.help.setVisible(not self.canvas.help.isVisible())
            self.canvas.place_help()
        elif self.fr is None:
            pass
        elif ctrl and k == Qt.Key_Z:
            self.undo()
        elif ctrl and k == Qt.Key_S:
            if self.fr.dirty() and self.fr.save(self.W, self.H):
                self.note_saved(self.fr.img.name)
                self.msg = "saved"
            else:
                self.msg = self.fr.error or "nothing changed"
        elif ctrl:
            pass
        elif k in (Qt.Key_PageDown,):
            self.go(self.i + 1)
        elif k in (Qt.Key_PageUp,):
            self.go(self.i - 1)
        elif k == Qt.Key_J:
            self.jump()
        elif k == Qt.Key_F:
            self.canvas.fit()
        elif k == Qt.Key_V:
            self.canvas.mag = not self.canvas.mag
        elif k == Qt.Key_A:
            self.toggle_all()
        elif k == Qt.Key_X:
            self.skip_frame()
        elif self.fr.error:
            self.msg = self.fr.error
        elif k in (Qt.Key_Return, Qt.Key_Enter):
            if self.step == "kpts":
                self.skip()
            elif self.step == "class":
                self.msg = "pick the class first: 1-7, T or L (Esc keeps fighter_unknown)"
            else:
                self.done_next()
        elif k == Qt.Key_Escape:
            self.escape()
        elif k == Qt.Key_Backspace:
            self.undo()
        elif k in CLASS_KEYS:
            self.set_class(CLASS_KEYS[k])
        elif k == Qt.Key_M:
            self.toggle_me()
        elif k == Qt.Key_G:
            self.cycle_group()
        elif k == Qt.Key_N:
            self.next_fighter()
        elif k == Qt.Key_H:
            self.hidden()
        elif k == Qt.Key_S:
            self.skip()
        elif k == Qt.Key_Delete:
            self.delete(shift)
        else:
            return
        self.refresh()

    def closeEvent(self, e):
        self.autosave()
        super().closeEvent(e)

    # ---------- text
    def empty_text(self):
        if not self.names:
            return f"No .jpg frames in {self.fdir}"
        return self.msg or "This image can't be opened"

    def prompt_text(self):
        cls = "   ".join(f"<b>{KEY_NAME[i]}</b> {short_class(c)}" for i, c in enumerate(C.CLASSES))
        if self.fr is None:
            return "No frames", ""
        if self.step == "class":
            return ("Pick the class:  " + cls,
                    f"The box is {gname(self.active)}.   G = attach it to another group   "
                    "M = this is me   Backspace = undo the box   Esc = keep fighter_unknown")
        if self.step == "kpts":
            label = self.kp_list[self.kp_i]
            idx = self.pt_index(self.active, label)
            what = KPT_PROMPT[label]
            head = f"Click {what}" if not self.hidden_next else f"HIDDEN: click where the {what} would be"
            if idx is not None:
                hid = " (hidden)" if self.shapes[idx].get("difficult") else ""
                head = (f"{label.upper()} is already there{hid} (yellow ring): "
                        "Enter / S = keep it, click = put it here, drag = adjust")
            sub = (f"{gname(self.active)} {short_class(self.shapes[self.box_of(self.active)]['label'])}"
                   f"  ·  point {self.kp_i + 1} / {len(self.kp_list)}   "
                   "H = hidden   S = skip   Backspace = undo   Esc = stop this fighter   Shift+click = hidden")
            return head, sub
        frame_keys = "Enter = frame done → next frame   J = next that needs you   A = show all   X X = not gameplay   F1 = all keys"
        if self.target is not None:
            return (f"Drag a box around the fighter holding the highlighted blade ({gname(self.target)}): "
                    "whole body + head, NOT the blade", "Esc = cancel   " + frame_keys)
        if self.sel is not None and self.sel < len(self.shapes):
            gid = self.sel_group()
            return (f"Selected: {gname(gid)} {self.shapes[self.sel].get('label')}",
                    "drag = move / resize   1-7/T/L = set class and walk its points   M = me   "
                    "Delete = remove   Shift+Delete = whole fighter   Esc = deselect")
        bl = self.boxless()
        if self.last_done is not None:
            nxt = f"N = next fighter ({len(bl)} blade(s) still need a box)" if bl else "N = next fighter"
            return f"{gname(self.last_done)} done.  {nxt}  ·  Enter = frame done → next frame", frame_keys
        if bl:
            return ("Drag a box around a fighter: whole body + head, NOT the blade",
                    f"N = go to a pre-labelled blade that needs a box ({', '.join(gname(g) for g in bl)})   "
                    + frame_keys)
        return "Drag a box around a fighter: whole body + head, NOT the blade", frame_keys

    def side_text(self):
        if self.fr is None:
            return ""
        out = ["<b>Fighters in this frame</b><br>"]
        G = self.groups()
        keys = sorted(G, key=lambda k: (k is None, k == OWN, k if isinstance(k, int) else 0))
        if not keys:
            out.append("<i>none yet</i>")
        for gid in keys:
            d = G[gid]
            col = group_color(gid).name()
            if d["box"] is not None:
                label = self.shapes[d["box"]].get("label", "?")
                head = f"{short_class(label)}"
                want = kpts_for(label)
            else:
                head = "<span style='color:#ff6060'>needs a box</span>" if gid is not None else "no group"
                want = C.KPTS
            marks = []
            for k in want:
                i = d["pts"].get(k)
                if i is None:
                    marks.append(f"<span style='color:#666'>{KPT_SHORT[k]}</span>")
                elif self.shapes[i].get("difficult"):
                    marks.append(f"<i>{KPT_SHORT[k]}</i>°")
                else:
                    marks.append(KPT_SHORT[k])
            act = " ◀" if gid == self.active_group() and gid is not None else ""
            out.append(f"<span style='color:{col}'>■</span> <b>{gname(gid)}</b> {head}{act}<br>"
                       f"&nbsp;&nbsp;&nbsp;<small>{' · '.join(marks)}</small><br>")
        out.append("<br><small>grey = not labelled, ° = hidden</small>")
        tier, _, why = self.assess(self.fr.img.name, self.fr.shapes, self.fr.doc) if not self.fr.error             else self.info.get(self.fr.img.name, (0, 0, [self.fr.error]))
        head = {0: "<span style='color:#ff6060'>File can't be read</span>",
                1: "<span style='color:#ff6060'>Marked done, but needs fixing</span>",
                2: "Still needs you", 3: "<span style='color:#8fd9ae'>Properly labelled</span>"}[tier]
        out.append(f"<br><br><b>{head}</b><br>")
        for t in why[:8]:
            out.append(f"<small>• {t}</small><br>")
        if len(why) > 8:
            out.append(f"<small>… {len(why) - 8} more</small><br>")
        return "".join(out)

    def refresh(self):
        head, sub = self.prompt_text()
        self.prompt.setText(head)
        self.sub.setText(sub)
        n = len(self.names)
        if self.fr is not None:
            name = self.fr.img.name
            total = len(self.all_names)
            proper = sum(1 for v in self.info.values() if v[0] == 3)
            need = total - proper
            flag = "  ·  ✔ done" if self.done.get(name) else ""
            flag += "  ·  unsaved changes" if self.fr.dirty() else ""
            msg = f"   ·   <span style='color:#ffb347'>{self.msg}</span>" if self.msg else ""
            order = "most attention first" if self.order == "attention" else "by name"
            shown = "all frames" if self.show_all else "properly labelled hidden"
            self.status.setText(f"<b>{proper} / {total} properly labelled</b>, {need} need you   ·   "
                                f"{self.i + 1} / {n} in the list ({order}, {shown}; A = toggle)   ·   "
                                f"{name} ({self.W}x{self.H}){flag}{msg}")
            self.setWindowTitle(f"Pose labeller: {name} ({proper} / {total} properly labelled) - {self.fdir}")
        else:
            self.status.setText(f"{n} frames   {self.msg}")
            self.setWindowTitle(f"Pose labeller - {self.fdir}")
        self.side.setText(self.side_text())
        self.canvas.update()

    # ---------- drawing (tw maps image -> widget coordinates)
    def draw_shapes(self, p, tw):
        sh = self.shapes
        G = self.groups()
        act = self.active_group()
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)

        def text(pt, s, col):
            p.setPen(QColor(0, 0, 0))
            p.drawText(pt + QPointF(1, 1), s)
            p.setPen(col)
            p.drawText(pt, s)

        for gid, d in G.items():
            col = group_color(gid)
            if d["box"] is not None:
                s = sh[d["box"]]
                x0, y0, x1, y1 = rect_of(s)
                r = QRectF(tw(x0, y0), tw(x1, y1))
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(col, 3 if gid == act and gid is not None else 2))
                p.drawRect(r)
                text(r.topLeft() + QPointF(2, -5), f"{gname(gid)}  {short_class(s.get('label', ''))}", col)
            if "hilt" in d["pts"] and "tip" in d["pts"]:
                a, b = sh[d["pts"]["hilt"]]["points"][0], sh[d["pts"]["tip"]]["points"][0]
                p.setPen(QPen(col, 2, Qt.DashLine))
                p.drawLine(tw(*a), tw(*b))
            if d["box"] is None and d["pts"] and gid is not None:
                k = d["pts"].get("hilt", next(iter(d["pts"].values())))
                c = tw(*sh[k]["points"][0])
                rad = 26 if gid == self.target else 18
                p.setPen(QPen(QColor(255, 80, 80), 3 if gid == self.target else 2, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(c, rad, rad)
                text(c + QPointF(rad + 2, -rad), f"{gname(gid)}: needs a box", QColor(255, 110, 110))
        for i, s in enumerate(sh):
            if s.get("shape_type") != "point" or not s.get("points"):
                continue
            gid = s.get("group_id")
            col = group_color(gid)
            c = tw(*s["points"][0])
            p.setPen(QPen(QColor(0, 0, 0), 1.5))
            if s.get("difficult"):
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(col, 2.5))
                p.drawEllipse(c, 5, 5)
            else:
                p.setBrush(col)
                p.drawEllipse(c, 4.5, 4.5)
            lab = KPT_SHORT.get(s.get("label"), s.get("label", "?")) + (" (hidden)" if s.get("difficult") else "")
            text(c + QPointF(7, 4), lab, col)
        if self.sel is not None and self.sel < len(sh):
            s = sh[self.sel]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255), 1.5, Qt.DashLine))
            if s.get("shape_type") == "rectangle":
                x0, y0, x1, y1 = rect_of(s)
                p.drawRect(QRectF(tw(x0, y0), tw(x1, y1)).adjusted(-3, -3, 3, 3))
            elif s.get("points"):
                p.drawEllipse(tw(*s["points"][0]), 10, 10)
        if self.step == "kpts":
            idx = self.pt_index(self.active, self.kp_list[self.kp_i])
            if idx is not None:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(255, 230, 0), 2.5))
                p.drawEllipse(tw(*sh[idx]["points"][0]), 13, 13)
        if self.drag is not None and self.drag[0] == "new":
            (ax, ay), (bx, by) = self.drag[1], self.drag[2]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255), 2, Qt.DashLine))
            p.drawRect(QRectF(tw(ax, ay), tw(bx, by)).normalized())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames", nargs="?", default=str(C.DATA / "frames"), help="default: data/pose/frames")
    ap.add_argument("--start", help="open this frame first (name with or without .jpg)")
    ap.add_argument("--all", action="store_true", help="also list frames that are properly labelled")
    ap.add_argument("--by-name", action="store_true", help="go through frames by name, not most attention first")
    a = ap.parse_args(argv)
    fdir = pathlib.Path(a.frames)
    if not fdir.is_dir():
        sys.exit(f"{fdir} does not exist: run pose/sample_frames.py and pose/prelabel.py first")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = Labeller(fdir, a.start, show_all=a.all, order="name" if a.by_name else "attention")
    w.showMaximized()
    # Ctrl+C in a terminal, or Stop in the launcher (akayuki.py; its sitecustomize sends the same
    # interrupt): close the window, which saves a changed frame. The timer lets Python run the
    # handler while Qt's event loop waits.
    signal.signal(signal.SIGINT, lambda *_: w.close())
    tick = QTimer()
    tick.timeout.connect(lambda: None)
    tick.start(250)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
