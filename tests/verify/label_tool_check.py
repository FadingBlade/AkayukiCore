"""Label tool check (pose/label_tool.py): label frames of a COPY of data/pose_trial end to end with
scripted Qt events (no window on screen, QT_QPA_PLATFORM=offscreen), then check that
  * only the frames you worked on were written, prelabel.json is untouched, and
    common.reviewed() is True for them and False for the untouched ones;
  * build_dataset.py --include-unreviewed builds the same YOLO labels from the tool's JSON as from
    the same shapes in X-AnyLabeling's format (4-corner rectangles, extra keys, version 4.3.4).
Runs without the game, on .venv-live (3.13) or .venv-lab (3.15). data/pose_trial is only read.

    .venv-live\\Scripts\\python tests\\verify\\label_tool_check.py [scratch_dir]
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pose"))
import common as C  # noqa: E402
import label_tool as LT  # noqa: E402

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

SRC = ROOT / "data" / "pose_trial"


def key(w, k, mods=Qt.NoModifier):
    QApplication.sendEvent(w.canvas, QKeyEvent(QEvent.KeyPress, k, mods))


def mouse(w, typ, x, y, mods=Qt.NoModifier):
    pos = w.canvas.to_w(x, y)
    btn = Qt.NoButton if typ == QEvent.MouseMove else Qt.LeftButton
    btns = Qt.LeftButton if typ != QEvent.MouseButtonRelease else Qt.NoButton
    QApplication.sendEvent(w.canvas, QMouseEvent(typ, pos, w.canvas.mapToGlobal(pos), btn, btns, mods))


def click(w, x, y, mods=Qt.NoModifier):
    mouse(w, QEvent.MouseButtonPress, x, y, mods)
    mouse(w, QEvent.MouseButtonRelease, x, y, mods)


def drag(w, a, b, mods=Qt.NoModifier):
    mouse(w, QEvent.MouseButtonPress, *a, mods)
    mouse(w, QEvent.MouseMove, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, mods)
    mouse(w, QEvent.MouseMove, *b, mods)
    mouse(w, QEvent.MouseButtonRelease, *b, mods)


def by(shapes, gid, label):
    m = [s for s in shapes if s.get("group_id") == gid and s.get("label") == label]
    assert len(m) == 1, (gid, label, m)
    return m[0]


def close(a, b):
    return all(abs(p - q) < 0.11 for p, q in zip(a, b))


def to_xal(root):
    """rewrite every .json the way X-AnyLabeling 4.3.4 saves it (same shapes, same coordinates)"""
    for jp in (root / "frames").glob("*.json"):
        d = json.loads(jp.read_text(encoding="utf-8"))
        d["version"] = "4.3.4"
        d.setdefault("checked", False)
        for s in d["shapes"]:
            if s["shape_type"] == "rectangle" and len(s["points"]) == 2:
                (x0, y0), (x1, y1) = s["points"]
                s["points"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            s.setdefault("score", None)
            s.setdefault("attributes", {})
            s.setdefault("kie_linking", [])
        jp.write_text(json.dumps(d, indent=2), encoding="utf-8")


def build(root, out, unreviewed=True):
    cmd = [sys.executable, str(ROOT / "pose" / "build_dataset.py"), str(root), "--out", str(out)]
    if unreviewed:
        cmd.append("--include-unreviewed")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout, json.loads((out / "build.json").read_text(encoding="utf-8"))


def main():
    scratch = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(tempfile.mkdtemp(prefix="label_tool_"))
    A = scratch / "A"
    if A.exists():
        shutil.rmtree(A)
    (A / "frames").mkdir(parents=True)
    for f in (SRC / "frames").iterdir():
        shutil.copy2(f, A / "frames" / f.name)          # copy2 keeps the time stamps
    for f in ("prelabel.json", "sample.json"):
        shutil.copy2(SRC / f, A / f)
    state = json.loads((A / "prelabel.json").read_text(encoding="utf-8"))["frames"]
    pre_bytes = (A / "prelabel.json").read_bytes()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (A / "frames").glob("*.json")}
    assert not any(C.reviewed(A / "frames" / n, state.get(n[:-5] + ".jpg")) for n in before), "copy is already reviewed"

    app = QApplication.instance() or QApplication([])
    w = LT.Labeller(A / "frames", show_all=True, order="name")
    w.resize(1600, 950)
    w.show()
    app.processEvents()
    names = list(w.names)
    assert w.fr.img.name == names[0] == "bf_live_20261125_200715_8.jpg", w.fr.img.name

    # ---- frame 0: your own fighter (blade pre-labelled in group 99) + one more fighter
    key(w, Qt.Key_N)
    assert w.target == 99, w.target
    drag(w, (250, 230), (420, 515))
    assert (w.step, w.active) == ("class", 99), (w.step, w.active)
    key(w, Qt.Key_5)
    assert w.step == "kpts" and w.kp_list[w.kp_i] == "head"
    click(w, 330, 250)
    click(w, 335, 300)
    click(w, 338, 370)
    key(w, Qt.Key_H)
    click(w, 300, 395)                                   # left_hand, hidden
    key(w, Qt.Key_S)                                     # right_hand: skipped
    assert w.kp_list[w.kp_i] == "hilt" and w.pt_index(99, "hilt") is not None
    key(w, Qt.Key_Return)                                # keep the pre-labelled hilt
    drag(w, (162.6, 463.4), (170, 460))                  # move the pre-labelled tip
    assert w.kp_list[w.kp_i] == "tip"
    key(w, Qt.Key_S)
    assert w.step == "idle" and w.last_done == 99
    key(w, Qt.Key_N)
    assert w.target is None
    drag(w, (600, 200), (680, 400))
    assert w.active == 1
    key(w, Qt.Key_7)
    click(w, 640, 215)
    key(w, Qt.Key_Backspace)                             # undo that head
    assert w.kp_list[w.kp_i] == "head" and w.pt_index(1, "head") is None
    click(w, 641, 216)
    key(w, Qt.Key_Escape)
    drag(w, (700, 100), (760, 200))                      # a box, then Ctrl+Z
    assert w.active == 2
    key(w, Qt.Key_Z, Qt.ControlModifier)
    assert w.step == "idle" and w.box_of(2) is None
    drag(w, (700, 100), (760, 200))                      # a box, keep it, select it, Delete
    key(w, Qt.Key_Escape)
    click(w, 730, 150)
    assert w.sel is not None and w.sel_group() == 2
    key(w, Qt.Key_Delete)
    assert 2 not in w.groups()
    key(w, Qt.Key_Return)                                # frame done -> next

    d0 = json.loads((A / "frames" / "bf_live_20261125_200715_8.json").read_text(encoding="utf-8"))
    sh = d0["shapes"]
    assert d0["checked"] is True and d0["version"] == "5.4.1" and d0["imageData"] is None
    assert (d0["imageWidth"], d0["imageHeight"], d0["imagePath"]) == (960, 518, "bf_live_20261125_200715_8.jpg")
    r = by(sh, 99, "fighter_tachi_onehand")
    assert r["shape_type"] == "rectangle" and close(sum(r["points"], []), [250, 230, 420, 515]), r
    assert close(by(sh, 99, "head")["points"][0], (330, 250))
    assert close(by(sh, 99, "hips")["points"][0], (338, 370))
    assert by(sh, 99, "left_hand")["difficult"] is True and by(sh, 99, "chest")["difficult"] is False
    assert not [s for s in sh if s["label"] == "right_hand"]
    assert close(by(sh, 99, "hilt")["points"][0], (311.3, 392.6))
    assert close(by(sh, 99, "tip")["points"][0], (170, 460))
    assert by(sh, 1, "fighter_unknown") and close(by(sh, 1, "head")["points"][0], (641, 216))
    assert len(sh) == 9, len(sh)

    # ---- frame 1: a box with no blade inside, M = me (joins the pre-labelled blade 99); then the
    # blade of group 1 that needs a box (N highlights it)
    assert w.fr.img.name == names[1], w.fr.img.name
    drag(w, (700, 150), (780, 350))
    assert w.active == 2
    key(w, Qt.Key_M)
    assert w.active == 99
    key(w, Qt.Key_5)
    key(w, Qt.Key_Escape)
    key(w, Qt.Key_N)
    assert w.target == 1
    drag(w, (430, 230), (500, 330))
    assert w.active == 1
    key(w, Qt.Key_G)                                     # G cycles: new group ...
    key(w, Qt.Key_G)                                     # ... and back
    assert w.active == 1, w.active
    key(w, Qt.Key_4)
    key(w, Qt.Key_Escape)
    key(w, Qt.Key_Return)
    sh = json.loads((A / "frames" / "bf_rec1124_w00642.json").read_text(encoding="utf-8"))["shapes"]
    assert by(sh, 99, "fighter_tachi_onehand") and by(sh, 99, "hilt") and by(sh, 1, "fighter_tachi")
    assert sorted({s["group_id"] for s in sh}) == [1, 99]

    # ---- frame 2: just flip past it (PgDn): nothing written
    assert w.fr.img.name == names[2]
    key(w, Qt.Key_PageDown)
    # ---- frame 3: no change, mark reviewed (Enter warns once: group 99's blade has no box)
    assert w.fr.img.name == names[3] == "bf_rec1124_w02838.jpg"
    key(w, Qt.Key_Return)
    assert w.fr.img.name == names[3] and w.enter_armed
    key(w, Qt.Key_Return)
    d3 = json.loads((A / "frames" / names[3].replace(".jpg", ".json")).read_text(encoding="utf-8"))
    assert d3["checked"] is True and C.shapes_hash(d3["shapes"]) == state[names[3]]["hash"]
    # ---- frame 4: not gameplay, X X
    assert w.fr.img.name == names[4]
    key(w, Qt.Key_X)
    key(w, Qt.Key_X)
    skipped = A / "frames_skipped"
    assert (skipped / names[4]).exists() and (skipped / names[4].replace(".jpg", ".json")).exists()
    assert not (A / "frames" / names[4]).exists() and w.fr.img.name == names[5]
    key(w, Qt.Key_J)                                     # next not done: frame 6
    assert w.fr.img.name == names[6], w.fr.img.name
    w.close()
    app.processEvents()

    # ---- what was written
    worked = {names[0], names[1], names[3]}
    assert (A / "prelabel.json").read_bytes() == pre_bytes, "prelabel.json changed"
    for jn, (b, t) in before.items():
        img = jn[:-5] + ".jpg"
        if img == names[4]:
            continue
        jp = A / "frames" / jn
        rv = C.reviewed(jp, state.get(img))
        if img in worked:
            assert rv, f"{jn} should count as reviewed"
        else:
            assert not rv, f"{jn} should not count as reviewed"
            assert jp.read_bytes() == b and jp.stat().st_mtime_ns == t, f"{jn} was written"
    print(f"tool: 3 frames labelled / marked, 1 moved to frames_skipped, {len(before) - 4} untouched "
          "(bytes and time stamps unchanged); reviewed() True / False as expected; prelabel.json unchanged")

    # ---- the default list: properly labelled frames hidden, most attention first
    assert not list((A / "frames").glob("*.tmp")), "a .tmp file was left behind"
    w2 = LT.Labeller(A / "frames")
    tiers = {n: w2.info[n][0] for n in w2.all_names}
    assert tiers[names[0]] == tiers[names[1]] == 3, tiers          # done, no errors
    assert tiers[names[3]] == 1, w2.info[names[3]]                  # done, but its blade has no box
    assert names[0] not in w2.names and names[1] not in w2.names
    assert w2.names[0] == names[3] and w2.fr.img.name == names[3], w2.names[:3]
    keys = [(w2.info[n][0], -w2.info[n][1]) for n in w2.names]
    assert keys == sorted(keys), "list not in attention order"
    key(w2, Qt.Key_A)                                                # A: show all, clean ones last
    assert len(w2.names) == len(w2.all_names) and w2.names[-1] in (names[0], names[1])
    w2.close()
    app.processEvents()
    print(f"attention list: {len(w2.all_names) - 2} of {len(w2.all_names)} frames listed, "
          f"first = the done frame with a blade but no box; A shows all")

    # ---- dataset: tool JSON vs the same shapes in X-AnyLabeling's format
    B = scratch / "B"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(A, B)
    to_xal(B)
    outA, nA = build(A, scratch / "yoloA")
    outB, nB = build(B, scratch / "yoloB")
    la = {p.relative_to(scratch / "yoloA").as_posix(): p.read_text() for p in (scratch / "yoloA" / "labels").rglob("*.txt")}
    lb = {p.relative_to(scratch / "yoloB").as_posix(): p.read_text() for p in (scratch / "yoloB" / "labels").rglob("*.txt")}
    assert la and la == lb, "YOLO labels differ between the tool's JSON and X-AnyLabeling's format"
    ia = sorted(p.name for p in (scratch / "yoloA" / "images").rglob("*.jpg"))
    ib = sorted(p.name for p in (scratch / "yoloB" / "images").rglob("*.jpg"))
    assert ia == ib
    assert nA["counts"] == nB["counts"] and nA["warnings"] == nB["warnings"]
    print(f"build_dataset --include-unreviewed: {len(la)} label files identical for both formats; "
          f"{nA['counts']['frames']} frames, boxes {[k for k, v in nA['counts']['objects'].items() if v]}")
    out, nR = build(A, scratch / "yoloR", unreviewed=False)
    assert nR["counts"]["frames"] == 3, nR["counts"]
    print("build_dataset (reviewed only): " + out.strip().splitlines()[-2])
    print("frame 0 label line(s):\n  " + "\n  ".join(la["labels/" + next(
        sp for sp in ("train", "val") if f"labels/{sp}/bf_live_20261125_200715_8.txt" in la)
        + "/bf_live_20261125_200715_8.txt"].strip().splitlines()))
    print(f"OK ({sys.version.split()[0]}), scratch: {scratch}")


if __name__ == "__main__":
    main()
