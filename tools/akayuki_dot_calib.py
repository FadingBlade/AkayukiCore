#!/usr/bin/env python3
"""
AKAYUKI aim-dot calibration (task 5b, gap report answer 3). The aim dot is customised by each
player in the game's settings, so the cursor-dot finder must not assume a colour. This builds its
colour profile from YOUR dot as it is now and saves it to assets/dot_profile.json, which
DotFinder (tools/akayuki_watch.py) and every recorder-v2 meta.json then use. Read-only: it takes
screenshots and reads the cursor position, and sends nothing to the game.

Recalibrate whenever you change the dot setting:

    python tools/akayuki_dot_calib.py --live --seconds 6
        Roblox borderless, in a quiet spot (PvE arena or dojo), your dot visible. Start it, click
        into the game during the 3 s countdown, then move the mouse slowly in big circles for the
        whole time (the dot and the camera must move over different backgrounds). Afterwards a
        window shows one frame: click the middle of your aim dot (a second, zoomed view lets you
        click it exactly), then Enter. Writes assets/dot_profile.json (the old one is kept as
        dot_profile.<date>.json) and prints how often the new profile finds the dot.
    python tools/akayuki_dot_calib.py --check --seconds 20
        live check with the saved profile: share of frames with the dot found (target >= 95%).
    python tools/akayuki_dot_calib.py --selftest
        offline test: draws a made-up dot (not your colours) on frames of the raw bench clip,
        calibrates on them and measures detection. Also calibrates on the clip's real dot.
    python tools/akayuki_dot_calib.py --reset      back to the built-in cyan / red colours

How it works: you click the dot once; it is then followed through the other frames by its colour (the Windows cursor can't be used: Roblox hides and re-centres the real mouse, so its
position isn't where the dot is; that made --live stop with "the cursor hardly moved", 7 Dec). In
every frame the screen patch around the dot is cut out. The background changes as you move, the
dot doesn't, so the pixels that stay the same across patches are the dot. Their colours (1 or 2 clusters: fill and ring) become the profile, with a tolerance
from how much they vary.
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import akayuki_paths as P  # noqa: E402
import akayuki_watch as W  # noqa: E402

PROFILE = P.ASSETS / "dot_profile.json"
R = 32                   # patch half-size (px) around the cursor
STABLE = 10.0            # a pixel is "the dot" if it varies less than this across patches


def build_profile(frames, hints, r=R, note=""):
    """frames: BGR(A) uint8 arrays; hints: (x, y) cursor position in each, pixels.
    -> profile dict, or raises ValueError with what went wrong"""
    import cv2
    pts = [(f, (int(round(x)), int(round(y)))) for f, (x, y) in zip(frames, hints)
           if r <= x < f.shape[1] - r and r <= y < f.shape[0] - r]
    if len(pts) < 12:
        raise ValueError(f"only {len(pts)} usable frames (need 12+ with the cursor inside the game area)")
    patches = np.stack([f[y - r:y + r, x - r:x + r, :3] for f, (x, y) in pts]).astype(np.float32)
    med = np.median(patches, 0)
    dev = np.median(np.abs(patches - med), 0).mean(-1)
    # the dot must be seen over different backgrounds: either it moved on screen or the camera
    # turned under it (the scenery around it changed)
    hs = np.array([p for _, p in pts], np.float32)
    if hs.std(0).max() < 25 and float(np.median(dev)) < 2 * STABLE:
        raise ValueError("the background behind the dot hardly changed: move the mouse in big "
                         "circles (camera and dot moving) for the whole time")
    stable = (dev < STABLE).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(stable, connectivity=8)
    best, best_d = None, 1e9
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if not (6 <= area <= (r * r)):
            continue
        d = float(np.hypot(cents[k][0] - r, cents[k][1] - r))
        if d < best_d:
            best, best_d = k, d
    if best is None:
        raise ValueError("no steady dot-sized blob around the cursor (is the dot visible? move over varied scenery)")
    mask = lab == best
    yy, xx = np.nonzero(mask)
    px = med[mask]                                  # [n, 3] B, G, R
    cy, cx = yy.mean(), xx.mean()
    rad = np.hypot(yy - cy, xx - cx)
    colors = []
    if len(px) >= 8:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, lbl, ctr = cv2.kmeans(px.astype(np.float32), 2, None, crit, 4, cv2.KMEANS_PP_CENTERS)
        lbl = lbl.ravel()
        two = np.abs(ctr[0] - ctr[1]).max() > 40 and min((lbl == 0).sum(), (lbl == 1).sum()) >= 3
    else:
        two = False
    groups = [lbl == 0, lbl == 1] if two else [np.ones(len(px), bool)]
    if two:   # the cluster nearer the middle is the fill, the other the ring
        groups.sort(key=lambda g: rad[g].mean())
    for role, g in zip(("fill", "ring"), groups):
        c = np.median(px[g], 0)
        # the core colour's spread; the few blended edge pixels (fill into ring) are left out,
        # else the tolerance grows until the colour box matches scenery
        tol = float(np.percentile(np.abs(px[g] - c).max(1), 80)) + 10
        colors.append({"role": role, "bgr": [int(round(v)) for v in c], "tol": int(round(min(max(tol, 16), 40))),
                       "pixels": int(g.sum())})
    fill_area = colors[0]["pixels"]
    prof = {"colors": colors, "fill_area_px": int(fill_area),
            "ring_area_px": int(colors[1]["pixels"]) if two else 0,
            "radius_px": round(float(np.sqrt(len(px) / np.pi)), 2),
            "cursor_offset_px": [round(float(cx - r), 2), round(float(cy - r), 2)],
            "frames": len(pts), "made": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "note": note}
    return prof


def score(frames, hints, prof, offset=None, tol=6.0):
    """share of frames where DotFinder(profile) finds the dot within tol px of hint + offset"""
    f = W.DotFinder(profile=prof)
    off = offset if offset is not None else prof.get("cursor_offset_px", [0, 0])
    ok = found = 0
    errs = []
    for fr, (x, y) in zip(frames, hints):
        hit = f.find(fr)
        if hit is None:
            continue
        found += 1
        e = float(np.hypot(hit[0] - (x + off[0]), hit[1] - (y + off[1])))
        errs.append(e)
        ok += e <= tol
    n = max(1, len(frames))
    return {"frames": len(frames), "found": round(found / n, 3), "right": round(ok / n, 3),
            "err_px_median": round(float(np.median(errs)), 2) if errs else None}


def save(prof):
    if PROFILE.exists():
        old = PROFILE.with_name(f"dot_profile.{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        PROFILE.replace(old)
        print(f"old profile kept as {old.name}")
    PROFILE.write_text(json.dumps(prof, indent=1), encoding="utf-8")
    print(f"saved {PROFILE}")


def track(frames, pick_idx, pick_xy, tol=30, jump=400):
    """follow the dot clicked at pick_xy in frames[pick_idx] through all frames by its colour:
    the clicked colour's blob around the click gives the dot's size; in every other frame the
    blob of that colour and about that size nearest to the dot's last place is taken (the dot is
    a flat UI colour, so lighting and fog don't change it). -> (hints, scores): hints[i] =
    (x, y) or None, scores[i] = how well the blob's size matches (1 = same)"""
    import cv2
    f0 = frames[pick_idx][..., :3]
    H, W = f0.shape[:2]
    x, y = int(round(pick_xy[0])), int(round(pick_xy[1]))
    if not (2 <= x < W - 2 and 2 <= y < H - 2):
        raise ValueError("the clicked point is outside the game area")
    col = np.median(f0[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3), 0).astype(np.int16)

    def blobs(f):
        d = np.abs(f[..., :3].astype(np.int16) - col).max(-1)
        n, lab, st, ce = cv2.connectedComponentsWithStats((d <= tol).astype(np.uint8), connectivity=8)
        return n, lab, st, ce

    n, lab, st, ce = blobs(f0)
    k0 = lab[y, x]
    if k0 == 0:     # click landed a pixel off the colour: take the nearest blob within 6 px
        win = lab[max(0, y - 6):y + 7, max(0, x - 6):x + 7]
        ks = [k for k in np.unique(win) if k]
        if not ks:
            raise ValueError("no flat colour under the click: click the middle of the dot")
        k0 = min(ks, key=lambda k: np.hypot(ce[k][0] - x, ce[k][1] - y))
    area0 = int(st[k0, cv2.CC_STAT_AREA])
    if not (4 <= area0 <= 4000):
        raise ValueError(f"the clicked colour patch is {area0} px, not dot-sized: click the dot itself")
    hints, scores = [None] * len(frames), [0.0] * len(frames)
    hints[pick_idx], scores[pick_idx] = (float(ce[k0][0]), float(ce[k0][1])), 1.0
    for order in (range(pick_idx + 1, len(frames)), range(pick_idx - 1, -1, -1)):
        last = hints[pick_idx]
        for i in order:
            n, lab, st, ce = blobs(frames[i])
            best, best_d, cands = None, 1e9, 0
            for k in range(1, n):
                a = st[k, cv2.CC_STAT_AREA]
                if not (0.4 * area0 <= a <= 2.5 * area0):
                    continue
                cands += 1
                dd = float(np.hypot(ce[k][0] - last[0], ce[k][1] - last[1]))
                if dd < best_d:
                    best, best_d = k, dd
            if best is None or (best_d > jump and cands != 1):
                continue    # not seen, or far away with look-alikes around: skip this frame
            a = st[best, cv2.CC_STAT_AREA]
            hints[i] = (float(ce[best][0]), float(ce[best][1]))
            scores[i] = float(min(a, area0) / max(a, area0))
            last = hints[i]
    return hints, scores


def pick_dot(frames):
    """window: click the aim dot on one frame (then once more in a zoomed view), Enter to accept.
    -> (frame index, (x, y)) in game-area pixels, or None if cancelled"""
    from PySide6 import QtCore, QtGui, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    idx = [len(frames) // 2]
    state = {"pick": None, "zoom": None}            # zoom: (x0, y0, scale) of the zoomed view
    ZW, ZS = 48, 10                                 # zoom: a 96 px square shown 10x

    def qimg(a):
        a = np.ascontiguousarray(a[..., :3])
        return QtGui.QImage(a.data, a.shape[1], a.shape[0], 3 * a.shape[1],
                            QtGui.QImage.Format.Format_BGR888).copy()

    class View(QtWidgets.QLabel):
        def __init__(self):
            super().__init__()
            self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.setMinimumSize(640, 400)
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
            self.geo = None

        def show_frame(self):
            f = frames[idx[0]]
            if state["zoom"] is None:
                img = qimg(f)
                scr = app.primaryScreen().availableGeometry()
                pm = QtGui.QPixmap.fromImage(img).scaled(int(scr.width() * 0.85), int(scr.height() * 0.75),
                                                          QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                                          QtCore.Qt.TransformationMode.SmoothTransformation)
                self.geo = (0, 0, pm.width() / f.shape[1])
            else:
                x0, y0 = state["zoom"]
                crop = f[y0:y0 + 2 * ZW, x0:x0 + 2 * ZW]
                pm = QtGui.QPixmap.fromImage(qimg(crop)).scaled(crop.shape[1] * ZS, crop.shape[0] * ZS)
                self.geo = (x0, y0, float(ZS))
            if state["pick"] is not None:
                p = QtGui.QPainter(pm)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 0), 2))
                gx, gy, sc = self.geo
                cx, cy = (state["pick"][0] - gx) * sc, (state["pick"][1] - gy) * sc
                p.drawLine(int(cx - 14), int(cy), int(cx - 4), int(cy)); p.drawLine(int(cx + 4), int(cy), int(cx + 14), int(cy))
                p.drawLine(int(cx), int(cy - 14), int(cx), int(cy - 4)); p.drawLine(int(cx), int(cy + 4), int(cx), int(cy + 14))
                p.end()
            self.setPixmap(pm)
            self.resize(pm.size())

        def mousePressEvent(self, e):
            pm = self.pixmap()
            if pm is None or self.geo is None:
                return
            ox, oy = (self.width() - pm.width()) / 2, (self.height() - pm.height()) / 2
            gx, gy, sc = self.geo
            x, y = gx + (e.position().x() - ox) / sc, gy + (e.position().y() - oy) / sc
            f = frames[idx[0]]
            if not (0 <= x < f.shape[1] and 0 <= y < f.shape[0]):
                return
            state["pick"] = (x, y)
            if state["zoom"] is None:               # first click: zoom in around it
                state["zoom"] = (int(min(max(0, x - ZW), f.shape[1] - 2 * ZW)),
                                 int(min(max(0, y - ZW), f.shape[0] - 2 * ZW)))
            update()

    dlg = QtWidgets.QDialog()
    dlg.setWindowTitle("AKAYUKI aim-dot calibration")
    lay = QtWidgets.QVBoxLayout(dlg)
    tip = QtWidgets.QLabel()
    tip.setStyleSheet("font-size: 15px; padding: 6px;")
    view = View()
    lay.addWidget(tip)
    lay.addWidget(view, 1)
    row = QtWidgets.QHBoxLayout()
    b_other = QtWidgets.QPushButton("Other frame (N)")
    b_back = QtWidgets.QPushButton("Zoom out (Z)")
    b_ok = QtWidgets.QPushButton("Use this point (Enter)")
    b_cancel = QtWidgets.QPushButton("Cancel (Esc)")
    for b in (b_other, b_back, b_ok, b_cancel):
        row.addWidget(b)
    lay.addLayout(row)

    def update():
        if state["zoom"] is None:
            tip.setText(f"Frame {idx[0] + 1} of {len(frames)}: click the MIDDLE of your aim dot. "
                        "Dot not on this frame? Other frame (N).")
        else:
            tip.setText("Zoomed in: click exactly on the middle of the dot, then Enter. "
                        "Wrong place? Zoom out (Z).")
        b_ok.setEnabled(state["zoom"] is not None and state["pick"] is not None)
        view.show_frame()
        dlg.adjustSize()

    def other():
        idx[0] = (idx[0] + max(1, len(frames) // 7)) % len(frames)
        state["pick"], state["zoom"] = None, None
        update()

    def back():
        state["zoom"], state["pick"] = None, None
        update()

    b_other.clicked.connect(other)
    b_back.clicked.connect(back)
    b_ok.clicked.connect(dlg.accept)
    b_cancel.clicked.connect(dlg.reject)
    QtGui.QShortcut(QtGui.QKeySequence("N"), dlg, activated=other)
    QtGui.QShortcut(QtGui.QKeySequence("Z"), dlg, activated=back)
    QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Return), dlg,
                    activated=lambda: b_ok.isEnabled() and dlg.accept())
    update()
    ok = dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted
    if not ok or state["pick"] is None:
        return None
    return idx[0], state["pick"]


def _grab_live(seconds, hz=20):
    """(frames BGRA, cursor positions inside the game area) for `seconds`"""
    import ctypes
    import mss
    import akayuki_vision as V
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    rect = V.roblox_rect()
    if rect is None:
        sys.exit("Roblox window not found: start the game (borderless) first")
    pt = (ctypes.c_long * 2)()
    frames, hints = [], []
    for k in (3, 2, 1):
        print(f"  starting in {k} s: click into the game window now ...", flush=True)
        time.sleep(1)
    print("  recording: move the mouse slowly in big circles", flush=True)
    with mss.MSS() as sct:
        t_end = time.time() + seconds
        while time.time() < t_end:
            ctypes.windll.user32.GetCursorPos(pt)
            shot = sct.grab(rect)
            a = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4).copy()
            frames.append(a)
            hints.append((pt[0] - rect["left"], pt[1] - rect["top"]))
            time.sleep(1.0 / hz)
    return frames, hints


def live(seconds):
    print(f"move the mouse slowly in big circles over the game for {seconds:.0f} s ...")
    frames, _cursor = _grab_live(seconds)       # Windows cursor: unused (Roblox re-centres it)
    print(f"{len(frames)} frames. In the window that opens, click the middle of your aim dot.")
    picked = pick_dot(frames)
    if picked is None:
        print("cancelled: nothing saved")
        return
    i, xy = picked
    tracked, scores = track(frames, i, xy)
    keep = [k for k, h in enumerate(tracked) if h is not None]
    print(f"dot followed on {len(keep)}/{len(frames)} frames")
    frames = [frames[k] for k in keep]
    hints = [tracked[k] for k in keep]
    try:
        prof = build_profile(frames, hints, note="live calibration (clicked dot, followed by colour)")
    except ValueError as e:
        sys.exit(f"calibration failed: {e}. Nothing saved; run it again.")
    s = score(frames, hints, prof)
    print(f"profile: {json.dumps(prof['colors'])}, radius {prof['radius_px']} px, "
          f"cursor offset {prof['cursor_offset_px']}")
    print(f"on the calibration frames: dot found {s['found'] * 100:.0f}%, at the cursor {s['right'] * 100:.0f}% "
          f"(median error {s['err_px_median']} px)")
    if s["right"] < 0.95:
        print("under 95%: not saved. Try again in a quieter spot, moving more slowly.")
        return
    save(prof)


def check(seconds):
    prof = W.load_dot_profile()
    print(f"profile: {'built-in cyan / red' if prof is None else PROFILE.name}; move the mouse around for {seconds:.0f} s ...")
    frames, hints = _grab_live(seconds, hz=10)
    f = W.DotFinder(profile=prof)
    found = sum(f.find(a) is not None for a in frames)
    print(f"dot found on {found}/{len(frames)} frames ({found / max(1, len(frames)) * 100:.1f}%; target >= 95%)")


def _clip_frames(n=160, every=20):
    import cv2
    clip = P.VIDEO / "raw_20261201_193435.mkv"
    if not clip.exists():
        return None
    cap = cv2.VideoCapture(str(clip))
    out = []
    i = 0
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(f)
        i += 1
    cap.release()
    return out


def selftest():
    import cv2
    rng = np.random.default_rng(1)
    frames = _clip_frames()
    if frames is None:
        print("raw bench clip not found: using noise backgrounds")
        frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(160)]
    h, w = frames[0].shape[:2]
    res = {}

    # 1) the clip's REAL dot (1 Dec: cyan fill, red ring), hints from the built-in finder
    base = W.DotFinder(profile=None)
    real = [(f, base.find(f)) for f in frames]
    real = [(f, hpos) for f, hpos in real if hpos is not None]
    res["builtin_finder_on_clip"] = f"{len(real)}/{len(frames)} frames"
    if len(real) >= 20:
        fr, hi = [f for f, _ in real], [(x + 3, y - 2) for _, (x, y) in real]   # +3/-2: a cursor hotspot offset
        half = len(fr) // 2
        prof = build_profile(fr[:half], hi[:half], note="selftest: clip's real dot")
        res["real_dot_profile"] = prof["colors"]
        res["real_dot_on_other_frames"] = score(fr[half:], hi[half:], prof)

    # 2) a made-up dot in colours nobody assumed (purple fill, white ring), drawn at moving places
    def draw(f, x, y):
        f = f.copy()
        cv2.circle(f, (x, y), 9, (240, 240, 240), -1, cv2.LINE_AA)
        cv2.circle(f, (x, y), 6, (170, 30, 120), -1, cv2.LINE_AA)
        return f
    pos = [(int(rng.integers(80, w - 80)), int(rng.integers(80, h - 80))) for _ in frames]
    synth = [draw(f, x, y) for f, (x, y) in zip(frames, pos)]
    hints = [(x - 4, y + 3) for x, y in pos]                 # cursor hotspot 4 px off the dot centre
    half = len(synth) // 2
    prof = build_profile(synth[:half], hints[:half], note="selftest: synthetic purple dot")
    res["synthetic_profile"] = prof["colors"]
    res["synthetic_on_other_frames"] = score(synth[half:], hints[half:], prof)
    res["synthetic_false_hits_without_dot"] = sum(W.DotFinder(profile=prof).find(f) is not None for f in frames[half:])
    # 3) the same synthetic dot moving smoothly in big circles (as the mouse does), found from
    #    ONE click (as --live does): follow it by colour, then calibrate on those positions
    t = np.linspace(0, 4 * np.pi, len(frames))
    circ = [(int(w / 2 + 0.3 * w * np.cos(a)), int(h / 2 + 0.3 * h * np.sin(1.3 * a))) for a in t]
    moving = [draw(f, x, y) for f, (x, y) in zip(frames, circ)]
    th, _ = track(moving[:half], 0, (circ[0][0] + 1, circ[0][1] - 1))    # a click 1-2 px off
    ok_t = [k for k, p in enumerate(th) if p is not None]
    err = [float(np.hypot(th[k][0] - circ[k][0], th[k][1] - circ[k][1])) for k in ok_t]
    res["tracked_from_one_click"] = (f"{len(ok_t)}/{half} frames, error median {np.median(err):.2f} / "
                                     f"max {max(err):.2f} px") if ok_t else f"0/{half} frames"
    prof_t = build_profile([moving[k] for k in ok_t], [th[k] for k in ok_t], note="selftest: tracked")
    res["tracked_profile"] = prof_t["colors"]
    res["tracked_profile_on_other_frames"] = score(moving[half:], circ[half:], prof_t, offset=[0, 0])
    res["builtin_finder_on_synthetic"] = sum(W.DotFinder(profile=None).find(f) is not None and
                                             abs(W.DotFinder(profile=None).find(f)[0] - x) < 6
                                             for f, (x, y) in zip(synth[half:], pos[half:]))
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="calibrate from the game (move the mouse)")
    ap.add_argument("--check", action="store_true", help="live: how often the saved profile finds the dot")
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--selftest", action="store_true", help="offline test on the raw bench clip")
    ap.add_argument("--reset", action="store_true", help="remove the profile (built-in colours again)")
    a = ap.parse_args()
    if a.reset:
        if PROFILE.exists():
            old = PROFILE.with_name(f"dot_profile.{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
            PROFILE.replace(old)
            print(f"profile moved to {old.name}; DotFinder uses the built-in cyan / red colours")
        return
    if a.live:
        live(a.seconds)
    elif a.check:
        check(a.seconds)
    else:
        selftest()


if __name__ == "__main__":
    main()
