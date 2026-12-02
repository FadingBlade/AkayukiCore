#!/usr/bin/env python3
"""
AKAYUKI aim-dot calibration (task 5b, gap report answer 3). The aim dot is customised by each
player in the game's settings, so the cursor-dot finder must not assume a colour. This builds its
colour profile from YOUR dot as it is now and saves it to assets/dot_profile.json, which
DotFinder (tools/akayuki_watch.py) and every recorder-v2 meta.json then use. Read-only: it takes
screenshots and reads the cursor position, and sends nothing to the game.

Recalibrate whenever you change the dot setting:

    python tools/akayuki_dot_calib.py --live --seconds 6
        Roblox borderless, in a quiet spot (PvE arena or dojo), your dot visible. Start it, then
        move the mouse slowly in big circles over the game for the whole time (the dot must move
        over different backgrounds). Writes assets/dot_profile.json (the old one is kept as
        dot_profile.<date>.json) and prints how often the new profile finds the dot.
    python tools/akayuki_dot_calib.py --check --seconds 20
        live check with the saved profile: share of frames with the dot found (target >= 95%).
    python tools/akayuki_dot_calib.py --selftest
        offline test: draws a made-up dot (not your colours) on frames of the raw bench clip,
        calibrates on them and measures detection. Also calibrates on the clip's real dot.
    python tools/akayuki_dot_calib.py --reset      back to the built-in cyan / red colours

How it works: in every frame the screen patch around the cursor position is cut out. The
background changes as you move, the dot doesn't, so the pixels that stay the same across patches
are the dot. Their colours (1 or 2 clusters: fill and ring) become the profile, with a tolerance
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
    hs = np.array([p for _, p in pts], np.float32)
    if hs.std(0).max() < 25:
        raise ValueError("the cursor hardly moved: move it in big circles while calibrating")
    patches = np.stack([f[y - r:y + r, x - r:x + r, :3] for f, (x, y) in pts]).astype(np.float32)
    med = np.median(patches, 0)
    dev = np.median(np.abs(patches - med), 0).mean(-1)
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
    frames, hints = _grab_live(seconds)
    prof = build_profile(frames, hints, note="live calibration")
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
