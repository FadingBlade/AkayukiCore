#!/usr/bin/env python3
"""
t24: HUD readers (tools/hud.py, Prompt 4). Runs without the game.

Part 1 (synthetic, always): frames drawn with the measured HUD geometry at 2552x1377 and 960x518
  - blood level 0..20 read exactly; poise / opponent poise within 3%; dash pills 1-3 counted
  - BloodEvents on a made-up sequence: steady 20 -> slow drain (one bleed_start) -> 3x faster
    drain (second wound) -> bar gone with grey death look at level 1 = bled_out; then a refill and
    a death at level 18 = killed_outright; 3-frame bar flashes never make events
Part 2 (real frames, if the clips are in data/video): ping / rating digits on frames read by hand.

    python tests/verify/t24_hud.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import hud as H  # noqa: E402

FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def frame(W, H_, level=20, poise=None, opp=None, dashes=0, bg=(60, 70, 110)):
    f = np.zeros((H_, W, 3), np.uint8)
    f[:] = bg
    x0, x1 = H.BAR_X[0] * W, H.BAR_X[1] * W
    segw = (x1 - x0) / 20
    y0, y1 = int(H.BAR_Y[0] * H_), int(H.BAR_Y[1] * H_) + 1
    for k in range(level):
        f[y0:y1, int(x0 + k * segw + 0.08 * segw):int(x0 + (k + 1) * segw - 0.08 * segw)] = H.BAR_FULL
    for frac, y, (a, b), rgb, hh in ((poise, H.POISE_Y, H.POISE_X, H.POISE_RGB, 4 / 1377),
                                     (opp, H.OPP_Y, H.OPP_X, H.OPP_RGB, 3 / 1377)):
        if frac:
            c, half = (a + b) / 2 * W, frac * (b - a) * W / 2
            f[int((y - hh) * H_):int((y + hh) * H_) + 1, int(c - half):int(c + half)] = rgb
    if dashes:
        L, gap = H.DASH_LEN * W, 0.004 * W
        start = W / 2 - (dashes * L + (dashes - 1) * gap) / 2
        for k in range(dashes):
            xs = int(start + k * (L + gap))
            f[int((H.DASH_Y - 3 / 1377) * H_):int((H.DASH_Y + 3 / 1377) * H_) + 1, xs:xs + int(L)] = (240, 236, 226)
    return f


def part1():
    print("Part 1: synthetic frames")
    r = H.HudReader(load_templates=False)
    for W, H_ in ((2552, 1377), (960, 518)):
        ok = all(r.read(frame(W, H_, level=k))["blood"] == k for k in range(0, 21))
        check(ok, f"{W}x{H_}: blood level 0..20 read exactly")
        s = r.read(frame(W, H_, poise=0.4, opp=0.7, dashes=3))
        check(s["poise"] is not None and abs(s["poise"] - 0.4) < 0.03, f"{W}x{H_}: poise 0.40 -> {s['poise']}")
        check(s["poise_opp"] is not None and abs(s["poise_opp"] - 0.7) < 0.03, f"{W}x{H_}: opponent poise 0.70 -> {s['poise_opp']}")
        check(s["dashes"] == 3, f"{W}x{H_}: 3 dash pills -> {s['dashes']}")
        s = r.read(frame(W, H_, poise=1.0))
        check(s["staggered"], f"{W}x{H_}: full poise = staggered")
        check(r.read(frame(W, H_, dashes=1))["dashes"] == 1, f"{W}x{H_}: 1 dash pill")

    # event logic on readings (no pixels): 30 readings/s
    be = H.BloodEvents()
    ev, t = [], 0.0

    def feed(level, n, **kw):
        nonlocal t
        for _ in range(n):
            rd = {"game": True, "blood": level, "grey": kw.get("grey", False), "red": 0.0}
            ev.extend(be.update(t, rd))
            t += 1 / 30
    feed(20, 60)
    feed(None, 3)                            # a 3-frame flash: nothing
    feed(20, 30)
    lv = 20
    for _ in range(6):                       # slow drain: 1 segment / s
        lv -= 1
        feed(lv, 30)
    for _ in range(12):                      # 3x faster: second wound
        lv -= 1
        feed(lv, 10)
    feed(1, 10)
    feed(None, 30, grey=True)                # death screen at level 1
    feed(20, 60)                             # respawn
    feed(18, 3)
    feed(18, 30)
    feed(None, 30, grey=True)                # death at 18
    kinds = [(e["kind"], e.get("wound")) for e in ev]
    print("   events:", kinds)
    check(kinds[:2] == [("bleed_start", 1), ("bleed_start", 2)], "slow drain = 1 bleed_start, faster drain = wound 2")
    check(("bled_out", 2) in kinds, "death at level 1 = bled_out")
    check(kinds[-1][0] == "killed_outright", "death with the bar at 18 = killed_outright (after a 2-segment cut)")
    check(sum(k == "bleed_start" for k, _ in kinds) == 3, "one bleed_start per wound (3 in all), none per segment")


def part2():
    print("Part 2: real frames (native clips)")
    try:
        import cv2
    except ImportError:
        print("  skip (no OpenCV)")
        return
    clip = ROOT / "data" / "video" / "raw_20261204_181428__crf14.mkv"
    if not clip.exists():
        clip = ROOT.parents[2] / "data" / "video" / clip.name     # worktree: the main folder's copy
    if not clip.exists():
        print("  skip (clip not here)")
        return
    # read by hand from the frames (4 Dec 2026): frame -> ping ms; rating 1046 on all
    truth = {1100: 9, 1600: 9, 2100: 29, 2600: 10, 3100: 9}
    d = H.load_digits()
    cap = cv2.VideoCapture(str(clip))
    for i, ping in truth.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        rgb = f[..., ::-1]
        p = H.read_number(rgb, H.PING_BOX, "green", d)
        rt = H.read_number(rgb, H.RATING_BOX, "rating", d)
        check(p == ping and rt == 1046, f"frame {i}: ping {p} (hand {ping}), rating {rt} (hand 1046)")
        r = H.HudReader().read(rgb)
        check(r["game"], f"frame {i}: game frame")
        tm = H.load_buttons()
        flip = np.ascontiguousarray(rgb[:, ::-1])
        a, b = H.buttons_score(flip, tm), H.buttons_score(flip, tm, mirrored=True)
        check(b >= H.BUTTONS_MIN > a, f"frame {i} flipped: logo found top-right ({b:.2f}) not top-left ({a:.2f}) = mirrored")
    black = np.zeros((1377, 2552, 3), np.uint8)
    check(not H.HudReader().read(black)["game"], "black frame: not a game frame (skipped)")


if __name__ == "__main__":
    part1()
    part2()
    print(f"\nt24: {'PASS' if not FAILS else 'FAIL (' + str(len(FAILS)) + ')'}")
    sys.exit(1 if FAILS else 0)
