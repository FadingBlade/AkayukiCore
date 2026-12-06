#!/usr/bin/env python3
"""
AKAYUKI HUD readers (Prompt 4; design 0b, 4.2, 5.2; game facts: docs/game_notes.md "Wounds and bleeding").

Reads the game's own HUD. Coach-safe: it only looks at frames, it never sends input.
Every position is a FRACTION of the game area (the Roblox window without its title bar), measured
on the native 2552x1377 clips (raw_20261202_191503, raw_20261204_181428) and checked on the
960x518 session videos.

LIVE readers (HudReader.read, one frame -> one dict, < 1 ms together; bench/replay_bench.py --hud):
    blood       the 20-segment bar at the bottom is BLOOD. A full segment is a flat dark grey
                (RGB ~30,26,28); a lost one becomes an empty outlined box. Bleeding empties it from
                the right. -> int 0-20 (None when there is no bar: dead, menu, cut footage)
    poise       the orange line above the bar, filled from the middle outwards -> 0..1
    poise_opp   the opponent's poise: the orange line under the locked target's name (top) -> 0..1
                (None when nothing is locked)
    staggered   poise full (or your "Staggered" status text, from akayuki_vision when merged)
    opp_staggered  the opponent's poise full
    dashes      full white dash pills (1-3) above the poise line; dash_partial = a recharging one
    ping        ms, by digit templates (assets/templates/hud/digits_*.png), read every PING_EVERY frames
    game        False on frames that aren't the game (black, desktop, alt-tab): skip them
EVENTS from the blood bar (BloodEvents; the bar never gives one event per lost segment):
    bleed_start      a steady bar starts falling (wound 1); a clearly faster drain while already
                     bleeding = another wound (wound 2, 3 ...)
    killed_outright  death screen while the bar was still high (head / chest slash)
    bled_out         death screen with the bar (nearly) empty
OFFLINE (read_video): every frame of a video -> per-frame rows + blood events + event-feed
    events (FeedReader: line finder + word-template OCR + fuzzy match to the feed's grammar +
    voting across frames), the 1v1 score banner, your rating, text-size and mirrored/cut checks.

    python tools/hud.py read <video>                    -> <video stem>.hud.npz + .hud_events.json next to it
    python tools/hud.py check <video> [--events csv]    accuracy vs hand-checked events (time,kind,side)
    python tools/hud.py image <frame.png>               what it reads in one frame
    python tools/hud.py footage <video>                 mirrored / cut / text-size check only

API for the labeller (Prompt 6):
    import hud
    res = hud.read_video("data/heldout/session_20261126_011156.mp4")
    res["rows"]   structured numpy array, one row per frame: t, game, blood, poise, poise_opp,
                  dashes, staggered, opp_staggered (NaN / -1 when not readable)
    res["events"] list of {"t": s since video start, "t_abs": recorder clock, "kind", "side",
                  ...}; kind in bleed_start / killed_outright / bled_out (side "taken") and
                  feed kinds sever / wound / stab / kill / assist (side "dealt"), kill_other ...
    hud.hits(res["events"], "taken" | "dealt")  -> the events that count as a hit
"""
import argparse
import json
import math
import pathlib
import sys
import time
from collections import deque

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

try:
    import cv2
except Exception:          # the live readers work without OpenCV; templates / video need it
    cv2 = None

TDIR = P.TEMPLATES / "hud"

# ==== GEOMETRY (fractions of the game area) =================================================
# Measured on 2552x1377 frames; the 960x518 videos have the same aspect and the same fractions.
REF_W, REF_H = 2552, 1377
BAR_X = (858 / REF_W, 1695 / REF_W)          # 20 segments, left to right
BAR_Y = (1293 / REF_H, 1320 / REF_H)         # inside of the segments
BAR_SEGS = 20
BAR_FULL = (30, 26, 28)                      # RGB of a full segment (flat, opaque)
BAR_TOL = 12                                 # max |channel - BAR_FULL| for a "full" sample (960 video: compression)
BAR_SEG_FULL = 0.6                           # share of a segment's samples that must be full
BAR_MIN_SCORE = 18                           # best split must explain >= this many of the 20 segments
LOCATE_REACH = 0.02                         # bar search: this share of the height above / below its row
LOCATE_MIN_SEGS = 3                          # a row counts as the bar with >= this many full segments
LOCATE_EVERY = 30                            # frames with no bar before looking for it again
LOCATE_VOTES = 3                             # finds in a row before the offset changes
POISE_Y = 1277.5 / REF_H                     # own poise line (rows 1274-1281)
POISE_X = BAR_X                              # its track = the bar's width
POISE_RGB = (232, 186, 110)
POISE_OFF = 7 / REF_H                        # rows this far above / below must NOT be orange (thin line)
OPP_Y = 86.5 / REF_H                         # opponent's poise line under the lock-on name (rows 84-89)
OPP_X = (1123 / REF_W, 1429 / REF_W)
OPP_RGB = (217, 143, 88)
DASH_Y = 1257 / REF_H                        # dash pills (rows 1254-1260)
DASH_X = (0.40, 0.60)
DASH_LEN = 62 / REF_W                        # one full pill
DASH_OFF = 7 / REF_H
PING_BOX = (0.940, 0.955, 0.998, 0.988)      # "9 ms", green, right-aligned
PING_EVERY = 15                              # frames between ping reads (it changes slowly)
RATING_BOX = (0.795, 0.920, 0.900, 0.945)    # "Rating: 1046" (pale green), your own rating
SCORE_BOX = (0.38, 0.19, 0.62, 0.24)         # 1v1 banner "YOU 2 : 0 NAME"
# Roblox's top-left logo button: game / mirror check. Two layouts: the older row of round buttons
# (template cut from raw_20261204_181428) and the newer pill (session_20261204_194600).
BUTTONS = (("roblox_buttons.png", (0.0, 0.0, 0.025, 0.052)), ("roblox_buttons_v2.png", (0.0, 0.0, 0.032, 0.07)))
BUTTONS_MIN = 0.6
BUTTONS_PAD = 0.25                           # search this share of the box around it
BUTTONS_CORE = 0.28                          # share of the template cut from each side before matching:
                                             # the logo square only. Whole template: 0.43-0.59 on the
                                             # 1 Dec snowy clip (dark blue around the button), core 0.98
DIGIT_H = 14 / REF_H                         # cap height of the ping digits at TEXT SIZE 100%
TEXT_SIZE_TOL = 0.15                         # warn when the measured text height differs more than this
GREY_CHROMA = 10                             # death screen (1.4.4): the whole frame turns grey
RED_TINT = 25                                # death (1.4.2 footage): the whole frame turns red
# ==== EVENT TIMING (measured on the clips; see docs/hud.md) ================================
SMOOTH_N = 7                                 # median of the last N bar readings
DROP_PERSIST = 0.25                          # s below the steady level before it counts as a drop
ONSET_DEV = 0.25                             # a segment counts as "starting to fade" below this full-share... (1 - share)
ABSENT_S = 0.4                               # s without a bar before it counts as gone (flash frames are 3-4 frames)
REFILL = 2                                   # segments up, held REFILL_S, = refilled. Blood never comes back
REFILL_S = 3.0                               #   by itself: on 960-wide video an EMPTY (see-through) segment over a
                                             #   dark background looks full, so short rises are noise
RESPAWN_MIN = 15                             # after a death, a new life starts with a bar at least this full
BLED_OUT_MAX = 2                             # last level <= this at death = bled out
RATE_JUMP = 0.5                              # an interval between lost segments this much shorter
RATE_MIN_DROPS = 3                           #   than the median of >= this many before = another wound
# ============================================================================================


def _orange(px, rgb, tol=(40, 45, 50)):
    """px [..., 3] int16 RGB -> bool: close to the bar colour rgb"""
    return (np.abs(px[..., 0] - rgb[0]) <= tol[0]) & (np.abs(px[..., 1] - rgb[1]) <= tol[1]) & \
        (np.abs(px[..., 2] - rgb[2]) <= tol[2])


def _runs(mask):
    """1-D bool -> list of (start, end_exclusive) runs of True"""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


class HudReader:
    """Live HUD reader. read(frame) with an RGB uint8 frame [H, W, 3] of the game area."""

    def __init__(self, load_templates=True):
        self._grids = {}
        self._dy = {}                  # (H, W) -> px the bar sits below its usual row (cropped captures)
        self._miss = 0                 # frames in a row with no bar read
        self._cand, self._cand_dy = 0, None
        self._n = 0
        self._ping = None
        self.digits = load_digits() if load_templates else {}
        self._buttons = load_buttons() if load_templates else []

    # ---- sample positions for one frame size (built once per size)
    def _grid(self, H, W, dy=0):
        """dy: px to move the bottom HUD (bar, poise, dash pills) down; the opponent's poise
        line at the top stays where it is"""
        g = self._grids.get((H, W, dy))
        if g is not None:
            return g
        g = {}
        segw = (BAR_X[1] - BAR_X[0]) / BAR_SEGS
        cx = BAR_X[0] + (np.arange(BAR_SEGS) + 0.5) * segw
        offx = np.array([-0.30, -0.10, 0.10, 0.30]) * segw
        ys = np.linspace(BAR_Y[0], BAR_Y[1], 5)[1:-1]
        bx = (cx[:, None, None] + offx[None, None, :]) * W               # 20,1,4
        by = np.broadcast_to(ys[None, :, None] * H + dy, (BAR_SEGS, len(ys), len(offx)))
        g["bar"] = (np.clip(by.round().astype(np.intp), 0, H - 1).reshape(BAR_SEGS, -1),
                    np.clip(np.broadcast_to(bx, by.shape).round().astype(np.intp), 0, W - 1).reshape(BAR_SEGS, -1))

        def line(x0, x1, y, off, step_px, shift=0):
            n = max(24, int((x1 - x0) * W / step_px))
            xs = np.clip(np.linspace(x0 * W, x1 * W - 1, n).round().astype(np.intp), 0, W - 1)
            o = max(off * H, 2.6)              # >= 2.6 px: on 960-wide video a 6 px line is 2 px tall
            yc = y * H + shift
            rows = np.clip(np.round(np.array([yc, yc - o, yc + o])).astype(np.intp), 0, H - 1)
            return rows, xs
        g["poise"] = line(*POISE_X, POISE_Y, POISE_OFF, 2.0, dy)
        g["opp"] = line(*OPP_X, OPP_Y, 5 / REF_H, 1.0)
        g["dash"] = line(*DASH_X, DASH_Y, DASH_OFF, 1.0, dy)
        gy, gx = np.meshgrid(np.linspace(0.15, 0.85, 9) * H, np.linspace(0.1, 0.9, 16) * W, indexing="ij")
        g["grid"] = (gy.round().astype(np.intp).ravel(), gx.round().astype(np.intp).ravel())
        self._grids[(H, W, dy)] = g
        return g

    def locate(self, frame):
        """Find the blood bar's row on this frame (the HUD sits higher or lower on captures cropped
        to another height, e.g. the 511 / 516 px calibration screenshots). Scans rows near the
        usual place for the "full on the left, empty on the right" pattern. -> dy in px, or None"""
        H, W = frame.shape[:2]
        g = self._grid(H, W)
        xs = g["bar"][1][:, :4]                                          # 20 segments x 4 columns
        y0, y1 = BAR_Y[0] * H, BAR_Y[1] * H
        reach = int(round(LOCATE_REACH * H))
        rows = np.arange(max(0, int(y0) - reach), min(H, int(y1) + reach + 1))
        px = frame[rows[:, None, None], xs[None], :3].astype(np.int16)  # R, 20, 4, 3
        full = ((np.abs(px - np.array(BAR_FULL, np.int16)).max(3) <= BAR_TOL).mean(2) >= BAR_SEG_FULL)
        cf = np.concatenate([np.zeros((len(rows), 1), int), np.cumsum(full, 1)], 1)     # R, 21
        k = np.arange(BAR_SEGS + 1)
        score = cf + (BAR_SEGS - k) - (cf[:, -1:] - cf)
        best_k = BAR_SEGS - np.argmax(score[:, ::-1], 1)
        good = (score.max(1) >= BAR_SEGS - 1) & (best_k >= LOCATE_MIN_SEGS)
        runs = [(a, b) for a, b in _runs(good) if 0.4 <= (b - a) / max(1.0, y1 - y0) <= 1.6]
        if not runs:
            return None
        a, b = max(runs, key=lambda r: r[1] - r[0])
        return int(round((rows[a] + rows[b - 1]) / 2 - (y0 + y1) / 2))

    def read(self, frame, death=None, status=None):
        """frame: RGB uint8 [H, W, 3] (BGR works for everything but colours: pass RGB).
        death / status: optional values from akayuki_vision.FrameReader (merged, not replaced).
        -> dict (see the module docstring)"""
        H, W = frame.shape[:2]
        if (H, W) not in self._dy or self._miss >= LOCATE_EVERY:
            # first frame of this size, or no bar for a while: look for it (bar layout ported from
            # the e661f7a version's Layout.locate). Keep the last offset when it isn't found.
            # A new offset replaces a known one only when found LOCATE_VOTES times in a row (death
            # screens have dark boxes that can look like a bar).
            self._miss = 0
            dy = self.locate(frame)
            if (H, W) not in self._dy:
                self._dy[(H, W)] = dy or 0
            elif dy is not None and dy != self._dy[(H, W)]:
                self._cand = self._cand + 1 if dy == self._cand_dy else 1
                self._cand_dy = dy
                if self._cand >= LOCATE_VOTES:
                    self._dy[(H, W)], self._cand = dy, 0
            else:
                self._cand = 0
        g = self._grid(H, W, self._dy[(H, W)])
        out = {}
        # -- blood bar: 20 x 12 samples, vectorised
        ys, xs = g["bar"]
        px = frame[ys, xs, :3].astype(np.int16)                          # 20, 12, 3
        dev = np.abs(px - np.array(BAR_FULL, np.int16)).max(2)          # 20, 12
        share = (dev <= BAR_TOL).mean(1)                                 # 20
        full = share >= BAR_SEG_FULL
        # best split: segments [0, k) full and [k, 20) not; k = blood level
        cf = np.concatenate([[0], np.cumsum(full)])
        score = cf + ((BAR_SEGS - np.arange(BAR_SEGS + 1)) - (cf[-1] - cf))
        k = int(np.argmax(score[::-1]))                                  # ties -> the highest level
        k = BAR_SEGS - k
        out["blood_score"] = int(score[k])
        out["blood"] = k if (k > 0 and score[k] >= BAR_MIN_SCORE) else (0 if score[0] >= BAR_SEGS else None)
        out["seg_share"] = share
        out["bar_dy"] = self._dy[(H, W)]
        self._miss = 0 if out["blood"] else self._miss + 1
        # -- poise lines: orange, a thin line (rows above/below not orange), centred
        out["poise"] = self._centred_line(frame, g["poise"], POISE_RGB)
        out["poise_opp"] = self._centred_line(frame, g["opp"], OPP_RGB)
        out["staggered"] = bool(out["poise"] is not None and out["poise"] >= 0.97) or status == "staggered"
        out["opp_staggered"] = bool(out["poise_opp"] is not None and out["poise_opp"] >= 0.97)
        # -- dash pills: white thin runs
        rows, xs = g["dash"]
        p = frame[rows[:, None], xs[None, :], :3]
        # a CHARGED pill is white (>= 200). An empty / recharging one is dim grey (~150) and is not
        # counted: checked on the held-out video, where both show side by side. A contrast rule
        # (tried 5 Dec) counted the grey ones and missed white pills over snow.
        white = p.min(2) >= 200
        on = white[0] & ~white[1] & ~white[2]
        full_n = part = 0
        step = (DASH_X[1] - DASH_X[0]) / max(1, len(xs) - 1)
        for a, b in _runs(on):
            ln = (b - a) * step
            if ln >= 0.6 * DASH_LEN:
                full_n += 1
            elif ln >= 0.12 * DASH_LEN:
                part += 1
        out["dashes"] = min(full_n, 3) if (full_n or part) else None
        out["dash_partial"] = part
        # -- whole-frame look: grey (1.4.4 death) / red (1.4.2 death)
        gy, gx = g["grid"]
        s = frame[gy, gx, :3].astype(np.int16)
        out["chroma"] = float(np.median(s.max(1) - s.min(1)))
        out["red"] = float(np.median(s[:, 0] - (s[:, 1] + s[:, 2]) / 2))
        out["grey"] = out["chroma"] < GREY_CHROMA and float(s.mean()) > 25
        out["game"] = self.is_game(frame, out["blood"])
        out["death_vision"] = death
        # -- ping, every PING_EVERY frames
        if self._n % PING_EVERY == 0 and self.digits:
            self._ping = read_number(frame, PING_BOX, "green", self.digits)
        self._n += 1
        out["ping"] = self._ping
        return out

    @staticmethod
    def _centred_line(frame, grid, rgb):
        rows, xs = grid
        p = frame[rows[:, None], xs[None, :], :3].astype(np.int16)
        o = _orange(p, rgb)
        on = o[0] & ~o[1] & ~o[2]
        n = len(xs)
        c = n // 2
        if not on[c - 1:c + 2].any():
            return None if not on.any() else None
        # the run through the middle
        a = c
        while a > 0 and on[a - 1]:
            a -= 1
        b = c
        while b < n - 1 and on[b + 1]:
            b += 1
        left, right = c - a, b - c
        if abs(left - right) > max(3, 0.15 * (left + right)):
            return None                      # not centred: not the poise line
        return min(1.0, (b - a + 1) / n)

    def is_game(self, frame, blood=None):
        """True if Roblox's top-left logo button is there, or the blood bar is readable.
        False: black frames, the desktop / another window (alt-tab), loading screens."""
        if blood:
            return True
        sc = buttons_score(frame, self._buttons)
        return True if sc is None else sc >= BUTTONS_MIN


def load_buttons():
    out = []
    if cv2 is None:
        return out
    for name, box in BUTTONS:
        p = TDIR / name
        if p.exists():
            t = cv2.imread(str(p), 0).astype(np.float32)
            h, w = t.shape
            dy, dx = int(round(BUTTONS_CORE * h)), int(round(BUTTONS_CORE * w))
            # (core of the template, box, full template width): only the inside of the logo is
            # matched, so the background around the button (dark night sky, snow) doesn't count
            out.append((t[dy:h - dy, dx:w - dx], box, w))
    return out


def buttons_score(frame, tmpls, mirrored=False):
    """best NCC of the top-left Roblox logo button with the templates (None without templates).
    mirrored=True looks for it flipped in the top-RIGHT corner (mirrored footage)."""
    if not tmpls or cv2 is None:
        return None
    H, W = frame.shape[:2]
    best = -1.0
    for tmpl, (x0, y0, x1, y1), full_w in tmpls:
        # The buttons keep their place and size from the top-left corner and scale with the WIDTH
        # (the box rows were measured on 2552x1377 / 960x518 frames, the same shape). Scaling the
        # rows by the height put the box off on taller game areas (2552x1432: score 0.43-0.59, so
        # every frame without a readable bar, death screens too, counted as "not the game").
        k = W * REF_H / REF_W                           # px per unit of the box's row fractions
        bw, bh = (x1 - x0) * W, (y1 - y0) * k
        px, py = int(BUTTONS_PAD * bw), int(BUTTONS_PAD * bh)
        if mirrored:
            x0, x1 = 1 - x1, 1 - x0
        reg = frame[max(0, int(y0 * k) - py):min(H, int(y1 * k) + 1 + py),
                    max(0, int(x0 * W) - px):min(W, int(x1 * W) + 1 + px), :3]
        if mirrored:
            reg = reg[:, ::-1]
        gy = cv2.cvtColor(np.ascontiguousarray(reg), cv2.COLOR_RGB2GRAY)
        s = full_w / max(1.0, bw)                       # region scale that makes the button template-sized
        gy = cv2.resize(gy, (max(tmpl.shape[1], round(gy.shape[1] * s)), max(tmpl.shape[0], round(gy.shape[0] * s))),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
        if gy.std() < 15:                    # flat (black / one colour): no button
            continue
        # search a little around the box (small offsets between capture setups)
        best = max(best, float(cv2.matchTemplate(gy, tmpl, cv2.TM_CCOEFF_NORMED).max()))
    return best


# ==== DIGITS: glyph cutting + template matching =============================================
GLYPH_W, GLYPH_H = 12, 16


def text_mask(reg, style):
    """reg: RGB uint8 crop -> bool mask of text pixels in that HUD style"""
    a = reg.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if style == "green":           # ping (87, 214, 92)
        return (g > 110) & (g - r > 45) & (g - b > 45)
    if style == "rating":          # "Rating: 1046" (pale green ~ (170, 230, 140))
        return (g > 150) & (g - b > 45) & (g - r > 15) & (r > 90)
    if style == "gold":            # "+25XP", currency (191, 172, 123)
        return (r > 150) & (g > 110) & (r - b > 45) & (r - g > 8) & (r - g < 75) & (g - b > 25)
    if style == "white":           # banner / feed white text
        return (a.min(2) > 170) & (a.max(2) - a.min(2) < 45)
    if style == "tag":             # name-tag info line "LV 53 - 78 ms - Rating: 1036": dim, any light colour
        gy = a.mean(2)
        return (a.max(2) >= 100) & (gy > np.median(gy) + 45) & (g >= r - 20) & (g >= b)
    if style == "dark":            # death screen "YOU 0 : 2 THEM" (dark grey on grey)
        return a.max(2) < 95
    raise ValueError(style)


def glyphs(mask, min_h=None):
    """bool mask of one text line -> list of (x0, x1, y0, y1) glyph boxes, left to right
    (a glyph = a run of columns with text; letters that touch stay one glyph)"""
    cols = mask.any(0)
    out = []
    for a, b in _runs(cols):
        rows = np.nonzero(mask[:, a:b].any(1))[0]
        if len(rows) == 0:
            continue
        y0, y1 = rows.min(), rows.max() + 1
        if min_h and y1 - y0 < min_h:
            continue
        out.append((a, b, y0, y1))
    return out


def norm_glyph(mask, box, line_h):
    """one glyph -> float [GLYPH_H, GLYPH_W + 1] (bitmap scaled to the LINE height, so '-' and '1'
    keep their shapes; last column = width / line height)"""
    x0, x1, y0, y1 = box
    sub = mask[:, x0:x1].astype(np.float32)
    rows = np.nonzero(sub.any(1))[0]
    top = rows.min()
    sub = sub[top:top + line_h]
    if sub.shape[0] < line_h:
        sub = np.pad(sub, ((0, line_h - sub.shape[0]), (0, 0)))
    side = max(sub.shape)
    pad = np.zeros((line_h, max(line_h, sub.shape[1])), np.float32)
    off = (pad.shape[1] - sub.shape[1]) // 2
    pad[:, off:off + sub.shape[1]] = sub
    im = cv2.resize(pad, (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA)
    return np.concatenate([im.ravel(), [3.0 * (x1 - x0) / max(1, line_h)]])


def load_digits():
    """{style: (labels [n], vectors [n, d])} from assets/templates/hud/digits_<style>.npz"""
    out = {}
    if not TDIR.exists():
        return out
    for p in TDIR.glob("digits_*.npz"):
        d = np.load(p)
        out[p.stem[len("digits_"):]] = (list(d["labels"]), d["vecs"].astype(np.float32))
    return out


def match_glyph(vec, tmpl):
    labels, vecs = tmpl
    a = vec - vec.mean()
    b = vecs - vecs.mean(1, keepdims=True)
    c = (b @ a) / (np.linalg.norm(b, axis=1) * np.linalg.norm(a) + 1e-6)
    j = int(np.argmax(c))
    return labels[j], float(c[j])


def line_glyphs(frame, box, style):
    """crop box of frame -> (mask, glyph boxes, line height) of the bottom-most text line in it"""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    reg = frame[int(y0 * H):int(y1 * H) + 1, int(x0 * W):int(x1 * W) + 1, :3]
    m = text_mask(reg, style)
    rows = np.nonzero(m.sum(1) >= 1)[0]
    if len(rows) == 0:
        return m, [], 0
    # the line = rows of the tallest run
    best = max(_runs(m.sum(1) >= 1), key=lambda ab: ab[1] - ab[0])
    m = m.copy()
    m[:best[0]] = False
    m[best[1]:] = False
    return m, glyphs(m), best[1] - best[0]


def read_number(frame, box, style, digits, min_score=0.6, sep_gap=0.55):
    """The first run of digits in a HUD box (left to right) -> int or None.
    sep_gap: a gap wider than this x line height ends the number ("9 ms": the space before ms)."""
    tm = digits.get(style) or digits.get("any")
    if tm is None or cv2 is None:
        return None
    m, boxes, lh = line_glyphs(frame, box, style)
    if not boxes or lh < 5:
        return None
    s = ""
    prev = None
    for bx in boxes:
        if prev is not None and bx[0] - prev[1] > sep_gap * lh and s:
            break
        lab, sc = match_glyph(norm_glyph(m, bx, lh), tm)
        prev = bx
        if sc < min_score or not lab.isdigit():
            if s:
                break
            continue
        s += lab
    return int(s) if s else None


def text_height(frame, box=PING_BOX, style="green"):
    """height of the ping text as a share of the frame height (None if not found)"""
    m, boxes, lh = line_glyphs(frame, box, style)
    if not boxes:
        return None
    hs = [b[3] - b[2] for b in boxes]
    return float(max(hs)) / frame.shape[0]


def read_score(frame, digits):
    """1v1 banner "YOU a : b NAME" -> (a, b) or None. The banner moves with the name's length,
    so the colon is found first and the digit glyph on each side of it is read."""
    tm = digits.get("white")
    if tm is None or cv2 is None:
        return None
    m, boxes, lh = line_glyphs(frame, SCORE_BOX, "white")
    if len(boxes) < 3 or lh < 6:
        return None
    labs = [match_glyph(norm_glyph(m, b, lh), tm) for b in boxes]
    dig = (list(tm[0]), tm[1])
    keep = [j for j, l in enumerate(tm[0]) if l.isdigit()]
    dig = ([tm[0][j] for j in keep], tm[1][keep])
    for j in range(1, len(boxes) - 1):
        lab, sc = labs[j]
        bw = boxes[j][1] - boxes[j][0]
        if lab != ":" or sc < 0.6 or bw > 0.4 * lh:
            continue
        a, sa = match_glyph(norm_glyph(m, boxes[j - 1], lh), dig)
        b, sb = match_glyph(norm_glyph(m, boxes[j + 1], lh), dig)
        if min(sa, sb) >= 0.6:
            return int(a), int(b)
    return None


TAG_REGION = (0.05, 0.10, 0.95, 0.85)        # where enemy name tags can be (world area)


def read_tag_ratings(frame, digits, min_px=8):
    """1v1 ratings on enemy name tags (1.4.3+: "LV 53 - 78 ms - Rating: 1036", dim light text
    under the name) -> list of (x, y, rating), screen fractions. Scans overlapping vertical slices
    (a tag line is short; full-width rows would merge it with scenery). Native-resolution frames
    only: on the 960-wide videos the tag text is ~4 px tall (below min_px) and nothing is returned.
    NOT WORKING YET: on the one native example (raw_20261202_191503 frame 600, night) the tag
    text is 9 px tall and dim, it breaks into fragments and nothing is read. Needs templates cut
    from more native tags (record a 1v1 at 2560x1440) before it can be trusted."""
    tm = digits.get("any")
    if tm is None or cv2 is None:
        return []
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = TAG_REGION
    out = []
    sw = 0.16
    for sx in np.arange(x0, x1 - sw / 2, sw / 2):
        ox, oy = int(sx * W), int(y0 * H)
        reg = frame[oy:int(y1 * H), ox:int(min(x1, sx + sw) * W), :3]
        m = text_mask(reg, "tag")
        for a, b in _runs(m.sum(1) >= 2):
            lh = b - a
            if not min_px <= lh <= 0.022 * H:
                continue
            line = np.zeros_like(m)
            line[a:b] = m[a:b]
            boxes = glyphs(line)
            words, cur = [], []
            for bx in boxes:
                if cur and bx[0] - cur[-1][1] > 0.45 * lh:
                    words.append(cur)
                    cur = []
                cur.append(bx)
            if cur:
                words.append(cur)
            if len(words) < 2:
                continue
            # "Rating: 1036": the last word is all digits (3-4), the one before ends with ':'
            wd = words[-1]
            labs = [match_glyph(norm_glyph(line, bx, lh), tm) for bx in wd]
            digs = "".join(l for l, sc in labs if l.isdigit() and sc >= 0.55)
            prev = [match_glyph(norm_glyph(line, bx, lh), tm)[0] for bx in words[-2][-2:]]
            if 3 <= len(digs) <= 4 and len(digs) == len(wd) and ":" in prev:
                cx = (ox + (wd[0][0] + wd[-1][1]) / 2) / W
                cy = (oy + (a + b) / 2) / H
                if not any(abs(cx - o[0]) < 0.02 and abs(cy - o[1]) < 0.01 for o in out):
                    out.append((round(cx, 4), round(cy, 4), int(digs)))
    return out


# ==== BLOOD EVENTS ==========================================================================
class BloodEvents:
    """Turns per-frame blood readings into wound / death events (docs/game_notes.md):
       bleed_start      the steady bar starts falling (wound 1); while bleeding, a lost-segment
                        interval < RATE_JUMP x the median of the earlier ones = another wound
       killed_outright  the bar vanishes (death screen) while it was still above BLED_OUT_MAX
       bled_out         the bar vanishes / empties at BLED_OUT_MAX or below
    The time of a bleed_start is when the right-most full segment STARTED to fade (segments fade
    out over a few frames), not when it finally counted as lost.
    update(t, reading) -> list of new events (dicts with t, kind, side, level, wound)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "unknown"           # unknown / steady / bleeding / gone
        self.ref = None                  # steady level / current level while bleeding
        self.hist = deque(maxlen=SMOOTH_N)
        self.below_since = None          # first time the smoothed level was below ref
        self.fade_since = None           # first time the boundary segment started fading
        self.drops = []                  # times each segment was lost during this bleed
        self.wounds = 0
        self.gone_since = None
        self.last_level = None           # last smoothed level while the bar was there
        self.last_t = None
        self.look = 0                    # death look (grey / red) frames while gone
        self.up_since = None
        self.rates = []                  # (segments per s) of finished bleeds: measured drain rates

    def _ev(self, t, kind, **kw):
        e = {"t": round(float(t), 3), "kind": kind, "side": "taken", "level": self.last_level}
        e.update(kw)
        return e

    def update(self, t, r):
        ev = []
        if not r.get("game", True):
            return ev                    # cut / non-game frame: no evidence either way
        lv = r.get("blood")
        look = bool(r.get("grey")) or r.get("red", 0) > RED_TINT or (r.get("death_vision") or 0) >= 0.5
        if look:
            lv = None                    # death screen (grey 1.4.4 / red 1.4.2): its bar ghosts aren't blood
        if lv is None or lv == 0:
            # bar gone (or empty)
            if self.gone_since is None:
                self.gone_since = t
                self.look = 0
            if look:
                self.look += 1
            if self.state in ("steady", "bleeding") and t - self.gone_since >= ABSENT_S:
                L = self.last_level
                if self.look >= 2 or (L is not None and L <= BLED_OUT_MAX):
                    kind = "bled_out" if L is not None and L <= BLED_OUT_MAX else "killed_outright"
                    ev.append(self._ev(self.gone_since, kind, wound=self.wounds))
                    if self.state == "bleeding":
                        self._close_bleed()
                self.state = "gone"
                self.hist.clear()
            return ev
        self.gone_since = None
        self.hist.append(lv)
        Lm = int(np.median(self.hist))
        share = r.get("seg_share")
        if self.state in ("unknown", "gone"):
            if len(self.hist) >= 3 and max(self.hist) - min(self.hist) <= 1 and                     (self.state == "unknown" or min(self.hist) >= RESPAWN_MIN):
                self.state, self.ref = "steady", Lm
                self.wounds, self.drops, self.below_since, self.fade_since = 0, [], None, None
            self.last_level = Lm
            return ev
        # fade onset of the right-most full segment
        if share is not None and self.ref and self.ref >= 1:
            fading = share[self.ref - 1] < 1.0 - ONSET_DEV
            if fading and self.fade_since is None:
                self.fade_since = t
            elif not fading and Lm >= self.ref:
                self.fade_since = None
        if Lm > self.ref:
            self.up_since = self.up_since or t
            if Lm >= self.ref + REFILL and t - self.up_since >= REFILL_S:
                if self.state == "bleeding":
                    self._close_bleed()
                self.state, self.ref, self.wounds, self.drops = "steady", Lm, 0, []
                self.fade_since = self.below_since = None
        else:
            self.up_since = None
        if Lm < self.ref:
            self.below_since = self.below_since or t
            if t - self.below_since >= DROP_PERSIST or self.ref - Lm >= 2:
                onset = self.fade_since if self.fade_since is not None and self.fade_since <= self.below_since \
                    else self.below_since
                if self.state == "steady":
                    self.wounds = 1
                    self.state = "bleeding"
                    ev.append(self._ev(onset, "bleed_start", wound=1, level=self.ref))
                    self.drops = [onset] * (self.ref - Lm)
                else:
                    new = [self.below_since] * (self.ref - Lm)
                    gaps = np.diff(self.drops) if len(self.drops) >= 2 else []
                    gaps = [g for g in gaps if g > 0]
                    if len(gaps) >= RATE_MIN_DROPS - 1:
                        cur = self.below_since - self.drops[-1]
                        if cur < RATE_JUMP * float(np.median(gaps[-6:])):
                            self.wounds += 1
                            ev.append(self._ev(self.below_since, "bleed_start", wound=self.wounds, level=self.ref))
                            self.drops = []        # rate measured afresh for the new wound total
                    self.drops += new
                self.ref = Lm
                self.below_since = None
                self.fade_since = None
        else:
            self.below_since = None
        self.last_level = Lm
        self.last_t = t
        return ev

    def _close_bleed(self):
        if len(self.drops) >= 3 and self.drops[-1] > self.drops[0]:
            self.rates.append((len(self.drops) - 1) / (self.drops[-1] - self.drops[0]))


# ==== EVENT FEED (offline): line finder + word-template OCR + fuzzy grammar + voting =========
FEED_REGION = (0.55, 0.12, 0.995, 0.80)      # right side; lines are right-aligned near x 0.955
FEED_LH = (0.011, 0.030)                     # line (text) height, share of the frame height
FEED_RIGHT = 0.90                            # a feed line ends right of this
WORD_W, WORD_H = 48, 16
WORD_GAP = 0.22                              # column gaps up to this x line height are inside a word
VERBS = {"Killed": "kill", "Severed": "sever", "Wounded": "wound", "Stabbed": "stab", "Assist": "assist",
         "Grazed": "graze", "Slashed": "slash"}
PARTS = ("left", "right", "arm", "leg", "head", "chest", "torso", "body")
XP_RATIO = (2.4, 7.5)                        # width / height of "+8XP" .. "+400XP"
DEBUG_FEED = False
XP_UPRIGHT = 0.30                            # share of its columns reaching cap top to baseline
BAND_H = 20                                  # line bands are scaled so the gold "+NXP" is this tall


FEED_CAP = 22 / REF_H                        # cap height of feed text at TEXT SIZE 100% (measured)


def line_band(frame, ln):
    """grey image of one feed line (whole width of the feed region up to the line's right end),
    scaled so the text's cap height is BAND_H px. The scale comes from the frame height (text size
    is fixed at 100%), not from the line, so broken-up small text can't change it. -> (band, scale)"""
    H = frame.shape[0]
    cap = FEED_CAP * H
    sc = BAND_H / cap
    yc = int(round(ln["y"] * H))
    A, B = max(0, int(yc - 0.9 * cap)), min(H, int(yc + 1.0 * cap) + 1)
    x1 = int(round(ln["right"] * frame.shape[1])) + 2
    sub = frame[A:B, ln["ox"]:x1, :3].astype(np.float32).mean(2)
    if sub.size == 0:
        return None, sc
    band = cv2.resize(sub, (max(1, int(round(sub.shape[1] * sc))), max(1, int(round(sub.shape[0] * sc)))),
                      interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    return band, sc


def feed_masks(reg):
    a = reg.astype(np.int16)
    mx, mn = a.max(2), a.min(2)
    white = (mn > 165) & (mx - mn < 45)
    gold = text_mask(reg, "gold")
    name = (mx > 120) & (mx - mn > 45) & ~gold & ~white
    return white, gold, name


def norm_word(mask, x0, x1, lh):
    sub = mask[:, x0:x1].astype(np.float32)
    im = cv2.resize(sub, (WORD_W, WORD_H), interpolation=cv2.INTER_AREA)
    return np.concatenate([im.ravel(), [4.0 * (x1 - x0) / max(1, lh)]])


def feed_lines(frame):
    """Your own feed lines = the ones ending in gold "+NXP" (other players' lines carry none).
    -> list of {"y", "lh", "right", "words": [{"x0", "x1", "col", "mask"}]} (words left to right,
    the gold XP last; y as a share of the frame height). Anchored on the gold word: its rows give
    the line band, then words are collected leftwards until a gap wider than 1.5 line heights."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = FEED_REGION
    ox, oy = int(x0 * W), int(y0 * H)
    reg = frame[oy:int(y1 * H), ox:int(x1 * W), :3]
    white, gold, name = feed_masks(reg)
    rx = int((FEED_RIGHT - x0) * W)                # gold must reach right of this
    gright = gold[:, rx:]
    lines = []
    for a, b in _runs(gright.sum(1) >= 1):
        lh = b - a
        if not FEED_LH[0] * H * 0.6 <= lh <= FEED_LH[1] * H:
            continue
        pad = max(1, int(round(0.25 * lh)))
        A, B = max(0, a - pad), min(gold.shape[0], b + pad)
        gcols = gold[a:b].any(0)
        gx = np.nonzero(gcols[rx:])[0] + rx
        gx1 = int(gx.max()) + 1
        # gold word: walk left from its right end over gaps < 0.6 lh
        gx0 = gx1 - 1
        gap = 0
        j = gx1 - 1
        while j >= 0:
            if gcols[j]:
                gx0, gap = j, 0
            else:
                gap += 1
                if gap > (max(3, 0.6 * lh) if lh >= 10 else max(4, 1.0 * lh)):
                    break
            j -= 1
        # the gold word must look like "+NXP": capitals and digits standing on one baseline
        # (gold player names have lower-case letters; fairy lights are blobs)
        gsub = gold[a:b, gx0:gx1]
        gr = np.nonzero(gsub.any(1))[0]
        gh = gr.max() - gr.min() + 1
        ratio = (gx1 - gx0) / max(1, gh)
        c = gsub.any(0)
        tops = np.argmax(gsub, 0)
        bots = gsub.shape[0] - 1 - np.argmax(gsub[::-1], 0)
        tol = max(1, round(0.2 * gh))
        upright = (c & (tops <= gr.min() + tol) & (bots >= gr.max() - tol)).sum() / max(1, c.sum())
        small = gh < 10                      # 960-wide video: compressed, letters break up
        lo, hi = (1.2, 9.0) if small else XP_RATIO
        if not lo <= ratio <= hi or (not small and upright < XP_UPRIGHT):
            if DEBUG_FEED:
                print("feed: gold rejected", round((oy + a) / H, 3), gh, round(ratio, 2), round(upright, 2))
            continue
        txt = (white | name)[A:B]
        cols = txt.any(0)
        cols[gx0:] = False
        words = []
        right_edge = gx0
        for ra, rb in _runs(cols)[::-1]:
            if right_edge - rb > 1.5 * lh:
                break
            if words and words[0][0] - rb <= max(2.5, WORD_GAP * lh):
                words[0] = (ra, words[0][1])
            else:
                words.insert(0, (ra, rb))
            right_edge = ra
        ws = []
        for wa, wb in words:
            cw = [int(white[A:B, wa:wb].sum()), int(name[A:B, wa:wb].sum())]
            col = "white" if cw[0] >= cw[1] else "name"
            ws.append({"x0": wa, "x1": wb, "col": col, "mask": (white if col == "white" else name)[A:B, wa:wb]})
        ws.append({"x0": gx0, "x1": gx1, "col": "gold", "mask": gold[A:B, gx0:gx1]})
        lines.append({"y": (oy + (a + b) / 2) / H, "lh": lh, "words": ws, "right": (ox + gx1) / W,
                      "band": (oy + A, oy + B), "ox": ox})
    return lines


def load_words():
    """feed word templates (assets/templates/hud/feed_words.npz, cut from your frames at BAND_H
    scale: native 2552-wide and 960-wide versions) -> list of (label, image)"""
    p = TDIR / "feed_words.npz"
    if not p.exists():
        return []
    d = np.load(p)
    return [(str(l), d["ims"][j, :, :int(d["widths"][j])].astype(np.float32)) for j, l in enumerate(d["labels"])]


VERB_MIN = 0.55                              # word-template score to accept a verb / body part
PART_MIN = 0.75
VOTES = 6                                    # a line is parsed in at most this many frames


def _first_word(band, x, w):
    """True if nothing as bright as the word at x..x+w is in the 1.2 x BAND_H before it
    (white text; coloured names are darker in grey, so "A killed B" fails on A only if A is white)"""
    if x < 4:
        return True
    word = band[:, x:x + w]
    level = 0.8 * float(np.percentile(word, 97))
    before = band[:, max(0, x - int(1.2 * BAND_H)):max(0, x - 2)]
    return before.size == 0 or float(np.percentile(before, 99)) < level


def parse_line(band, words):
    """fuzzy match of one own feed line: best place of every word template in the band ->
    {"verb", "verb_score", "kind", "side_lr", "part"} (verb None if nothing scored VERB_MIN)"""
    best = {}
    wsize = {}
    for lab, im in words:
        wsize[lab] = im.shape[1]
        if band.shape[0] < im.shape[0] or band.shape[1] < im.shape[1]:
            continue
        r = cv2.matchTemplate(band, im, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best.get(lab, (-1, 0))[0]:
            best[lab] = (float(mx), loc[0])
    # the verb must be the line's FIRST word ("Quest done: Wound fighters ..." and
    # "A killed B" have it further right)
    verbs = [(best[v][0], v) for v in VERBS if v in best]
    verb, vs = None, 0.0
    if verbs:
        vs, verb = max(verbs)
        if vs < VERB_MIN or not _first_word(band, best[verb][1], wsize[verb]):
            verb = None
    vx = best[verb][1] if verb else -1

    def pick(cands):
        c = [(best[w][0], w) for w in cands if w in best and best[w][0] >= PART_MIN and best[w][1] > vx]
        return max(c)[1] if c else None
    kind = VERBS.get(verb, "xp")
    limb = kind in ("sever", "wound", "stab", "graze", "slash")      # only these name a body part
    return {"verb": verb, "verb_score": round(vs, 3), "kind": kind,
            "side_lr": pick(("left", "right")) if limb else None,
            "part": pick(("arm", "leg", "body", "head", "chest", "torso")) if limb else None}


def read_xp(frame, ln, digits):
    """the number in the line's gold "+NXP" word (None if unreadable)"""
    tm = digits.get("any")
    if tm is None:
        return None
    m = ln["words"][-1]["mask"]
    rows = np.nonzero(m.any(1))[0]
    if len(rows) < 5:
        return None
    lh = int(rows.max() - rows.min() + 1)
    if lh < 10:                       # 960-wide videos: too small for the glyph templates
        return None
    s = ""
    for bx in glyphs(m):
        lab, sc = match_glyph(norm_glyph(m, bx, lh), tm)
        if lab.isdigit() and sc >= 0.55:
            s += lab
        elif s:
            break
    return int(s) if s else None


class FeedReader:
    """Offline: frames -> own feed events, with voting across the frames a line is visible.
    feed(t, frame) every frame (or every 2nd); finish() at the end; events in .events."""
    GONE = 0.7                       # s unseen before a line's track is closed
    MIN_SEEN = 3                     # frames a line must be read in to count
    DY = (-0.07, 0.012)              # a line moves up (new lines push it) by at most this per step

    def __init__(self):
        self.words = load_words()
        self.digits = load_digits()
        self.tracks = []
        self.events = []
        self.unread = 0

    def feed(self, t, frame):
        lines = feed_lines(frame)
        seen = set()
        for ln in sorted(lines, key=lambda l: -l["y"]):
            best, bd = None, 9
            for k, tr in enumerate(self.tracks):
                if k in seen or tr["closed"]:
                    continue
                dy = ln["y"] - tr["y"]
                if self.DY[0] <= dy <= self.DY[1] and abs(dy) < bd:
                    best, bd = k, abs(dy)
            p = None
            if best is None or self.tracks[best]["parsed"] < VOTES:
                band, _ = line_band(frame, ln)
                if band is None or band.shape[1] < 20:
                    continue
                p = parse_line(band, self.words)
                if best is not None:
                    top = self.tracks[best]["votes"].most_common(1)
                    if p["verb"] and top and top[0][0] and top[0][0] != p["verb"] and top[0][1] >= 3:
                        best = None          # clearly another line in that place
            if best is None:
                tr = {"t0": t, "y": ln["y"], "votes": _Counter(), "parts": _Counter(), "sides": _Counter(),
                      "xps": _Counter(), "n": 0, "parsed": 0, "closed": False}
                self.tracks.append(tr)
                best = len(self.tracks) - 1
            tr = self.tracks[best]
            seen.add(best)
            tr["y"], tr["t1"], tr["n"] = ln["y"], t, tr["n"] + 1
            if p is not None:
                tr["parsed"] += 1
                tr["votes"][p["verb"]] += 1
                if p["part"]:
                    tr["parts"][p["part"]] += 1
                if p["side_lr"]:
                    tr["sides"][p["side_lr"]] += 1
                xp = read_xp(frame, ln, self.digits)
                if xp is not None:
                    tr["xps"][xp] += 1
        for tr in self.tracks:
            if not tr["closed"] and t - tr.get("t1", tr["t0"]) > self.GONE:
                self._close(tr)
        self.tracks = [tr for tr in self.tracks if not tr["closed"]]

    def _close(self, tr):
        tr["closed"] = True
        if tr["n"] < self.MIN_SEEN:
            return
        verbs = [(c, v) for v, c in tr["votes"].items() if v]
        verb = max(verbs)[1] if verbs else None
        if verb is None or tr["votes"][verb] < max(1, tr["parsed"] // 3):
            self.unread += 1                 # a gold line whose first word never matched a verb
            return
        part = tr["parts"].most_common(1)[0][0] if tr["parts"] else None
        side = tr["sides"].most_common(1)[0][0] if tr["sides"] else None
        xp = tr["xps"].most_common(1)[0][0] if tr["xps"] else None
        kind = VERBS.get(verb, "xp")
        e = {"t": round(float(tr["t0"]), 3), "kind": kind, "side": "dealt" if kind != "assist" else "assist",
             "verb": verb, "part": (f"{side} {part}" if side and part else part), "xp": xp,
             "frames": tr["n"], "votes": {str(k): v for k, v in tr["votes"].items()}}
        # a re-read of the same line (it faded and came back) within 1.5 s: keep the first
        for o in self.events[::-1]:
            if e["t"] - o["t"] > 1.5:
                break
            if o["kind"] == e["kind"] and o.get("part") == e.get("part") and o.get("xp") == e.get("xp"):
                return
        self.events.append(e)

    def finish(self):
        for tr in self.tracks:
            if not tr["closed"]:
                self._close(tr)
        self.tracks = []
        self.events.sort(key=lambda e: e["t"])
        return self.events


from collections import Counter as _Counter  # noqa: E402


# ==== OFFLINE: whole videos ==================================================================
ROW_DTYPE = [("t", "f8"), ("game", "i1"), ("blood", "i1"), ("poise", "f4"), ("poise_opp", "f4"),
             ("dashes", "i1"), ("staggered", "i1"), ("opp_staggered", "i1"), ("ping", "i2"),
             ("score_you", "i1"), ("score_them", "i1"), ("grey", "i1"), ("red", "f4")]
TAKEN_KINDS = ("bleed_start", "killed_outright")             # each is a hit you took
DEALT_KINDS = ("kill", "sever", "wound", "stab", "graze", "slash", "xp")   # each is a hit you landed
CUT_GAP = 1.0                         # s between recorded frames = a cut in the footage


def video_times(path, n=None):
    """the recorder's .times.npy next to the video (seconds, any clock) or frame index / fps"""
    path = pathlib.Path(path)
    for p in (path.with_suffix(".times.npy"), path.parent / (path.stem + ".times.npy")):
        if p.exists():
            return np.load(p).astype(np.float64)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = n or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return np.arange(n) / fps


def iter_frames(path, times, step=1):
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while i < len(times):
            if i % step:
                if not cap.grab():
                    return
                i += 1
                continue
            ok, f = cap.read()
            if not ok:
                return
            yield i, float(times[i]), np.ascontiguousarray(f[..., ::-1])
            i += 1
    finally:
        cap.release()


def footage_check(path, samples=40, post=None):
    """mirrored / cut / text-size check of a video -> dict. mirrored: Roblox's logo button is
    found flipped in the top-RIGHT corner more often than in the top-left. cuts: gaps of more than
    CUT_GAP s in the frame times, and runs of non-game frames (black, desktop, alt-tab)."""
    times = video_times(path)
    n = len(times)
    tm = load_buttons()
    digits = load_digits()
    cap = cv2.VideoCapture(str(path))
    left = right = 0
    heights = []
    W = H = None
    for i in np.linspace(0, n - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        rgb = f[..., ::-1]
        H, W = rgb.shape[:2]
        a, b = buttons_score(rgb, tm), buttons_score(rgb, tm, mirrored=True)
        left += a is not None and a >= BUTTONS_MIN and a >= b
        right += b is not None and b >= BUTTONS_MIN and b > a       # the logo's core can also fit other icons
        if W >= 1600:
            h = text_height(rgb)
            if h is not None and read_number(rgb, PING_BOX, "green", digits) is not None:
                heights.append(h)
    cap.release()
    gaps = np.diff(times)
    cuts = [(round(float(times[j] - times[0]), 2), round(float(gaps[j]), 2)) for j in np.nonzero(gaps > CUT_GAP)[0]]
    res = {"video": pathlib.Path(path).name, "frames": n, "size": [W, H], "mirrored": bool(right > left),
           "logo_left": int(left), "logo_right": int(right), "time_cuts": cuts}
    if heights:
        ratio = float(np.median(heights)) / DIGIT_H
        res["text_size_est"] = round(100 * ratio)
        res["text_size_ok"] = abs(ratio - 1) <= TEXT_SIZE_TOL
        if not res["text_size_ok"] and post:
            post(f"WARNING: in-game text size looks like {res['text_size_est']}%, not 100% "
                 f"(HUD text readers assume 100%; set TEXT SIZE 100%)")
    else:
        res["text_size_est"] = None       # 960-wide video: ping text too small to measure
    if res["mirrored"] and post:
        post("WARNING: this footage looks mirrored (Roblox's buttons are top-right): skipped")
    return res


def read_video(path, feed=True, post=print, step=1, save=True):
    """Every frame of a video through the HUD readers -> {"rows", "events", "footage", "drain_rates"}.
    Mirrored footage is skipped (no rows, no events). Non-game frames get game=0 and never
    produce events. Events: blood (side "taken") and own feed lines (side "dealt" / "assist")."""
    path = pathlib.Path(path)
    fc = footage_check(path, post=post)
    if fc["mirrored"]:
        return {"rows": np.zeros(0, ROW_DTYPE), "events": [], "footage": fc, "skipped": "mirrored"}
    times = video_times(path)
    hud = HudReader()
    be = BloodEvents()
    fr = FeedReader() if feed else None
    rows, events = [], []
    t0 = float(times[0])
    score = (-1, -1)
    last_t = None
    w0 = time.perf_counter()
    for i, t, rgb in iter_frames(path, times, step):
        if last_t is not None and t - last_t > CUT_GAP:
            be.reset()                    # a cut: don't join what came before and after
        last_t = t
        r = hud.read(rgb)
        for e in be.update(t, r):
            e["t_abs"], e["t"] = e["t"], round(e["t"] - t0, 3)
            events.append(e)
        if fr is not None and r["game"]:
            fr.feed(t, rgb)
        if i % 15 == 0 and r["game"]:
            sc = read_score(rgb, hud.digits)
            if sc is not None:
                score = sc
        po, pp = r["poise"], r["poise_opp"]
        rows.append((t - t0, int(r["game"]), -1 if r["blood"] is None else r["blood"],
                     np.nan if po is None else po, np.nan if pp is None else pp,
                     -1 if r["dashes"] is None else r["dashes"], int(r["staggered"]), int(r["opp_staggered"]),
                     -1 if r["ping"] is None else r["ping"], score[0], score[1], int(r["grey"]), r["red"]))
        if post and i and i % 3000 == 0:
            post(f"  {i}/{len(times)} frames, {i / (time.perf_counter() - w0):.0f}/s")
    if fr is not None:
        for e in fr.finish():
            e["t_abs"], e["t"] = e["t"], round(e["t"] - t0, 3)
            events.append(e)
    events.sort(key=lambda e: e["t"])
    res = {"rows": np.array(rows, ROW_DTYPE), "events": events, "footage": fc,
           "drain_rates": [round(r, 3) for r in be.rates]}
    if save:
        np.savez_compressed(path.with_name(path.stem + ".hud.npz"), rows=res["rows"])
        path.with_name(path.stem + ".hud_events.json").write_text(json.dumps(
            {"footage": fc, "drain_rates_seg_per_s": res["drain_rates"], "events": events}, indent=1, default=float))
    return res


def events_from_rows(rows):
    """re-run the blood events on stored rows (a .hud.npz) without decoding the video again.
    Same logic as read_video, except bleed_start times are when the level dropped (the per-
    segment fade onset isn't stored), so they can be a few frames later."""
    be = BloodEvents()
    out, last = [], None
    for row in rows:
        t = float(row["t"])
        if last is not None and t - last > CUT_GAP:
            be.reset()
        last = t
        r = {"game": bool(row["game"]), "blood": None if row["blood"] < 0 else int(row["blood"]),
             "grey": bool(row["grey"]), "red": float(row["red"])}
        out += be.update(t, r)
    return out, be.rates


def hits(events, side):
    """the events that count as a hit taken ("taken") or landed ("dealt")"""
    kinds = TAKEN_KINDS if side == "taken" else DEALT_KINDS
    return [e for e in events if e["kind"] in kinds and e["side"] in (side, "taken" if side == "taken" else "dealt")]


def load_truth(csv_path):
    """hand-checked events: CSV with a header time,kind,side (time = s since the video start)"""
    import csv
    out = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            out.append({"t": float(row["time"]), "kind": row.get("kind", "").lower(), "side": row.get("side", "").lower()})
    return out


TRUTH_NOT_HITS = ("bled_out", "death", "assist", "respawn", "note")


FEED_LAG = 10.0       # s: a feed line may come this long AFTER the hit (1.4.2 posts a victim's wound /
                      # sever lines together when they die: held-out session, frames 4613-4616)


def score_events(pred, truth, minutes, tol=0.5, feed_lag=FEED_LAG):
    """greedy one-to-one matching per side -> table rows. Taken: |pred - truth| <= tol.
    Dealt: pred in [truth - tol, truth + feed_lag] (feed lines can lag the cut), nearest first."""
    table = {}
    for side in ("taken", "dealt"):
        P = sorted(e["t"] for e in hits(pred, side))
        T = sorted(e["t"] for e in truth if e["side"] == side and e["kind"] not in TRUTH_NOT_HITS)
        used = set()
        found, errs = 0, []
        hi = tol if side == "taken" else feed_lag
        for t in T:
            c = [(abs(p - t), j) for j, p in enumerate(P) if j not in used and -tol <= p - t <= hi]
            if c:
                d, j = min(c)
                used.add(j)
                found += 1
                errs.append(P[j] - t)
        false = len(P) - len(used)
        table[side] = {"truth": len(T), "found": found, "recall": round(found / len(T), 3) if T else None,
                       "false": false, "false_per_min": round(false / max(minutes, 1e-6), 2),
                       "median_abs_err_s": round(float(np.median(np.abs(errs))), 3) if errs else None,
                       "pass": bool(T) and found / len(T) >= 0.9 and false / max(minutes, 1e-6) <= 1.0}
    return table


def _print_events(evs, n=80):
    for e in evs[:n]:
        extra = {k: v for k, v in e.items() if k not in ("t", "kind", "side", "t_abs", "votes")}
        print(f"  {e['t']:8.2f}  {e['kind']:<16}{e['side']:<8}{extra}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("read", help="read a whole video; writes <stem>.hud.npz and .hud_events.json")
    a1.add_argument("video", nargs="+")
    a1.add_argument("--no-feed", action="store_true")
    a2 = sub.add_parser("check", help="accuracy vs hand-checked events (time,kind,side)")
    a2.add_argument("video", nargs="+")
    a2.add_argument("--events", help="CSV (default: <video stem>_events.csv next to the video)")
    a2.add_argument("--tol", type=float, default=0.5, help="s for hits taken (and dealt lines that come early)")
    a2.add_argument("--feed-lag", type=float, default=FEED_LAG, help="s a dealt feed line may come after the hit")
    a3 = sub.add_parser("image", help="what the live readers see in one frame (PNG/JPG)")
    a3.add_argument("image", nargs="+")
    a4 = sub.add_parser("footage", help="mirrored / cut / text-size check")
    a4.add_argument("video", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "image":
        p = " ".join(a.image)
        rgb = cv2.imread(p)[..., ::-1].copy()
        h = HudReader()
        r = h.read(rgb)
        r.pop("seg_share")
        print(json.dumps(r, default=str, indent=1))
        print("score:", read_score(rgb, h.digits), " rating:", read_number(rgb, RATING_BOX, "rating", h.digits),
              " tag ratings:", read_tag_ratings(rgb, h.digits))
        fr = FeedReader()
        for ln in feed_lines(rgb):
            band, _ = line_band(rgb, ln)
            if band is not None:
                print("feed line", round(ln["y"], 3), parse_line(band, fr.words), "xp", read_xp(rgb, ln, fr.digits))
        return
    video = " ".join(a.video)
    if a.cmd == "footage":
        print(json.dumps(footage_check(video, post=print), indent=1))
        return
    if a.cmd == "read":
        res = read_video(video, feed=not a.no_feed)
        print(f"{len(res['rows'])} frames, {len(res['events'])} events; drain rates (segments/s): {res['drain_rates']}")
        _print_events(res["events"], 200)
        return
    vp = pathlib.Path(video)
    csv_path = pathlib.Path(a.events) if a.events else vp.with_name(vp.stem + "_events.csv")
    if not csv_path.exists():
        print(f"No hand-checked events at {csv_path}.\nWrite them with:  python tools/hud_handcheck.py \"{video}\"\n"
              f"The accuracy check is waiting on that file.")
        return 2
    res = read_video(video)
    truth = load_truth(csv_path)
    rows = res["rows"]
    minutes = float(rows["game"].sum()) / max(1, len(rows)) * (rows["t"][-1] - rows["t"][0]) / 60 if len(rows) else 0
    table = score_events(res["events"], truth, minutes, a.tol, a.feed_lag)
    print(f"\n{vp.name}: {minutes:.1f} game minutes; taken +/-{a.tol} s, dealt -{a.tol}..+{a.feed_lag} s")
    print(f"{'':8}{'truth':>7}{'found':>7}{'recall':>8}{'false':>7}{'false/min':>11}{'|err| s':>9}  pass (>=90%, <=1/min)")
    for side, s in table.items():
        print(f"{side:8}{s['truth']:>7}{s['found']:>7}{str(s['recall']):>8}{s['false']:>7}{s['false_per_min']:>11}"
              f"{str(s['median_abs_err_s']):>9}  {s['pass']}")
    out = vp.with_name(vp.stem + ".hud_check.json")
    out.write_text(json.dumps({"table": table, "minutes": minutes, "tol": a.tol}, indent=1))
    return 0 if all(s["pass"] for s in table.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
