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
BUTTONS_BOX = (0.0, 0.0, 0.068, 0.052)       # Roblox's top-left buttons (logo, menu, mic): game / mirror check
DIGIT_H = 14 / REF_H                         # cap height of the ping digits at TEXT SIZE 100%
TEXT_SIZE_TOL = 0.15                         # warn when the measured text height differs more than this
GREY_CHROMA = 10                             # death screen (1.4.4): the whole frame turns grey
RED_TINT = 25                                # death (1.4.2 footage): the whole frame turns red
# ==== EVENT TIMING (measured on the clips; see docs/hud.md) ================================
SMOOTH_N = 5                                 # median of the last N bar readings
DROP_PERSIST = 0.25                          # s below the steady level before it counts as a drop
ONSET_DEV = 0.25                             # a segment counts as "starting to fade" below this full-share... (1 - share)
ABSENT_S = 0.4                               # s without a bar before it counts as gone (flash frames are 3-4 frames)
REFILL = 2                                   # segments up = refilled (respawn)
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
        self._n = 0
        self._ping = None
        self.digits = load_digits() if load_templates else {}
        self._buttons = None
        if load_templates and cv2 is not None and (TDIR / "roblox_buttons.png").exists():
            self._buttons = cv2.imread(str(TDIR / "roblox_buttons.png"), 0).astype(np.float32)

    # ---- sample positions for one frame size (built once per size)
    def _grid(self, H, W):
        g = self._grids.get((H, W))
        if g is not None:
            return g
        g = {}
        segw = (BAR_X[1] - BAR_X[0]) / BAR_SEGS
        cx = BAR_X[0] + (np.arange(BAR_SEGS) + 0.5) * segw
        offx = np.array([-0.30, -0.10, 0.10, 0.30]) * segw
        ys = np.linspace(BAR_Y[0], BAR_Y[1], 5)[1:-1]
        bx = (cx[:, None, None] + offx[None, None, :]) * W               # 20,1,4
        by = np.broadcast_to(ys[None, :, None] * H, (BAR_SEGS, len(ys), len(offx)))
        g["bar"] = (np.clip(by.round().astype(np.intp), 0, H - 1).reshape(BAR_SEGS, -1),
                    np.clip(np.broadcast_to(bx, by.shape).round().astype(np.intp), 0, W - 1).reshape(BAR_SEGS, -1))

        def line(x0, x1, y, off, step_px):
            n = max(24, int((x1 - x0) * W / step_px))
            xs = np.clip(np.linspace(x0 * W, x1 * W - 1, n).round().astype(np.intp), 0, W - 1)
            rows = np.clip(np.round(np.array([y, y - off, y + off]) * H).astype(np.intp), 0, H - 1)
            return rows, xs
        g["poise"] = line(*POISE_X, POISE_Y, POISE_OFF, 2.0)
        g["opp"] = line(*OPP_X, OPP_Y, 5 / REF_H, 1.0)
        g["dash"] = line(*DASH_X, DASH_Y, DASH_OFF, 1.0)
        gy, gx = np.meshgrid(np.linspace(0.15, 0.85, 9) * H, np.linspace(0.1, 0.9, 16) * W, indexing="ij")
        g["grid"] = (gy.round().astype(np.intp).ravel(), gx.round().astype(np.intp).ravel())
        self._grids[(H, W)] = g
        return g

    def read(self, frame, death=None, status=None):
        """frame: RGB uint8 [H, W, 3] (BGR works for everything but colours: pass RGB).
        death / status: optional values from akayuki_vision.FrameReader (merged, not replaced).
        -> dict (see the module docstring)"""
        H, W = frame.shape[:2]
        g = self._grid(H, W)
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
        # -- poise lines: orange, a thin line (rows above/below not orange), centred
        out["poise"] = self._centred_line(frame, g["poise"], POISE_RGB)
        out["poise_opp"] = self._centred_line(frame, g["opp"], OPP_RGB)
        out["staggered"] = bool(out["poise"] is not None and out["poise"] >= 0.97) or status == "staggered"
        out["opp_staggered"] = bool(out["poise_opp"] is not None and out["poise_opp"] >= 0.97)
        # -- dash pills: white thin runs
        rows, xs = g["dash"]
        p = frame[rows[:, None], xs[None, :], :3]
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
        out["game"] = self.is_game(frame)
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

    def is_game(self, frame):
        """True if Roblox's top-left buttons are there (False: black / desktop / menu-less cut)."""
        sc = buttons_score(frame, self._buttons)
        return True if sc is None else sc >= 0.45


def buttons_score(frame, tmpl, mirrored=False):
    """NCC of the top-left Roblox buttons with the template (None without OpenCV / template)."""
    if tmpl is None or cv2 is None:
        return None
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = BUTTONS_BOX
    if mirrored:
        x0, x1 = 1 - x1, 1 - x0
    reg = np.ascontiguousarray(frame[int(y0 * H):int(y1 * H) + 1, int(x0 * W):int(x1 * W) + 1, :3])
    if mirrored:
        reg = reg[:, ::-1]
    gy = cv2.cvtColor(np.ascontiguousarray(reg), cv2.COLOR_RGB2GRAY)
    gy = cv2.resize(gy, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = gy - gy.mean()
    b = tmpl - tmpl.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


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
