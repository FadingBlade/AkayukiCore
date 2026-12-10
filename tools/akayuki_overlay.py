"""
AKAYUKI coach HUD v2: the overlay drawn over the game while the coach runs (--overlay).

Why a v2 (the v1 Hud in akayuki_coach.py is kept and still runs with --hud v1):
  * Layout follows the game's own HUD (measured on assets/calib frames) so nothing of the
    game's is covered: opponent name + poise (top centre), score banner, streak (top right),
    kill feed (right), chat (bottom left), blood bar / poise / dash pills (bottom centre),
    level, currency and ping (bottom right). v1's top banner sat on the opponent's name and
    its feed panel grew over the kill feed.
  * Look matches the game: no boxed panels, thin hairlines, letter-spaced small capitals
    ("S T R E A K"), white text with a dark drop shadow, the game's own red / gold / green.
  * Shows what the coaching model is doing: its state and confidence, how fresh its inputs
    are, its best move against yours, the sword model's contact odds, and every contact in the
    game's words (clash, bleed start, killed outright, bled out, miss).
  * Retained drawing: each part of the HUD is a layer whose shapes are compared with the last
    frame, and only what changed is touched on the Tk canvas (v1 deleted and re-created every
    item 8 times a second). No flicker, and an unchanged frame costs almost nothing.
  * Safe when things lag or break: positional cues (PARRY HERE, the enemy's next swing) are
    hidden as soon as the vision reading is older than LIVE_MAX_AGE, the best move greys out
    when the coach model stops updating, and a layer that raises is blanked and logged once
    instead of taking the window down.

Only the standard library is imported at the top (PIL is loaded for previews only), so this
file runs on .venv-live (3.13) and .venv-lab (3.15) and can be tested without the game.
The HUD never sends input to the game.
"""
import math
import re
import sys
import threading
import time
import traceback
from collections import deque

# ------------------------------------------------------------------ look
# Colours sampled from the game's HUD (assets/calib): warm white text, the crimson used for
# names in the feed, the gold of "+25XP", the green of the ping and friendly names.
C_TEXT = "#f4f1ea"
C_DIM = "#b3ada4"
C_FAINT = "#6f6a64"
C_SHADOW = "#08090b"
C_TRACK = "#1c1d21"
C_LINE = "#8a857d"
C_RED = "#e0414f"
C_GOLD = "#e8b84f"
C_GREEN = "#62d47a"
C_BLUE = "#8cc4ec"
C_AMBER = "#f0a04a"
HUD_KEY = "#010203"            # the colour Windows makes see-through

LIVE_MAX_AGE = 0.35            # s: older vision readings never draw PARRY HERE / next swing
STATE_MAX_AGE = 2.5            # s: older coach-model numbers are shown greyed as "stale"
FAST_HZ, SLOW_HZ = 30, 10      # sword layer / everything else
HUD_MODES = ("full", "focus", "hidden")

# The game's own HUD, as fractions of the game area (measured on the 960-wide calib frames).
# The layout below keeps clear of all of these; tests/verify/t29_overlay.py checks it.
GAME_HUD = {
    "roblox menu": (0.00, 0.00, 0.075, 0.055),
    "opponent name + poise": (0.42, 0.00, 0.58, 0.075),
    "score banner": (0.34, 0.18, 0.66, 0.28),
    "streak": (0.87, 0.09, 0.985, 0.28),
    "kill feed": (0.69, 0.32, 0.985, 0.53),
    "chat": (0.00, 0.77, 0.28, 1.00),
    "blood bar, poise, dash pills, prompts": (0.33, 0.85, 0.67, 0.985),
    "level, currency, ping": (0.78, 0.91, 1.00, 1.00),
}

# Contacts and marks in the game's words. key: the 'why' the coach posts.
# -> (label, sub line, colour). Hits you take start a bleed unless they kill.
CONTACTS = {
    "parry": ("CLASH", "blades met and you stayed safe", C_BLUE),
    "clash": ("CLASH", "blades met", C_BLUE),
    "took a hit": ("BLEED START", "you were cut and are bleeding", C_RED),
    "bleed start": ("BLEED START", "you were cut and are bleeding", C_RED),
    "killed outright": ("KILLED OUTRIGHT", "head or chest slash", C_RED),
    "bled out": ("BLED OUT", "the blood bar ran empty", C_RED),
    "death screen": ("DEATH", "killed outright or bled out", C_RED),
    "miss": ("MISS", "your swing met nothing", C_AMBER),
    "impact flash": ("IMPACT", "your blade connected", C_GREEN),
    "landed: kill": ("KILL", "+100 XP", C_GREEN),
    "landed: sever": ("SEVERED", "a limb: they bleed  +25 XP", C_GREEN),
    "landed: wound": ("WOUNDED", "they bleed  +8 XP", C_GREEN),
}
EVENT_RE = re.compile(r"^\[(\d+:\d{2})\]\s+(?:auto-)?marked (GOOD|BAD)\s*\((.+?)\)")
FEED_TAGS = (("WRONG:", "WRONG", C_RED), ("RIGHT:", "RIGHT", C_GREEN),
             ("RULE:", "RULE", C_AMBER), ("GAME INFO:", "GAME INFO", C_BLUE),
             ("SWORD:", "SWORD", C_GOLD))
BASIC_TAGS = {"official": ("OFFICIAL", C_GREEN),
              "fan guides, unverified": ("FAN GUIDES · UNVERIFIED", C_AMBER),
              "seen in game": ("SEEN IN GAME", C_GOLD)}
KEY_ROWS = (("q", "w", "e", "r", "f"), ("a", "s", "d", "shift", "space"),
            ("mouse_left", "mouse_right"))
KEY_TEXT = {"shift": "SHIFT", "space": "SPACE", "mouse_left": "L-CLICK", "mouse_right": "R-CLICK"}


def fmt(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def spaced(s):
    """Letter-spaced capitals like the game's 'S T R E A K' (thin spaces; words keep a gap)."""
    return "   ".join("\u2009".join(w) for w in s.upper().split())


def short(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


# ------------------------------------------------------------------ drawing
class Frame:
    """Collects one layer's shapes as plain tuples, so a frame can be compared with the last
    one and replayed on any back end (Tk canvas live, PIL for previews and tests)."""
    __slots__ = ("ops", "measure", "S")

    def __init__(self, measure, S):
        self.ops, self.measure, self.S = [], measure, S

    def p(self, v):
        return int(round(v * self.S))

    def rect(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.ops.append(("rect", (x1, y1, x2, y2), fill, outline, width))

    def line(self, pts, color, width=1):
        self.ops.append(("line", tuple(pts), color, width))

    def poly(self, pts, fill="", outline="", width=1):
        self.ops.append(("poly", tuple(pts), fill, outline, width))

    def oval(self, x1, y1, x2, y2, fill="", outline="", width=1):
        self.ops.append(("oval", (x1, y1, x2, y2), fill, outline, width))

    def arc(self, x1, y1, x2, y2, start, extent, color, width):
        self.ops.append(("arc", (x1, y1, x2, y2), color, width, start, extent))

    def text(self, x, y, s, size, color, weight="regular", anchor="nw", shadow=True):
        """Game-style text: a dark drop shadow keeps it readable on snow and on night maps."""
        size = max(8, int(size))
        if shadow:
            # a thin dark outline (four diagonal copies), like the game's own HUD text
            o = max(1, int(round(size / 16)))
            fk = (size, weight)
            for dx, dy in ((o, o), (-o, o), (o, -o), (-o, -o)):
                self.ops.append(("text", (x + dx, y + dy), s, fk, C_SHADOW, anchor))
        self.ops.append(("text", (x, y), s, (size, weight), color, anchor))

    def width(self, s, size, weight="regular"):
        return self.measure(s, max(8, int(size)), weight)


class _Metrics:
    """Cached text widths and word wraps (the HUD asks for the same strings every frame)."""

    def __init__(self, raw):
        self.raw, self.w, self.wraps = raw, {}, {}

    def __call__(self, s, size, weight):
        key = (s, size, weight)
        v = self.w.get(key)
        if v is None:
            if len(self.w) > 4096:
                self.w.clear()
            v = self.w[key] = self.raw(s, size, weight)
        return v

    def wrap(self, s, size, maxw, max_lines, weight="regular"):
        key = (s, size, maxw, max_lines, weight)
        v = self.wraps.get(key)
        if v is not None:
            return v
        lines, cur = [], ""
        for w in s.split():
            t = (cur + " " + w).strip()
            if cur and self(t, size, weight) > maxw:
                lines.append(cur)
                cur = w
            else:
                cur = t
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            last = lines[-1]
            while last and self(last + "…", size, weight) > maxw:
                last = last[:-1]
            lines[-1] = last.rstrip() + "…"
        if len(self.wraps) > 512:
            self.wraps.clear()
        v = self.wraps[key] = tuple(lines)
        return v


TK_FAMILY = {"light": ("Segoe UI Light", "normal"), "regular": ("Segoe UI", "normal"),
             "semibold": ("Segoe UI Semibold", "normal"), "bold": ("Segoe UI", "bold"),
             "mono": ("Consolas", "normal")}


class TkCanvasSink:
    """Retained-mode Tk back end. commit(layer, ops) updates the canvas items of one layer:
    nothing when the shapes are unchanged, coords/itemconfigure on the items that changed
    when the layer has the same shape kinds, and a rebuild of that layer only otherwise."""

    def __init__(self, canvas):
        self.c, self._tkfont = canvas, None
        self.layers = {}           # name -> (ops, item ids)
        self.order = []
        self._fonts = {}
        self.stats = {"same": 0, "patched": 0, "rebuilt": 0}
        self.metrics = _Metrics(self._measure)

    def font(self, key):
        f = self._fonts.get(key)
        if f is None:
            if self._tkfont is None:
                import tkinter.font as tkfont
                self._tkfont = tkfont
            size, weight = key
            fam, wt = TK_FAMILY.get(weight, TK_FAMILY["regular"])
            f = self._fonts[key] = self._tkfont.Font(root=self.c, family=fam, size=-size, weight=wt)
        return f

    def _measure(self, s, size, weight):
        return self.font((size, weight)).measure(s)

    # shape kinds that share a canvas item type can be patched in place
    def _create(self, op, tag):
        c, k = self.c, op[0]
        if k == "text":
            _, (x, y), s, fk, col, anchor = op
            return c.create_text(x, y, text=s, fill=col, font=self.font(fk), anchor=anchor, tags=tag)
        if k == "rect":
            _, xy, fill, outline, w = op
            return c.create_rectangle(*xy, fill=fill, outline=outline, width=w, tags=tag)
        if k == "oval":
            _, xy, fill, outline, w = op
            return c.create_oval(*xy, fill=fill, outline=outline, width=w, tags=tag)
        if k == "line":
            _, pts, col, w = op
            return c.create_line(*pts, fill=col, width=w, capstyle="round", joinstyle="round", tags=tag)
        if k == "poly":
            _, pts, fill, outline, w = op
            return c.create_polygon(*pts, fill=fill, outline=outline, width=w, tags=tag)
        _, xy, col, w, start, extent = op                       # arc
        return c.create_arc(*xy, start=start, extent=extent, style="arc", outline=col, width=w, tags=tag)

    def _patch(self, item, old, op):
        c, k = self.c, op[0]
        if op[1] != old[1]:
            c.coords(item, *(op[1]))
        if k == "text":
            _, _, s, fk, col, anchor = op
            c.itemconfigure(item, text=s, fill=col, font=self.font(fk), anchor=anchor)
        elif k in ("rect", "oval", "poly"):
            c.itemconfigure(item, fill=op[2], outline=op[3], width=op[4])
        elif k == "line":
            c.itemconfigure(item, fill=op[2], width=op[3])
        else:
            c.itemconfigure(item, outline=op[2], width=op[3], start=op[4], extent=op[5])

    def commit(self, name, ops):
        if name not in self.layers:
            self.layers[name] = ((), ())
            self.order.append(name)
        old, items = self.layers[name]
        if ops == old:
            self.stats["same"] += 1
            return
        if len(ops) == len(old) and all(a[0] == b[0] for a, b in zip(ops, old)):
            for item, a, b in zip(items, old, ops):
                if a != b:
                    self._patch(item, a, b)
            self.layers[name] = (ops, items)
            self.stats["patched"] += 1
            return
        self.c.delete(name)
        items = tuple(self._create(op, name) for op in ops)
        self.layers[name] = (ops, items)
        self.stats["rebuilt"] += 1
        # keep the layers stacked in their first-commit order
        for later in self.order[self.order.index(name) + 1:]:
            if self.layers[later][1]:
                self.c.tag_raise(later)

    def item_count(self):
        return sum(len(v[1]) for v in self.layers.values())


PIL_FONTS = {
    "light": ["segoeuil.ttf", "Inter-Light.otf", "DejaVuSans.ttf"],
    "regular": ["segoeui.ttf", "Inter-Regular.otf", "DejaVuSans.ttf"],
    "semibold": ["seguisb.ttf", "Inter-SemiBold.otf", "DejaVuSans-Bold.ttf"],
    "bold": ["segoeuib.ttf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
    "mono": ["consola.ttf", "JetBrainsMono-Regular.ttf", "DejaVuSansMono.ttf"],
}
_FONT_DIRS = ("", "C:/Windows/Fonts/", "/usr/share/fonts/opentype/inter/",
              "/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/truetype/jetbrains-mono/")


class PilSink:
    """Replays layers into an RGBA image: --preview, the mockups and the tests. Window
    opacity is applied the same way as the live window's (one alpha for everything)."""
    ANCHORS = {"nw": "la", "n": "ma", "ne": "ra", "w": "lm", "center": "mm", "e": "rm",
               "sw": "ld", "s": "md", "se": "rd"}

    def __init__(self, w, h, alpha=0.9):
        from PIL import Image, ImageDraw
        self.Image = Image
        self.img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.a = int(alpha * 255)
        self._fonts = {}
        self.layers = {}
        self.metrics = _Metrics(self._measure)

    def font(self, key):
        f = self._fonts.get(key)
        if f is None:
            from PIL import ImageFont
            size, weight = key
            for name in PIL_FONTS.get(weight, PIL_FONTS["regular"]):
                for d in _FONT_DIRS:
                    try:
                        f = ImageFont.truetype(d + name, size)
                        break
                    except OSError:
                        continue
                if f is not None:
                    break
            f = self._fonts[key] = f or ImageFont.load_default()
        return f

    def _measure(self, s, size, weight):
        return self.d.textlength(s, font=self.font((size, weight)))

    def _c(self, c):
        return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16), self.a) if c else None

    def commit(self, name, ops):
        self.layers[name] = ops

    def flush(self):
        """Draw every layer (in commit order) into self.img."""
        d, c = self.d, self._c
        d.rectangle([0, 0, self.img.width, self.img.height], fill=(0, 0, 0, 0))
        for ops in self.layers.values():
            for op in ops:
                k = op[0]
                if k == "text":
                    _, (x, y), s, fk, col, anchor = op
                    d.text((x, y), s, font=self.font(fk), fill=c(col), anchor=self.ANCHORS[anchor])
                elif k == "rect":
                    d.rectangle(op[1], fill=c(op[2]), outline=c(op[3]), width=max(1, int(op[4])))
                elif k == "oval":
                    d.ellipse(op[1], fill=c(op[2]), outline=c(op[3]), width=max(1, int(op[4])))
                elif k == "line":
                    pts = op[1]
                    xy = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
                    d.line(xy, fill=c(op[2]), width=max(1, int(op[3])), joint="curve")
                elif k == "poly":
                    pts = op[1]
                    xy = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
                    if op[2]:
                        d.polygon(xy, fill=c(op[2]))
                    if op[3]:
                        d.line(xy + [xy[0]], fill=c(op[3]), width=max(1, int(op[4])))
                else:
                    _, xy, col, w, start, extent = op
                    a0 = (-start) % 360
                    a1 = a0 - extent
                    lo, hi = (a1, a0) if a1 < a0 else (a0, a1)
                    d.arc(xy, lo, hi, fill=c(col), width=max(1, int(w)))
        return self.img


# ------------------------------------------------------------------ the HUD
class HudV2:
    """All HUD data and the layout. post / update_state / update_live / finish / toggle are
    thread-safe (same public surface as the v1 Hud, so the coach can use either)."""
    LAYERS_SLOW = ("call", "model", "feed", "pill")
    LAYERS_FAST = ("sword", "debug")   # debug: F6's view of what the models see (akayuki_debugview)

    def __init__(self, min_labels=150, key_roles=None):
        self.min_labels = min_labels
        self.key_roles = key_roles or {}
        self.lock = threading.Lock()
        self.state, self.state_t = {}, 0.0
        self.live, self.live_t = {}, 0.0
        self.slots = {}          # tag -> (text, wall time)
        self.events = []         # (clock text, label, colour)
        self.toast = None        # (label, sub, colour, expires)
        self.status = ("", 0.0)
        self.intro, self.intro_until = [], 0.0
        self.mode = 0
        self.visible = True
        self.done, self.done_at = None, 0.0
        self.errors = {}         # layer -> count (each logged once)
        self.debug = False       # F6: the debug view (swords, tags, threats, poses); off until asked

    # ---- feeding it (any thread)
    def toggle(self):
        with self.lock:
            self.mode = (self.mode + 1) % len(HUD_MODES)
            self.visible = self.mode != 2

    def toggle_debug(self, on=None):
        """F6: show / hide the debug view (on=True/False sets it). -> the new setting"""
        with self.lock:
            self.debug = (not self.debug) if on is None else bool(on)
            return self.debug

    def update_state(self, d):
        self.state, self.state_t = dict(d or {}), time.perf_counter()

    def update_live(self, d):
        self.live, self.live_t = (d or {}), time.perf_counter()

    def finish(self, msg):
        with self.lock:
            self.done, self.done_at = str(msg), time.time()

    def post(self, text):
        now = time.time()
        lines = [x.strip() for x in str(text).splitlines() if x.strip()]
        if not lines:
            return
        with self.lock:
            if lines[0].upper().startswith("GAME BASICS"):
                self.intro, self.intro_until = lines[1:], now + 18
                return
            for ln in lines:
                m = EVENT_RE.match(ln)
                if m:
                    self._contact(m.groups(), now)
                    continue
                up = ln.upper()
                for prefix, tag, _ in FEED_TAGS:
                    if up.startswith(prefix):
                        self.slots[tag] = (ln[len(prefix):].strip(), now)
                        break
                else:
                    if not up.startswith(("NEXT:", "COACH:")):
                        self.status = (ln, now + 8)

    def _contact(self, groups, now):
        ts, kind, why = groups
        good = kind == "GOOD"
        if why == "manual":
            label, sub, col = ("GOOD" if good else "BAD"), "your F8 / F9 mark", C_GREEN if good else C_RED
        else:
            hit = CONTACTS.get(why)
            if hit is None:     # newer coach wording: match on the contact name inside it
                hit = next((v for k, v in CONTACTS.items() if k in why.lower()), None)
            label, sub, col = hit or (("IMPACT", "good moment logged", C_GREEN) if good
                                      else ("DEATH", "bad moment logged", C_RED))
        self.events = (self.events + [(ts, label, col)])[-5:]
        self.toast = (label, sub, col, now + 2.8)

    # ---- rendering
    def render(self, sink, W, H, now=None, stopping=False, layers=None):
        """Build the requested layers (default: all) and commit them to the sink.
        -> seconds spent building (for the frame-cost bench)."""
        t0 = time.perf_counter()
        now = time.time() if now is None else now
        S = max(0.45, H / 1440.0)
        with self.lock:
            snap = {"slots": dict(self.slots), "events": list(self.events), "toast": self.toast,
                    "status": self.status[0] if now < self.status[1] else "",
                    "intro": list(self.intro) if now < self.intro_until else [],
                    "done": self.done, "mode": self.mode, "visible": self.visible, "debug": self.debug}
        mono = time.perf_counter()
        snap.update(st=self.state, st_age=(mono - self.state_t) if self.state_t else None,
                    lv=self.live, now=now, stopping=stopping, W=W, H=H)
        lv = self.live
        # the vision reading carries its own capture time (perf_counter): that is its true age
        if lv.get("t") is not None and isinstance(lv.get("t"), (int, float)):
            snap["lv_age"] = max(0.0, mono - lv["t"])
        else:
            snap["lv_age"] = (mono - self.live_t) if self.live_t else None
        full = snap["visible"] and (snap["mode"] == 0 or snap["done"] or stopping)
        show = {"pill": True,
                "call": snap["visible"],
                "sword": snap["visible"] and not (snap["done"] or stopping),
                "model": full, "feed": full,
                "debug": snap["debug"] and not (snap["done"] or stopping)}
        for name in (layers or self.LAYERS_SLOW + self.LAYERS_FAST):
            f = Frame(sink.metrics, S)
            if show.get(name):
                try:
                    getattr(self, "_l_" + name)(f, snap, sink.metrics)
                except Exception:
                    f.ops = []
                    n = self.errors.get(name, 0)
                    self.errors[name] = n + 1
                    if n == 0:
                        print(f"[HUD] the {name} layer failed and is hidden until it recovers:",
                              file=sys.stderr)
                        traceback.print_exc()
            sink.commit(name, f.ops)
        return time.perf_counter() - t0

    # ---- small parts
    @staticmethod
    def _header(f, x1, x2, y, title, right=None, right_col=C_DIM, align="left"):
        """Section title in the game's letter-spaced style, with a hairline under it."""
        p = f.p
        if align == "left":
            f.text(x1, y, spaced(title), p(15), C_DIM, "semibold")
            if right:
                f.text(x2, y, spaced(right), p(15), right_col, "semibold", anchor="ne")
        else:
            t = spaced(title)
            f.text(x2, y, t, p(15), C_DIM, "semibold", anchor="ne")
            if right:
                xr = x2 - f.width(t, p(15), "semibold") - p(22)
                f.text(xr, y, spaced(right), p(15), right_col, "semibold", anchor="ne")
        f.line((x1, y + p(26), x2, y + p(26)), C_LINE, 1)

    @staticmethod
    def _bar(f, x1, y, x2, frac, col, h, segments=0):
        """A slim bar on a dark track. segments>0 draws it like the game's blood bar."""
        p = f.p
        frac = clamp(frac)
        if segments:
            gap = max(1, p(3))
            sw = (x2 - x1 - gap * (segments - 1)) / segments
            lit = int(round(frac * segments))
            for i in range(segments):
                a = int(x1 + i * (sw + gap))
                f.rect(a, y, int(a + sw), y + h, col if i < lit else C_TRACK, C_SHADOW, 1)
            return
        f.rect(x1, y, x2, y + h, C_TRACK, C_SHADOW, 1)
        if frac > 0:
            f.rect(x1, y, x1 + max(2, int((x2 - x1) * frac)), y + h, col, "", 0)

    @staticmethod
    def _odds_col(q):
        return C_GREEN if q > 0.25 else (C_RED if q < -0.25 else C_AMBER)

    # ---- layer: the call (top centre, between the opponent's poise bar and the score banner)
    def _l_call(self, f, s, m):
        p, W, now, st = f.p, s["W"], s["now"], s["st"]
        cx, y = W // 2, p(118)
        stale = s["st_age"] is not None and s["st_age"] > STATE_MAX_AGE
        if s["done"]:
            label, main, sub, col = "SESSION COMPLETE", "Report saved", short(s["done"], 80), C_GREEN
        elif s["stopping"]:
            dots = "." * (1 + int(now * 2) % 3)
            label, main, col = "FINISHING", "Analysing your session" + dots, C_AMBER
            sub = short(s["status"] or "training the model and writing your report", 80)
        elif st.get("best"):
            label, main, col = "BEST MOVE NOW", st["best"], C_GOLD
            qb, qa = st.get("best_q", 0.0), st.get("q_act")
            sub = (f"model expects {qb:+.2f}" +
                   (f"   ·   what you're doing {qa:+.2f}" if qa is not None else ""))
            if stale:
                label, col = "BEST MOVE  ·  MODEL BUSY", C_DIM
                sub = f"no new reading for {s['st_age']:.0f} s: don't follow this"
        elif st.get("trained"):
            label, main, sub, col = "BEST MOVE NOW", "Reading the fight", "one moment", C_GOLD
        else:
            label, main, col = "COACH IS LEARNING", "Play normally", C_AMBER
            sub = "contacts label themselves  ·  it trains when you stop (F10)"
        size = p(40)
        maxw = p(820)
        while size > p(22) and m(main, size, "semibold") > maxw:
            size -= 2
        f.text(cx, y, spaced(label), p(16), col, "semibold", anchor="n")
        f.text(cx, y + p(24), main, size, C_DIM if stale else C_TEXT, "semibold", anchor="n")
        yl = y + p(24) + size + p(10)
        half = min(maxw, m(main, size, "semibold")) / 2 + p(30)
        f.line((cx - half, yl, cx - p(10), yl), col, max(1, p(2)))
        f.line((cx + p(10), yl, cx + half, yl), col, max(1, p(2)))
        d = p(5)
        f.poly((cx, yl - d, cx + d, yl, cx, yl + d, cx - d, yl), col)
        tst = s["toast"]
        if tst and now < tst[3] and not s["done"]:
            # a contact replaces the sub line for a moment (there is no room below it: the
            # game's score banner starts at 18% of the height)
            word, sub2, tcol, _ = tst
            word = spaced(word)
            sub2 = "   " + sub2
            w1, w2 = m(word, p(20), "semibold"), m(sub2, p(17), "regular")
            x0 = cx - (w1 + w2) / 2
            f.text(x0, yl + p(8), word, p(20), tcol, "semibold")
            f.text(x0 + w1, yl + p(10), sub2, p(17), C_TEXT)
        else:
            f.text(cx, yl + p(10), sub, p(17), C_DIM, anchor="n")

    # ---- layer: the coaching model (left column, between the Roblox menu and the chat)
    def _l_model(self, f, s, m):
        p, st, lv = f.p, s["st"], s["lv"]
        x1, x2 = p(44), p(500)
        if s["intro"]:
            return self._intro(f, s, m, x1, x2)
        y = p(150)
        trained = st.get("trained")
        self._header(f, x1, x2, y, "Coach model", "coaching" if trained else "learning",
                     C_GREEN if trained else C_AMBER)
        y += p(40)
        labels = st.get("labels", 0)
        conf = clamp(labels / max(1, self.min_labels))
        f.text(x1, y, "Confidence", p(17), C_TEXT)
        f.text(x2, y, f"{conf * 100:.0f}%", p(17), C_TEXT, "semibold", anchor="ne")
        self._bar(f, x1, y + p(28), x2, conf, C_GOLD if conf >= 1 else C_AMBER, p(10), segments=20)
        f.text(x1, y + p(46), f"{labels} labelled moments" +
               ("" if conf >= 1 else f"  ·  advice is rough until {self.min_labels}"), p(14), C_DIM)
        y += p(78)
        # how fresh the model's inputs are: the first thing to check when advice looks wrong
        fps, la, sa = lv.get("fps"), s["lv_age"], s["st_age"]
        if fps is not None or lv:
            vis_bad = (la is not None and la > LIVE_MAX_AGE) or (fps is not None and fps < 10)
            txt = "Vision " + (f"{fps:.0f}/s" if fps is not None else "on") + \
                  (f"  ·  {la * 1000:.0f} ms old" if la is not None and la < 10 else "")
            self._dot(f, x1, y, C_RED if vis_bad else C_GREEN)
            f.text(x1 + p(20), y, ("VISION LAG  ·  " if vis_bad else "") + txt, p(15),
                   C_RED if vis_bad else C_DIM)
        else:
            self._dot(f, x1, y, C_FAINT)
            f.text(x1 + p(20), y, "Vision not running", p(15), C_DIM)
        y += p(24)
        st_bad = sa is not None and sa > STATE_MAX_AGE
        self._dot(f, x1, y, C_RED if st_bad else (C_GREEN if sa is not None else C_FAINT))
        f.text(x1 + p(20), y, (f"Coach model busy: no update for {sa:.0f} s" if st_bad else
                               "Coach model updating" if sa is not None else "Coach model waiting"),
               p(15), C_RED if st_bad else C_DIM)
        y += p(44)

        # your odds against the model's best
        self._header(f, x1, x2, y, "Your odds", "stale" if st_bad else None, C_RED)
        y += p(40)
        qa, qb = st.get("q_act"), st.get("best_q")
        for name, q, col in (("Best move", qb, C_GOLD),
                             ("You", qa, self._odds_col(qa) if qa is not None else C_FAINT)):
            f.text(x1, y, name, p(16), C_TEXT)
            f.text(x2, y, "--" if q is None else f"{q:+.2f}", p(16), col, "mono", anchor="ne")
            bx1, bx2, mid = x1 + p(120), x2 - p(70), (x1 + p(120) + x2 - p(70)) // 2
            f.rect(bx1, y + p(7), bx2, y + p(15), C_TRACK, C_SHADOW, 1)
            f.line((mid, y + p(3), mid, y + p(19)), C_LINE, 1)
            if q is not None:
                e = int(mid + clamp(q, -1, 1) * (bx2 - bx1) / 2)
                f.rect(min(mid, e), y + p(7), max(mid, e) + 1, y + p(15), col, "", 0)
            y += p(28)
        if qa is not None and qb is not None:
            gap = qb - qa
            f.text(x1, y + p(2), "On the model's best line" if gap < 0.05 else
                   f"Gap to the best move {gap:.2f}", p(14), C_GREEN if gap < 0.05 else C_DIM)
        y += p(40)

        # the sword model: what it thinks the next exchange does
        d = lv.get("duel") if not lv.get("dead") else None
        d_stale = d is not None and la is not None and la > LIVE_MAX_AGE
        self._header(f, x1, x2, y, "Sword model", "stale" if d_stale else "live" if d else "off",
                     C_RED if d_stale else C_GREEN if d else C_FAINT)
        y += p(40)
        if d:
            f.text(x1, y, short(d.get("best", ""), 36), p(19), C_DIM if d_stale else C_GOLD, "semibold")
            y += p(32)
            rows = [("Land a cut", "p_impact", C_GREEN), ("Clash", "p_parry", C_BLUE), ("Get cut", "p_hit", C_RED)]
            if not d.get("parry_learned", True):          # sword model v2: no parry outcome
                rows = [r for r in rows if r[1] != "p_parry"]
            for name, key, col in rows:
                v = clamp(float(d.get(key, 0.0)))
                col = C_FAINT if d_stale else col
                f.text(x1, y, name, p(15), C_TEXT)
                f.text(x2, y, f"{v * 100:.0f}%", p(15), col, "mono", anchor="ne")
                self._bar(f, x1 + p(120), y + p(6), x2 - p(70), v, col, p(8))
                y += p(24)
        else:
            note = lv.get("duel_note") or ("blade not seen" if lv else "waiting for vision")
            for j, ln in enumerate(m.wrap(note, p(15), x2 - x1, 2)):
                f.text(x1, y + j * p(20), ln, p(15), C_DIM)
            y += p(48)
        y += p(30)

        # threats (red lock-on arrows) and the keys the coach is reading
        self._header(f, x1, x2, y, "Threats  ·  your keys")
        y += p(40)
        r = p(46)
        cx, cy = x1 + r + p(4), y + r + p(4)
        f.oval(cx - r, cy - r, cx + r, cy + r, "", C_LINE, 1)
        f.oval(cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2, "", C_FAINT, 1)
        f.poly((cx, cy - p(7), cx + p(5), cy + p(5), cx - p(5), cy + p(5)), C_TEXT)
        behind = 0.0
        for th in lv.get("threats", ()) or ():
            a, c = th.get("angle", 0.0), clamp(th.get("close", 0.0))
            col = C_RED if c > 0.6 else (C_AMBER if c > 0.3 else C_DIM)
            tx, ty = cx + math.sin(a) * r, cy - math.cos(a) * r
            sz = p(5) + int(c * p(6))
            f.oval(tx - sz, ty - sz, tx + sz, ty + sz, col, C_SHADOW, 1)
            if math.cos(a) < -0.3:
                behind = max(behind, c)
        n_thr = len(lv.get("threats", ()) or ())
        if behind > 0.3:
            f.text(cx, cy + r + p(16), spaced("behind"), p(13), C_RED, "semibold", anchor="n")
        else:
            f.text(cx, cy + r + p(16), f"{n_thr} locked on", p(13), C_DIM, anchor="n")
        held = set(st.get("held", ()))
        kx0, kh, gap = cx + r + p(26), p(34), p(6)
        total = x2 - kx0
        kw = (total - 4 * gap) // 5
        for ri, row in enumerate(KEY_ROWS):
            ky, kx = y + ri * (kh + gap), kx0
            for k in row:
                if len(row) == 2:
                    w = (total - gap) // 2
                elif k in ("shift", "space"):
                    w = (total - 3 * (kw + gap) - gap) // 2
                else:
                    w = kw
                on = k in held
                f.rect(kx, ky, kx + w, ky + kh, C_GOLD if on else C_TRACK, C_GOLD if on else C_LINE, 1)
                f.text(kx + w // 2, ky + kh // 2, KEY_TEXT.get(k, k.upper()), p(13),
                       "#17120a" if on else C_DIM, "semibold", anchor="center", shadow=False)
                kx += w + gap
        y += max(3 * (kh + gap), 2 * r + p(40)) + p(14)
        sw, ld = st.get("swings", 0), st.get("landed", 0)
        f.text(x1, y, f"Impacts {st.get('impacts', 0)}   ·   Deaths {st.get('deaths', 0)}   ·   "
               f"Swings landed {f'{ld}/{sw}' if sw else '-'}", p(15), C_DIM)

    @staticmethod
    def _dot(f, x, y, col):
        p = f.p
        f.oval(x + p(2), y + p(5), x + p(12), y + p(15), col, "", 0)

    def _intro(self, f, s, m, x1, x2):
        p = f.p
        y = p(150)
        self._header(f, x1, x2, y, "Game basics I start with")
        y += p(40)
        for row in s["intro"][:7]:
            mt = re.match(r"\[(.*?)\]\s*(.*)", row)
            tag, body = (mt.group(1), mt.group(2)) if mt else ("", row)
            label, col = BASIC_TAGS.get(tag.lower(), (tag.upper(), C_DIM))
            if label:
                f.text(x1, y, spaced(label), p(12), col, "semibold")
            for j, ln in enumerate(m.wrap(body, p(15), x2 - x1, 3)):
                f.text(x1, y + p(18) + j * p(20), ln, p(15), C_TEXT)
            y += p(18) + p(20) * len(m.wrap(body, p(15), x2 - x1, 3)) + p(14)

    # ---- layer: the coach feed (right, between the kill feed and level / ping)
    def _l_feed(self, f, s, m):
        p, W, now = f.p, s["W"], s["now"]
        x2 = W - p(64)
        x1 = x2 - p(560)
        y, ymax = p(800), p(1290)
        self._header(f, x1, x2, y, "Coach feed", "live" if not (s["done"] or s["stopping"]) else None,
                     C_GREEN, align="right")
        y += p(40)
        items = sorted(((ts, tag, col, txt) for _, tag, col in FEED_TAGS
                        for txt, ts in [s["slots"].get(tag, (None, 0))] if txt), reverse=True)
        events = s["events"][::-1][:3]
        ev_h = p(36) + max(1, len(events)) * p(24)
        if not items:
            f.text(x2, y, "advice appears here as the coach learns", p(16), C_DIM, anchor="ne")
            y += p(36)
        for ts, tag, col, txt in items:
            age = now - ts
            lines = m.wrap(txt, p(18), x2 - x1, 2)
            need = p(24) + len(lines) * p(24) + p(12)
            if y + need > ymax - ev_h:
                break
            fresh = age < 30
            f.text(x2, y, f"{fmt(age)} ago" if age >= 60 else f"{int(age)} s ago", p(13), C_FAINT,
                   anchor="ne")
            f.text(x2 - p(90), y, spaced(tag), p(14), col if fresh else C_FAINT, "semibold", anchor="ne")
            for j, ln in enumerate(lines):
                f.text(x2, y + p(22) + j * p(24), ln, p(18), C_TEXT if fresh else C_DIM, anchor="ne")
            y += need
        y = max(y, ymax - ev_h)
        f.text(x2, y, spaced("contacts"), p(14), C_DIM, "semibold", anchor="ne")
        y += p(28)
        if not events:
            f.text(x2, y, "none yet", p(16), C_FAINT, anchor="ne")
        for ts, label, col in events:
            f.text(x2, y, label, p(17), col, "semibold", anchor="ne")
            f.text(x2 - m(label, p(17), "semibold") - p(14), y + p(1), ts, p(15), C_DIM, "mono", anchor="ne")
            y += p(24)

    # ---- layer: the status pill (top right, above the streak)
    def _l_pill(self, f, s, m):
        p, W, now = f.p, s["W"], s["now"]
        st = s["st"]
        x2, y = W - p(64), p(26)
        mode = s["mode"]
        if not s["visible"]:
            parts = ["HUD hidden", "F7 show"]
        else:
            parts = [f"REC {fmt(st.get('t', 0))}", "F10 stop & report",
                     "F7 focus" if mode == 0 else "F7 hide"]
            if mode == 1:
                parts.insert(1, "focus")
        txt = "   ·   ".join(parts)
        f.text(x2, y, txt, p(15), C_TEXT, "semibold", anchor="ne")
        w = m(txt, p(15), "semibold")
        blink = int(now * 1.5) % 2 == 0
        r = p(5)
        cx, cy = x2 - w - p(16), y + p(10)
        f.oval(cx - r, cy - r, cx + r, cy + r, C_RED if blink else "#5a1a20", "", 0)
        if self.errors:
            f.text(x2, y + p(26), "HUD: " + ", ".join(sorted(self.errors)) + " failed (see terminal)",
                   p(13), C_RED, anchor="ne")
        elif s["status"] and not s["stopping"]:
            f.text(x2, y + p(26), short(s["status"], 80), p(13), C_DIM, anchor="ne")

    # ---- layer: over the fight (fast)
    def _l_debug(self, f, s, m):
        import akayuki_debugview as DV
        DV.draw(f, s)

    def _l_sword(self, f, s, m):
        p, lv, W, H = f.p, s["lv"], s["W"], s["H"]
        if not lv or lv.get("dead"):
            return
        ox, oy, gw, gh = lv.get("rect") or (0, 0, W, H)
        state = lv.get("status")
        if state in ("staggered", "weakened"):
            msg = ("Staggered: your sword won't move. Dash away, don't swing" if state == "staggered"
                   else "Weakened: slow sword. Short moves, don't commit to big swings")
            col = C_RED if state == "staggered" else C_AMBER
            f.text(ox + 0.5 * gw, oy + 0.80 * gh, spaced(state), p(22), col, "semibold", anchor="s")
            f.text(ox + 0.5 * gw, oy + 0.80 * gh + p(6), msg, p(16), C_TEXT, anchor="n")
        # positional cues only from a fresh reading: a stale ring points at the wrong place
        la = s["lv_age"]
        if la is not None and la > LIVE_MAX_AGE:
            return
        en, pred, pa = lv.get("enemy"), lv.get("enemy_pred"), lv.get("parry_at")
        if state == "staggered":
            pa = None                     # you can't parry where the sword won't go
        if en and pred:
            px, py, pang = pred[:3]
            L = en.get("len", 0.1) * gw / 2
            dx, dy = math.cos(pang) * L, math.sin(pang) * L
            ax, ay = ox + px * gw - dx, oy + py * gh - dy
            bx, by = ox + px * gw + dx, oy + py * gh + dy
            f.line((ax, ay, bx, by), C_SHADOW, max(3, p(6)))
            f.line((ax, ay, bx, by), C_AMBER, max(2, p(3)))
            r = p(5)
            f.oval(bx - r, by - r, bx + r, by + r, C_AMBER, C_SHADOW, 1)
        if pa and lv.get("en_turn", 0) > 6:
            x, y, r = ox + pa[0] * gw, oy + pa[1] * gh, p(28)
            f.oval(x - r, y - r, x + r, y + r, "", C_SHADOW, max(3, p(6)))
            f.oval(x - r, y - r, x + r, y + r, "", C_GREEN, max(2, p(3)))
            for a in range(4):
                c, sn = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
                f.line((x + c * (r + p(4)), y + sn * (r + p(4)), x + c * (r + p(14)),
                        y + sn * (r + p(14))), C_GREEN, max(2, p(3)))
            f.text(x, y + r + p(16), spaced("parry here"), p(14), C_GREEN, "semibold", anchor="n")


# ------------------------------------------------------------------ the window
class HudWindow:
    """The transparent, click-through, full-monitor Tk window the HUD is drawn on (Windows).
    The sword layer redraws FAST_HZ times a second, the rest SLOW_HZ; both on Tk's thread.
    `tick` (optional) is called before each fast frame to fetch fresh data (sess.live)."""

    def __init__(self, hud, stop, geom, opacity=0.9, click_through=True, tick=None,
                 close_after_done=20.0):
        import tkinter as tk
        self.tk = tk
        self.hud, self.stop, self.tick = hud, stop, tick
        self.close_after_done = close_after_done
        x, y, w, h = geom
        self.w, self.h = w, h
        r = self.root = tk.Tk()
        r.title("AKAYUKI HUD")
        r.overrideredirect(True)
        try:
            r.attributes("-topmost", True)
            r.attributes("-transparentcolor", HUD_KEY)
            r.attributes("-alpha", max(0.3, min(1.0, opacity)))
        except tk.TclError as e:
            r.destroy()
            raise RuntimeError("see-through HUD windows need Windows") from e
        r.configure(bg=HUD_KEY)
        r.geometry(f"{w}x{h}+{x}+{y}")
        self.canvas = tk.Canvas(r, width=w, height=h, bg=HUD_KEY, highlightthickness=0, bd=0)
        self.canvas.pack()
        self.sink = TkCanvasSink(self.canvas)
        r.report_callback_exception = self._cb_exc
        r.update()
        _win_styles(r, click_through)
        self.cost = deque(maxlen=600)   # seconds per frame (fetch + build + canvas), last 600
        self._n = 0
        self._tick_err = 0
        self._next = time.perf_counter()
        r.after(50, self._frame)

    def post(self, text):
        self.hud.post(text)

    def done(self, text):
        self.hud.finish(text)

    def run(self):
        self.root.mainloop()

    def _cb_exc(self, exc, val, tb):
        if exc is KeyboardInterrupt:
            self.stop.set()
        else:
            traceback.print_exception(exc, val, tb)

    def _frame(self):
        t0 = time.perf_counter()
        try:
            if self.tick:
                try:
                    self.tick()
                except Exception:
                    # no fresh data this frame: the HUD's own age checks hide what goes stale
                    self._tick_err += 1
                    if self._tick_err == 1:
                        traceback.print_exc()
            slow_every = max(1, FAST_HZ // SLOW_HZ)
            layers = None if self._n % slow_every == 0 else HudV2.LAYERS_FAST
            self.hud.render(self.sink, self.w, self.h, stopping=self.stop.is_set(), layers=layers)
            self._n += 1
            if self.hud.done and time.time() - self.hud.done_at > self.close_after_done:
                self.root.destroy()
                return
        except self.tk.TclError:
            return
        except Exception:
            traceback.print_exc()
        dt = time.perf_counter() - t0
        self.cost.append(dt)
        # fixed deadlines (no drift); if a frame overran, start again from now instead of bursting
        period = 1.0 / FAST_HZ
        self._next += period
        now = time.perf_counter()
        if self._next < now:
            self._next = now + period
        self.root.after(max(1, int((self._next - now) * 1000)), self._frame)


def _win_styles(root, click_through):
    if sys.platform != "win32":
        return
    try:
        import ctypes
        u = ctypes.windll.user32
        root.update_idletasks()
        h = u.GetParent(root.winfo_id()) or root.winfo_id()
        # layered + tool window (no taskbar button) + never takes focus from the game
        style = u.GetWindowLongW(h, -20) | 0x80000 | 0x80 | 0x08000000
        if click_through:
            style |= 0x20     # mouse clicks pass straight through to the game
        u.SetWindowLongW(h, -20, style)
        u.SetWindowPos(h, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        u.SetWindowDisplayAffinity(h, 0x11)   # keep the HUD out of screen captures
    except Exception:
        pass


def render_png(hud, base, alpha=0.9, now=None, stopping=False):
    """Draw the HUD over a PIL image (any size) -> RGB image. Used by --preview and mockups."""
    from PIL import Image
    img = base.convert("RGBA")
    sink = PilSink(img.width, img.height, alpha)
    hud.render(sink, img.width, img.height, now=now, stopping=stopping)
    return Image.alpha_composite(img, sink.flush()).convert("RGB")
