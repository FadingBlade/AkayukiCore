#!/usr/bin/env python3
"""
AKAYUKI blade labeller - click the swords, press Confirm, next frame.

    python tools/akayuki_label.py            hardest frames first (where BladeNet is least sure);
                                       dashed suggestions come from BladeNet / self-training
    python tools/akayuki_label.py --newest   newest first (what the coach saved last)
    python tools/akayuki_label.py --oldest   oldest first
    python tools/akayuki_label.py --review   also show frames you already confirmed
    python tools/akayuki_label.py --clip     the tracking-test clip, every frame in order
                                       (make it with  python tools/akayuki_bladenet.py clip)
    python tools/akayuki_label.py --distance add near / mid / far to enemy swords already labelled

Enemy distance: point the mouse at an enemy sword and press N (near), M (mid) or F (far).
Swords show "N?" / "M?" / "F?" until you choose: a guess from the sword's length, which
Confirm keeps. Judge by the size of the PLAYER holding it, not the sword (a sword pointing
at you looks short up close).

How to label one frame:
    1. ENEMY SWORD mode (key 1, magenta): click the enemy blade's HILT, then its TIP.
       Do that for every enemy blade you can see.
    2. MY SWORD mode (key 2, green): click YOUR blade's HILT, then its TIP (only one;
       clicking again replaces it). Skip it if your sword is sheathed / not visible.
    3. CONFIRM (Enter / Space): saves and loads the next frame. Confirming with no enemy
       clicks means "no enemy blade in this frame", which is useful too.

Other keys: Z undo, right-click delete the nearest sword, C clear frame, A accept the
dashed suggestions, Left/Backspace previous frame, Right skip, T train, Esc save and quit.
The zoom box on the right shows the area under the mouse 4x bigger, for small blades.
Labels go to data/blade_frames/labels.json after every frame.

Claude's pre-labels: a frame with a "claude" entry in labels.json shows Claude's guess as the
dashed suggestions, with Claude's note in orange under "Accept suggestions". They are NOT
confirmed and BladeNet never trains on them: check them, fix what's wrong, then Confirm
(that makes the frame yours, like any other).
"""
import argparse
import pathlib
import queue
import sys
import threading

try:
    import tkinter as tk
    from PIL import Image, ImageTk
except ImportError as e:
    print(f"Missing package ({e}).")
    sys.exit(1)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_bladenet as B  # noqa: E402

TARGET = 300
BG, PANEL, FG, DIM = "#121014", "#1c181d", "#f3ede2", "#a09688"
ENEMY, OWN, SUGG_E, SUGG_O = "#ff2bd6", "#36e27a", "#00e5ff", "#b6ff7a"
ZOOM, ZOOM_SRC = 4, 40                     # loupe: 4x of a 40x40 px area (displayed px)


class Labeller:
    def __init__(self, oldest=False, review=False, hard=True, clip=False, distance=False):
        self.labels = B.load_labels()
        # self-labelling's guesses live in labels_pseudo.json (label store): shown as suggestions,
        # never copied into labels.json unless you confirm the frame
        import akayuki_labels as L
        self.pseudo = L.read_pseudo(B.LABELS.parent)["frames"]
        files = list(B.FRAMES.glob("clip_*.jpg" if clip else "*.jpg"))
        if distance:
            # add near / mid / far to swords you already labelled (frames with enemy swords
            # where at least one has no distance yet), in name order
            files = [p for p in files if self._mine(p.name) and self.labels[p.name].get("blades")
                     and None in self._dists(self.labels[p.name])]
            if not files:
                print("Every labelled enemy sword already has a distance.")
                sys.exit(0)
            files.sort(key=lambda p: p.name)
            hard, oldest, review = False, True, True
        if clip:
            # a tracking-test clip: every frame, in time order (python tools/akayuki_bladenet.py clip)
            if not files:
                print("No clip frames yet. Make one:  python tools/akayuki_bladenet.py clip")
                sys.exit(0)
            hard, oldest = False, True
        if not files:
            print(f"No frames in {B.FRAMES}. Play with the coach running (it saves frames "
                  "there every few seconds), then run this again.")
            sys.exit(0)
        if clip:
            files.sort(key=lambda p: p.name)
        else:
            files.sort(key=lambda p: p.stat().st_mtime, reverse=not oldest)
        todo = [p.name for p in files if not self._mine(p.name)]
        done = [p.name for p in files if self._mine(p.name)]
        self.det = B.load_detector(require_good=False)     # suggestions even while it's weak
        self.order = "newest first" if not oldest else "oldest first"
        if hard and self.det is not None and len(todo) > 1:
            todo = self._hardest_first(todo)
            self.order = "hardest first (where BladeNet is least sure)"
        self.files = todo + (done if review else [])
        if not self.files:
            print("Every frame is already confirmed. Use --review to look at them again, or "
                  "play more with the coach running to collect new ones.")
            sys.exit(0)
        self.i = 0
        self.mode = "enemy"
        self.pending = None
        self.mouse = None
        self.training = False
        self.sugg_enemy, self.sugg_own = [], None
        self.claude = None                               # Claude's pre-label for this frame
        self._build()
        self.load()

    def _hardest_first(self, names):
        """Sort frames so the ones BladeNet is least sure about come first: 50 hard frames
        teach it more than 200 it already gets right."""
        print(f"Finding the frames BladeNet is least sure about ({len(names)})...", flush=True)
        scores = {}
        for i in range(0, len(names), 16):
            chunk = names[i:i + 16]
            x = B.torch.stack([B.to_input(Image.open(B.FRAMES / n), B.load_motion(n)) for n in chunk]).to(B.DEV)
            for n, s in zip(chunk, B.uncertainty(self.det.net, x)):
                scores[n] = float(s)
        return sorted(names, key=lambda n: -scores[n])

    def _mine(self, name):
        v = self.labels.get(name, {})
        return v.get("done") and v.get("source") != "auto"

    @staticmethod
    def _dists(e):
        """the entry's per-sword distances ("near" / "mid" / "far" / None), one per enemy sword"""
        d = list(e.get("dist") or [])
        n = len(e.get("blades", []))
        d = (d + [None] * n)[:n]
        e["dist"] = d
        return d

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root = tk.Tk()
        r.title("AKAYUKI blade labeller")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        with Image.open(B.FRAMES / self.files[0]) as im0:
            aspect = im0.width / im0.height               # game area, ~1.86:1
        self.W = min(1440, sw - 360)
        self.H = round(self.W / aspect)
        if self.H > sh - 140:
            self.H = sh - 140
            self.W = round(self.H * aspect)

        left = tk.Frame(r, bg=BG)
        left.pack(side="left", padx=(10, 6), pady=10)
        self.title = tk.Label(left, text="", fg=FG, bg=BG, font=("Segoe UI", 12, "bold"), anchor="w")
        self.title.pack(fill="x")
        self.cv = tk.Canvas(left, width=self.W, height=self.H, bg="#000", highlightthickness=0,
                            cursor="crosshair")
        self.cv.pack(pady=(4, 0))
        self.cv.bind("<Button-1>", self.click)
        self.cv.bind("<Button-3>", self.delete_near)
        self.cv.bind("<Motion>", self.motion)
        self.cv.bind("<Leave>", lambda e: self._set_mouse(None))
        self.step = tk.Label(left, text="", fg=FG, bg=BG, font=("Segoe UI", 13), anchor="w")
        self.step.pack(fill="x", pady=(6, 0))

        side = tk.Frame(r, bg=PANEL, width=320)
        side.pack(side="right", fill="y", padx=(0, 10), pady=10)
        side.pack_propagate(False)

        def lbl(text, size=10, color=DIM, bold=False, pady=(8, 0)):
            w = tk.Label(side, text=text, fg=color, bg=PANEL, anchor="w", justify="left",
                         wraplength=290, font=("Segoe UI", size, "bold" if bold else "normal"))
            w.pack(fill="x", padx=14, pady=pady)
            return w

        lbl("WHAT ARE YOU CLICKING?", 9, DIM, True, (14, 4))
        self.btn_enemy = tk.Button(side, text="1  ENEMY SWORD", command=lambda: self.set_mode("enemy"),
                                   relief="flat", font=("Segoe UI", 11, "bold"), pady=6)
        self.btn_enemy.pack(fill="x", padx=14, pady=2)
        self.btn_own = tk.Button(side, text="2  MY SWORD", command=lambda: self.set_mode("own"),
                                 relief="flat", font=("Segoe UI", 11, "bold"), pady=6)
        self.btn_own.pack(fill="x", padx=14, pady=2)

        lbl("ZOOM (under the mouse)", 9, DIM, True, (14, 4))
        self.zoom = tk.Canvas(side, width=ZOOM_SRC * ZOOM, height=ZOOM_SRC * ZOOM, bg="#000",
                              highlightthickness=1, highlightbackground="#333")
        self.zoom.pack(padx=14)

        self.counts = lbl("", 10, FG, False, (12, 0))
        self.bar = tk.Canvas(side, height=8, bg="#2a2327", highlightthickness=0)
        self.bar.pack(fill="x", padx=14, pady=(4, 0))

        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x", padx=14, pady=(14, 0))
        self._button(row, "Undo (Z)", self.undo).pack(side="left", expand=True, fill="x", padx=(0, 3))
        self._button(row, "Clear (C)", self.clear).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.btn_accept = self._button(side, "Accept suggestions (A)", self.accept)
        self.btn_accept.pack(fill="x", padx=14, pady=(6, 0))
        self.claude_note = lbl("", 9, "#f0a85a", False, (4, 0))
        row2 = tk.Frame(side, bg=PANEL)
        row2.pack(fill="x", padx=14, pady=(6, 0))
        self._button(row2, "< Back", self.prev).pack(side="left", expand=True, fill="x", padx=(0, 3))
        self._button(row2, "Skip >", self.skip).pack(side="left", expand=True, fill="x", padx=(3, 0))

        self.confirm = tk.Button(side, text="CONFIRM  (Enter)", command=self.done, bg="#c8323c",
                                 fg="white", activebackground="#e0464f", relief="flat",
                                 font=("Segoe UI", 14, "bold"), pady=10)
        self.confirm.pack(fill="x", padx=14, pady=(16, 0))
        self.confirm_note = lbl("", 9, DIM, False, (4, 0))

        self._button(side, "Train BladeNet now (T)", self.train).pack(fill="x", padx=14, pady=(16, 0))
        self.train_note = lbl("", 9, DIM, False, (4, 0))
        lbl("Right-click a sword to delete it.  Esc saves and quits.", 9, DIM, False, (14, 0))
        lbl("ENEMY DISTANCE: point at an enemy sword and press N (near), M (mid) or F (far). "
            "'N?' = a guess from its length: Confirm keeps it, so fix the wrong ones first.",
            9, DIM, False, (10, 0))

        for k, f in (("<Return>", self.done), ("<space>", self.done), ("<BackSpace>", self.prev),
                     ("<Left>", self.prev), ("<Right>", self.skip), ("z", self.undo),
                     ("Z", self.undo), ("c", self.clear), ("C", self.clear), ("a", self.accept),
                     ("A", self.accept), ("t", self.train), ("T", self.train),
                     ("1", lambda e: self.set_mode("enemy")), ("2", lambda e: self.set_mode("own")),
                     ("n", lambda e: self.set_dist("near")), ("N", lambda e: self.set_dist("near")),
                     ("m", lambda e: self.set_dist("mid")), ("M", lambda e: self.set_dist("mid")),
                     ("f", lambda e: self.set_dist("far")), ("F", lambda e: self.set_dist("far")),
                     ("<Escape>", self.quit)):
            r.bind(k, f)
        r.protocol("WM_DELETE_WINDOW", self.quit)

    @staticmethod
    def _button(parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd, bg="#2a2327", fg=FG, activebackground="#3a3237",
                         activeforeground=FG, relief="flat", font=("Segoe UI", 10), pady=4)

    # ------------------------------------------------------------------ data
    def cur(self):
        return self.files[self.i]

    def entry(self):
        name = self.cur()
        e = self.labels.get(name)
        if e is None:
            e = self.labels[name] = {"blades": [], "own": None, "done": False}
        e.setdefault("blades", [])
        e.setdefault("own", None)
        return e

    def load(self):
        im = Image.open(B.FRAMES / self.cur()).convert("RGB")
        self.img = im
        self.photo = ImageTk.PhotoImage(im.resize((self.W, self.H), Image.BILINEAR))
        self.pending = None
        e = self.entry()
        if e.get("source") == "auto" and not e.get("done") and e["blades"] and "suggest" not in e:
            # fresh auto-labeller guesses: move them aside as suggestions (so skipping the
            # frame or quitting doesn't lose them) and start your own clicks empty
            e["suggest"], e["blades"] = e["blades"], []
        # suggestions: the auto-labeller's guesses or BladeNet (once trained) for enemy blades;
        # BladeNet or the coach's colour rules for your own sword
        self.sugg_enemy, self.sugg_own = [], None
        net_own = None
        if self.det is not None:
            try:
                x = B.to_input(im, B.load_motion(self.cur()))[None].to(B.DEV)
                en, net_own = B.predict_all(self.det.net, x, self.det.thr)[0]
                if not e["blades"]:
                    self.sugg_enemy = [[b["hilt"][0], b["hilt"][1], b["tip"][0], b["tip"][1]] for b in en]
            except Exception:
                pass
        ps = self.pseudo.get(self.cur(), {}) if not e.get("suggest") and not e.get("suggest_own") else {}
        if (e.get("suggest") or ps.get("suggest")) and not e["blades"]:
            self.sugg_enemy = [list(b) for b in (e.get("suggest") or ps["suggest"])]
        if e["own"] is None:
            if e.get("suggest_own") or ps.get("suggest_own"):   # self-training's steady find
                self.sugg_own = list(e.get("suggest_own") or ps["suggest_own"])
            elif self.det is not None and self.det.own_usable:
                if net_own:
                    self.sugg_own = [net_own["hilt"][0], net_own["hilt"][1], net_own["tip"][0], net_own["tip"][1]]
            else:
                self.sugg_own = self._own_guess(im)
        # Claude's pre-labels ("claude" in the entry) replace the suggestions it checked; they
        # stay unconfirmed until you press Confirm, and BladeNet doesn't train on them before
        self.claude = e.get("claude") if not self._mine(self.cur()) else None
        if self.claude:
            if self.claude.get("enemy_checked") and not e["blades"]:
                self.sugg_enemy = [list(b) for b in self.claude.get("blades", [])]
            if self.claude.get("own_checked") and e["own"] is None:
                self.sugg_own = list(self.claude["own"]) if self.claude.get("own") else None
        self.draw()

    def _own_guess(self, im):
        try:
            import numpy as np
            import akayuki_vision as V
            if not hasattr(self, "_reader"):
                self._reader = V.FrameReader()
            o = self._reader.read(np.asarray(im))["own"]
            if o:
                return [o["hilt"][0], o["hilt"][1], o["tip"][0], o["tip"][1]]
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------ drawing
    def _sword(self, s, color, width=3, dash=None, tag="main"):
        hx, hy, tx, ty = s
        W, H = self.W, self.H
        self.cv.create_line(hx * W, hy * H, tx * W, ty * H, fill=color, width=width, dash=dash, tags=tag)
        self.cv.create_rectangle(hx * W - 6, hy * H - 6, hx * W + 6, hy * H + 6, outline=color,
                                 width=2, dash=dash, tags=tag)                  # square = hilt
        self.cv.create_oval(tx * W - 5, ty * H - 5, tx * W + 5, ty * H + 5, fill="" if dash else color,
                            outline=color, width=2, tags=tag)                    # dot = tip

    def draw(self):
        cv, e = self.cv, self.entry()
        cv.delete("all")
        cv.create_image(0, 0, image=self.photo, anchor="nw")
        for s in self.sugg_enemy:
            self._sword(s, SUGG_E, 2, (6, 4))
        if self.sugg_own:
            self._sword(self.sugg_own, SUGG_O, 2, (6, 4))
        for s, d in zip(e["blades"], self._dists(e)):
            self._sword(s, ENEMY)
            txt = (d or B.suggest_distance(s))[0].upper() + ("" if d else "?")
            mx, my = (s[0] + s[2]) / 2 * self.W, (s[1] + s[3]) / 2 * self.H
            cv.create_rectangle(mx + 8, my - 20, mx + 34, my - 2, fill="#111" if d else "#333", outline=ENEMY)
            cv.create_text(mx + 21, my - 11, text=txt, fill="#fff" if d else "#bbb",
                           font=("Segoe UI", 10, "bold"))
        if e["own"]:
            self._sword(e["own"], OWN)
        if self.pending:
            x, y = self.pending
            col = ENEMY if self.mode == "enemy" else OWN
            cv.create_rectangle(x * self.W - 7, y * self.H - 7, x * self.W + 7, y * self.H + 7,
                                outline=col, width=3)
            if self.mouse:
                cv.create_line(x * self.W, y * self.H, self.mouse[0], self.mouse[1], fill=col,
                               width=2, dash=(4, 3))
        self._status()
        self._draw_zoom()

    def _status(self):
        e = self.entry()
        state = "  (already confirmed: reviewing)" if self._mine(self.cur()) else ""
        self.title.config(text=f"Frame {self.i + 1} of {len(self.files)} ({self.order})   "
                               f"{self.cur()}{state}")
        who = "the ENEMY sword" if self.mode == "enemy" else "YOUR sword"
        col = ENEMY if self.mode == "enemy" else OWN
        if self.pending:
            self.step.config(text=f"Now click the TIP of {who}", fg=col)
        else:
            self.step.config(text=f"Click the HILT of {who}   (square = hilt, dot = tip)", fg=col)
        on, off = {"bg": col, "fg": "#111"}, {"bg": "#2a2327", "fg": DIM}
        self.btn_enemy.config(**(on if self.mode == "enemy" else off), activebackground=ENEMY)
        self.btn_own.config(**(on if self.mode == "own" else off), activebackground=OWN)
        n_done = sum(1 for k in self.labels if self._mine(k))
        n_bl = sum(len(v.get("blades", [])) for k, v in self.labels.items() if self._mine(k))
        n_own = sum(1 for k, v in self.labels.items() if self._mine(k) and v.get("own"))
        self.counts.config(text=f"Confirmed: {n_done} frames  ·  {n_bl} enemy swords  ·  "
                                f"{n_own} of yours\nGoal: {TARGET}+ frames")
        self.bar.delete("all")
        w = self.bar.winfo_width() or 290
        self.bar.create_rectangle(0, 0, int(w * min(1.0, n_done / TARGET)), 8, fill="#d8b66a", width=0)
        has_s = bool(self.sugg_enemy or self.sugg_own)
        self.btn_accept.config(state="normal" if has_s else "disabled")
        c = self.claude
        if c:
            nb = len(c.get("blades", []))
            ec = c.get("enemy_checked")
            en = (f"{nb} enemy sword{'s' if nb != 1 else ''} from Claude"
                  + (" (there may be more)" if ec == "some" else "") if ec
                  else "enemy swords not checked by Claude (dashed = BladeNet)")
            own = (("your sword from Claude" if c.get("own") else "Claude saw no sword of yours")
                   if c.get("own_checked") else "your sword not checked by Claude")
            txt = f"CLAUDE'S GUESS, not confirmed: {en}; {own}."
            if c.get("note"):
                txt += f"\nClaude's note: {c['note']}"
        self.claude_note.config(text=txt if c else "")
        ne = len(e["blades"])
        self.confirm_note.config(text=(f"Saves {ne} enemy sword{'s' if ne != 1 else ''}"
                                       + (" + yours" if e["own"] else "")
                                       + (" (= no enemy blade in this frame)" if ne == 0 else "")))

    def _set_mouse(self, m):
        self.mouse = m
        self.draw()

    def motion(self, e):
        self.mouse = (e.x, e.y)
        if self.pending:
            self.draw()
        else:
            self._draw_zoom()

    def _draw_zoom(self):
        z = self.zoom
        z.delete("all")
        if not self.mouse:
            z.create_text(ZOOM_SRC * ZOOM / 2, ZOOM_SRC * ZOOM / 2, text="move the mouse over\nthe frame",
                          fill=DIM, font=("Segoe UI", 9))
            return
        mx, my = self.mouse
        sx, sy = self.img.width / self.W, self.img.height / self.H
        half = ZOOM_SRC / 2
        box = (int((mx - half) * sx), int((my - half) * sy), int((mx + half) * sx), int((my + half) * sy))
        crop = self.img.crop(box).resize((ZOOM_SRC * ZOOM, ZOOM_SRC * ZOOM), Image.NEAREST)
        self.zphoto = ImageTk.PhotoImage(crop)
        z.create_image(0, 0, image=self.zphoto, anchor="nw")
        c = ZOOM_SRC * ZOOM / 2
        col = ENEMY if self.mode == "enemy" else OWN
        z.create_line(c - 12, c, c + 12, c, fill=col)
        z.create_line(c, c - 12, c, c + 12, fill=col)

    # ------------------------------------------------------------------ input
    def set_mode(self, mode):
        self.mode = mode
        self.pending = None
        self.draw()

    def click(self, ev):
        x, y = ev.x / self.W, ev.y / self.H
        if self.pending is None:
            self.pending = (x, y)
        else:
            hx, hy = self.pending
            self.pending = None
            if abs(hx - x) + abs(hy - y) > 0.004:
                s = [round(hx, 4), round(hy, 4), round(x, 4), round(y, 4)]
                if self.mode == "enemy":
                    e = self.entry()
                    self._dists(e)
                    e["blades"].append(s)
                    e["dist"].append(None)
                else:
                    self.entry()["own"] = s
                    self.sugg_own = None
        self.draw()

    def delete_near(self, ev):
        x, y = ev.x / self.W, ev.y / self.H
        e = self.entry()
        cands = [("b", k, s) for k, s in enumerate(e["blades"])]
        if e["own"]:
            cands.append(("o", 0, e["own"]))
        if not cands:
            return
        d = lambda s: min((s[0] - x) ** 2 + (s[1] - y) ** 2, (s[2] - x) ** 2 + (s[3] - y) ** 2,
                          ((s[0] + s[2]) / 2 - x) ** 2 + ((s[1] + s[3]) / 2 - y) ** 2)
        kind, k, _ = min(cands, key=lambda c: d(c[2]))
        if kind == "b":
            self._dists(e)
            e["blades"].pop(k)
            e["dist"].pop(k)
        else:
            e["own"] = None
        self.draw()

    def set_dist(self, which):
        """near / mid / far for the enemy sword nearest the mouse"""
        e = self.entry()
        if not e["blades"] or not self.mouse:
            return
        x, y = self.mouse[0] / self.W, self.mouse[1] / self.H
        d = lambda s: min((s[0] - x) ** 2 + (s[1] - y) ** 2, (s[2] - x) ** 2 + (s[3] - y) ** 2,
                          ((s[0] + s[2]) / 2 - x) ** 2 + ((s[1] + s[3]) / 2 - y) ** 2)
        k = min(range(len(e["blades"])), key=lambda j: d(e["blades"][j]))
        self._dists(e)[k] = which
        self.draw()

    def undo(self, _=None):
        e = self.entry()
        self._dists(e)
        if self.pending:
            self.pending = None
        elif self.mode == "own" and e["own"]:
            e["own"] = None
        elif e["blades"]:
            e["blades"].pop()
            e["dist"].pop()
        elif e["own"]:
            e["own"] = None
        self.draw()

    def clear(self, _=None):
        e = self.entry()
        e["blades"], e["own"], e["dist"], self.pending = [], None, [], None
        self.draw()

    def accept(self, _=None):
        e = self.entry()
        self._dists(e)
        e["blades"] += [[round(float(v), 4) for v in s] for s in self.sugg_enemy]
        e["dist"] += [None] * len(self.sugg_enemy)
        if self.sugg_own and not e["own"]:
            e["own"] = [round(float(v), 4) for v in self.sugg_own]
        self.sugg_enemy, self.sugg_own = [], None
        self.draw()

    def done(self, _=None):
        if self.pending:                       # half-clicked sword: finish or undo it first
            self.step.config(text="Finish the sword you started (click its TIP) or press Z", fg="#f0a85a")
            return
        e = self.entry()
        old = dict(e)
        # swords left at their guessed distance ("N?") keep the guess: confirming = accepting it
        e["dist"] = [d or B.suggest_distance(s) for s, d in zip(e["blades"], self._dists(e))]
        e["done"] = True
        e["source"] = "you"
        e.pop("suggest", None)
        e.pop("suggest_own", None)
        if not self.save():
            self.labels[self.cur()] = old      # not saved = not confirmed; stay on this frame
            return
        self.next()

    def save(self):
        """write labels.json; on failure say so loudly instead of carrying on"""
        try:
            B.save_labels(self.labels)
            return True
        except Exception as ex:
            print(f"SAVE FAILED: {ex!r}", flush=True)
            self.step.config(text=f"SAVE FAILED - nothing was written: {ex}"[:160], fg="#ff5050")
            return False

    def next(self):
        if self.i < len(self.files) - 1:
            self.i += 1
            self.mode = "enemy"
            self.load()
        else:
            self.step.config(text="That was the last frame. Press T to train, Esc to quit.", fg="#8fd9ae")

    def skip(self, _=None):
        self.next()

    def prev(self, _=None):
        if self.i > 0:
            self.i -= 1
            self.load()

    def train(self, _=None):
        if self.training:
            self.train_note.config(text="Already training - wait for it to finish.")
            return
        if not self.save():
            return
        self.training = True
        self.train_note.config(text="Training... (progress in the terminal). You can keep labelling.")
        msgs = queue.Queue()

        def post(m):                     # runs in the training thread: hand text to the UI
            print(m, flush=True)
            msgs.put(str(m))

        def run():
            try:
                B.train(post=post)
                det = B.load_detector(require_good=False)
                msgs.put(("det", det))
            except Exception as ex:
                msgs.put(f"Training failed: {ex}")
            msgs.put(("end", None))

        def poll():                      # tkinter may only be touched from its own thread
            try:
                while True:
                    m = msgs.get_nowait()
                    if isinstance(m, tuple):
                        if m[0] == "det":
                            self.det = m[1]
                            self.__dict__.pop("_reader", None)
                        else:
                            self.training = False
                            return
                    else:
                        self.train_note.config(text=m[:200])
            except queue.Empty:
                pass
            self.root.after(200, poll)
        threading.Thread(target=run, daemon=True).start()
        poll()

    def quit(self, _=None):
        if not self.save():                    # keep the window (and your labels) open
            return
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="AKAYUKI blade labeller")
    ap.add_argument("--oldest", action="store_true", help="oldest frames first")
    ap.add_argument("--newest", action="store_true", help="newest first instead of hardest first")
    ap.add_argument("--review", action="store_true", help="also show frames you already confirmed")
    ap.add_argument("--clip", action="store_true",
                    help="only the tracking-test clip frames, in time order (python tools/akayuki_bladenet.py clip)")
    ap.add_argument("--distance", action="store_true",
                    help="add near / mid / far to enemy swords you already labelled")
    a = ap.parse_args()
    Labeller(a.oldest, a.review, hard=not (a.newest or a.oldest), clip=a.clip, distance=a.distance).run()
