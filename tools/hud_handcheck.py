#!/usr/bin/env python3
"""
Hand-check helper for the HUD readers (Prompt 4): play a session video and log the hits you see
with keys. Writes <video stem>_events.csv next to the video (time,kind,side,frame), which
`python tools/hud.py check <video>` scores the readers against.

    python tools/hud_handcheck.py data/heldout/session_20261126_011156.mp4

Keys (click the window first so it has focus):
    space        play / pause                   , .    one frame back / forward (pauses)
    j l          5 s back / forward             [ ]    slower / faster playback
    t            HIT TAKEN   (you got wounded: a cut limb, graze or stab; the bar starts draining)
    k            KILLED OUTRIGHT (you died from a head/chest slash, bar still high; also a hit taken)
    b            BLED OUT    (you died with the bar empty; not a new hit)
    d            HIT DEALT   (you cut someone: Severed / Wounded / Stabbed ... line in the feed)
    x            KILL DEALT  (you killed someone with that hit: "Killed X" and you just hit them)
    o            OPPONENT BLED OUT ("Killed X" from an earlier cut; not a new hit)
    u            undo the last mark             s      save         q / Esc   save and quit
Mark the FIRST frame you see it: step back with ',' to it before pressing the key.
Times are seconds since the video's first frame (from its .times.npy, like the readers use).
Coach-safe: this only plays a file; it sends nothing to the game.
"""
import csv
import pathlib
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    print("needs opencv (pip install opencv-python); .venv-live has it")
    sys.exit(1)

KEYS = {ord("t"): ("hit", "taken"), ord("k"): ("killed_outright", "taken"), ord("b"): ("bled_out", "taken"),
        ord("d"): ("hit", "dealt"), ord("x"): ("kill", "dealt"), ord("o"): ("bled_out", "dealt")}
SHOW_W = 1280


def load(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return [{"time": float(r["time"]), "kind": r["kind"], "side": r["side"], "frame": int(r.get("frame") or -1)}
                for r in csv.DictReader(f)]


def save(csv_path, marks):
    marks = sorted(marks, key=lambda m: m["time"])
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "kind", "side", "frame"])
        w.writeheader()
        for m in marks:
            w.writerow({"time": f"{m['time']:.3f}", "kind": m["kind"], "side": m["side"], "frame": m["frame"]})
    print(f"saved {len(marks)} marks -> {csv_path}")


class Player:
    """tkinter window (the pinned OpenCV is the headless build: no cv2.imshow)"""

    def __init__(self, video, times, n, marks, csv_path):
        import tkinter as tk
        from PIL import Image, ImageTk
        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.cap = cv2.VideoCapture(str(video))
        self.times, self.n, self.marks, self.csv_path = times, n, marks, csv_path
        self.i, self.pos, self.playing, self.speed = 0, -1, False, 1.0
        self.root = tk.Tk()
        self.root.title(f"Akayuki hand-check - {video.name}")
        self.info = tk.Label(self.root, font=("Consolas", 11), anchor="w", justify="left")
        self.info.pack(fill="x")
        self.view = tk.Label(self.root)
        self.view.pack()
        self.root.bind("<Key>", self.key)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show()

    def grab(self, i):
        if i != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = self.cap.read()
        self.pos = i if ok else -1
        return f if ok else None

    def show(self):
        f = self.grab(self.i)
        if f is None:
            self.playing = False
            return
        h, w = f.shape[:2]
        if w != SHOW_W:
            f = cv2.resize(f, (SHOW_W, int(h * SHOW_W / w)), interpolation=cv2.INTER_AREA)
        img = self.ImageTk.PhotoImage(self.Image.fromarray(f[..., ::-1]))
        self.view.configure(image=img)
        self.view.image = img
        t = float(self.times[self.i])
        recent = [f"{m['kind']} ({m['side']}) @ {m['time']:.2f}" for m in self.marks if 0 <= t - m["time"] <= 2.0]
        self.info.configure(text=f"{t:8.2f} s   frame {self.i}/{self.n}   x{self.speed:g}   "
                                 f"{'PLAY ' if self.playing else 'PAUSE'}   marks {len(self.marks)}   "
                                 + "   ".join(recent))

    def tick(self):
        if not self.playing:
            return
        if self.i >= self.n - 1:
            self.playing = False
            self.show()
            return
        dt = (self.times[self.i + 1] - self.times[self.i]) / self.speed
        self.i += 1
        t0 = time.perf_counter()
        self.show()
        spent = time.perf_counter() - t0
        self.root.after(max(1, int((dt - spent) * 1000)), self.tick)

    def key(self, ev):
        k = ev.char
        if k == " ":
            self.playing = not self.playing
            self.show()
            if self.playing:
                self.tick()
            return
        if k == ",":
            self.playing, self.i = False, max(0, self.i - 1)
        elif k == ".":
            self.playing, self.i = False, min(self.n - 1, self.i + 1)
        elif k in ("j", "l"):
            target = self.times[self.i] + (-5 if k == "j" else 5)
            self.i = int(np.clip(np.searchsorted(self.times[:self.n], target), 0, self.n - 1))
        elif k == "[":
            self.speed = max(0.125, self.speed / 2)
        elif k == "]":
            self.speed = min(4.0, self.speed * 2)
        elif k and ord(k) in KEYS:
            kind, side = KEYS[ord(k)]
            self.marks.append({"time": float(self.times[self.i]), "kind": kind, "side": side, "frame": self.i})
            print(f"  {self.times[self.i]:8.2f}  {kind} ({side})")
        elif k == "u" and self.marks:
            m = self.marks.pop()
            print(f"  undo {m['kind']} ({m['side']}) @ {m['time']:.2f}")
        elif k == "s":
            save(self.csv_path, self.marks)
        elif k == "q" or ev.keysym == "Escape":
            self.quit()
            return
        else:
            return
        if not self.playing:
            self.show()

    def quit(self):
        save(self.csv_path, self.marks)
        self.root.destroy()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    video = pathlib.Path(" ".join(argv))
    tp = video.with_suffix(".times.npy")
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    times = np.load(tp) if tp.exists() else np.arange(n) / fps
    times = times - times[0]
    n = min(n, len(times))
    csv_path = video.with_name(video.stem + "_events.csv")
    marks = load(csv_path)
    print(__doc__)
    print(f"{video.name}: {n} frames, {times[n - 1] / 60:.1f} min; {len(marks)} marks loaded from {csv_path.name}")
    Player(video, times, n, marks, csv_path).root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
