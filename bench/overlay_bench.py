"""
Frame-cost bench for the coach HUD: v1 (Hud in akayuki_coach.py, redrawn from scratch every
frame) against v2 (akayuki_overlay.HudV2 on the retained TkCanvasSink). No game needed.

Each frame = build the shapes + update the Tk canvas + let Tk paint (update_idletasks), on a
2560x1440 canvas, driven by the same scripted session: the enemy blade and parry point move
every frame, held keys change every 0.25 s, a new contact or advice line arrives every 3 s.
Both versions run at their real cadence: v1 every 120 ms (all of it); v2 30 frames/s with the
sword layer every frame and the rest every 3rd frame.

Needs tkinter and a display (Linux: Xvfb :99 & DISPLAY=:99). Only the standard library plus the
two HUD modules: v1's code is read out of akayuki_coach.py so torch is not needed.

    python bench/overlay_bench.py [--seconds 20] [--out bench/overlay_bench.json]
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
sys.path.insert(0, TOOLS)


def load_v1():
    """The v1 Hud + TkDraw, executed from akayuki_coach.py's source (no torch import)."""
    src = open(os.path.join(TOOLS, "akayuki_coach.py"), encoding="utf-8").read()
    a = src.index("# --------------------------------------------------------------------- HUD")
    b = src.index("def _hwnd_of(root):")
    c, d = src.index("def fill_demo(hud):"), src.index("def demo_tick(hud, t0):")
    ns = {"math": math, "re": re, "time": time, "threading": threading, "sys": sys,
          "fmt": lambda t: f"{int(t) // 60}:{int(t) % 60:02d}", "LABELS": {}, "MIN_LABELS": 150,
          "pretty": lambda k: k, "KNOWLEDGE": {"basics": []}, "Image": None}
    exec(compile(src[a:b] + "\n" + src[c:d], "akayuki_coach.py[HUD]", "exec"), ns)
    return ns


def script(hud, k, fps, fill_demo):
    """Frame k of the scripted session (same for both versions)."""
    t = k / fps
    if k == 0:
        fill_demo(hud)
        hud.intro_until = 0
    lv = dict(hud.live)
    a = t * 2.0
    lv["enemy_pred"] = (0.5 + 0.03 * math.sin(a), 0.48, -0.6 + 0.4 * math.sin(a * 1.3), 0.8)
    lv["parry_at"] = (0.517 + 0.02 * math.cos(a), 0.51 + 0.01 * math.sin(a))
    lv["threats"] = [{"x": 0.3, "y": 0.8, "angle": -2.4 + 0.3 * math.sin(a), "close": 0.85},
                     {"x": 0.9, "y": 0.5, "angle": 1.6, "close": 0.2}]
    lv["fps"], lv["t"] = 30.0, time.perf_counter() - 0.02
    hud.update_live(lv)
    q = int(t / 0.25)
    if k == 0 or int((k - 1) / fps / 0.25) != q:
        st = dict(hud.state)
        cyc = [["w"], ["w", "mouse_left"], ["w", "shift"], ["d", "mouse_left"], ["f"], []]
        st["t"], st["held"] = 754 + t, cyc[q % len(cyc)]
        hud.update_state(st)
    if k and int((k - 1) / fps / 3) != int(t / 3):
        n = int(t / 3)
        hud.post(f"[{int(754 + t) // 60}:{int(754 + t) % 60:02d}] auto-marked "
                 f"{'GOOD (parry)' if n % 2 else 'BAD (took a hit)'}")
        hud.post(f"RULE: check number {n}: a missed swing leaves you open")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run(version, seconds, root, W, H):
    import tkinter as tk
    canvas = tk.Canvas(root, width=W, height=H, bg="#010203", highlightthickness=0)
    canvas.pack()
    root.update()
    costs, builds = [], []
    if version == "v1":
        ns = load_v1()
        hud, dr = ns["Hud"](), ns["TkDraw"](canvas)
        fps, fill = 1 / 0.120, ns["fill_demo"]
        frames = int(seconds * fps)
        for k in range(frames):
            script(hud, k, fps, fill)
            t0 = time.perf_counter()
            hud.render(dr, W, H)
            t1 = time.perf_counter()
            canvas.update_idletasks()
            costs.append(time.perf_counter() - t0)
            builds.append(t1 - t0)
        items = len(canvas.find_all())
        extra = {}
    else:
        import akayuki_overlay as OV
        ns = load_v1()                      # same demo data as v1
        hud, sink = OV.HudV2(150, {}), OV.TkCanvasSink(canvas)
        fps = OV.FAST_HZ
        frames = int(seconds * fps)
        every = max(1, OV.FAST_HZ // OV.SLOW_HZ)
        for k in range(frames):
            script(hud, k, fps, ns["fill_demo"])
            t0 = time.perf_counter()
            b = hud.render(sink, W, H, layers=None if k % every == 0 else OV.HudV2.LAYERS_FAST)
            canvas.update_idletasks()
            costs.append(time.perf_counter() - t0)
            builds.append(b)
        items = sink.item_count()
        extra = dict(sink.stats)
    canvas.destroy()
    ms = [c * 1e3 for c in costs]
    return {"frames": frames, "frames_per_s": round(fps, 1), "items_on_canvas": items,
            "frame_ms_p50": round(statistics.median(ms), 3), "frame_ms_p95": round(pct(ms, 0.95), 3),
            "frame_ms_max": round(max(ms), 3),
            "build_ms_p50": round(statistics.median(builds) * 1e3, 3),
            "cpu_ms_per_s": round(sum(ms) / seconds, 1), **({"layer_commits": extra} if extra else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", default=os.path.join(HERE, "overlay_bench.json"))
    args = ap.parse_args()
    import tkinter as tk
    root = tk.Tk()
    W, H = 2560, 1440
    root.geometry(f"{W}x{H}+0+0")
    res = {"canvas": f"{W}x{H}", "python": sys.version.split()[0], "tk": tk.TkVersion,
           "platform": sys.platform, "seconds": args.seconds}
    for v in ("v1", "v2"):
        res[v] = run(v, args.seconds, root, W, H)
        print(v, json.dumps(res[v]))
    root.destroy()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
