"""Test 29: coach HUD v2 (tools/akayuki_overlay.py). No game, no torch, no Tk window needed.

1. layout: at 2560x1440 and 1920x1080 no HUD pixel (outside the sword layer, which is drawn
   over the fight on purpose) lands on the game's own HUD (GAME_HUD regions), in every mode
2. stale data: PARRY HERE and the enemy's next swing are drawn from a fresh vision reading and
   hidden from one older than LIVE_MAX_AGE; old coach-model numbers grey out ("MODEL BUSY")
3. a layer that raises is blanked and reported, the others still draw, render() never raises
4. retained drawing: an unchanged layer touches no canvas item; a changed text is patched in
   place (no delete / create); a new shape kind rebuilds only that layer
5. contacts use the game's words (clash, bleed start, killed outright, bled out, miss); no "feint"
6. post / update_state / render from several threads at once: no exception
7. the HUD module sends no input (no SendInput / keybd_event / pynput / mouse_event)
Needs Pillow (for 1 and 2).
"""
import pathlib
import re
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_overlay as O  # noqa: E402

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def demo(h):
    """Same content as the coach's --demo (fill_demo), without importing the coach."""
    h.post("WRONG: at 12:31 you did W + Left click (attack) (+0.12); Space + Left click (attack) "
           "looked better (+0.55)")
    h.post("RIGHT: 68% of your recent inputs matched the model's best choice")
    h.post("RULE: 9 of 13 swings ended with no impact. A missed swing leaves you open, so swing "
           "when you're in range and the opponent is committed.")
    h.post("GAME INFO: right now D looks most helpful (+0.21), W least (-0.18)")
    h.post("SWORD: enemies locked on from: back-left (close), right (far); best sword move: "
           "swing up-left fast (impact 41%, parry 22%, get hit 9%)")
    for ln in ("[11:02] auto-marked GOOD (impact flash)", "[11:48] auto-marked BAD (death screen)",
               "[12:20] auto-marked GOOD (parry)"):
        h.post(ln)
    h.update_live({
        "own": {"tip": (0.30, 0.62), "hilt": (0.45, 0.70), "angle": 0, "len": 0.17},
        "enemy": {"x": 0.52, "y": 0.45, "angle": -1.0, "len": 0.12},
        "enemy_pred": (0.50, 0.48, -0.6, 0.8), "parry_at": (0.517, 0.51), "en_turn": 9.0,
        "threats": [{"angle": -2.4, "close": 0.85}, {"angle": 1.6, "close": 0.2}],
        "duel": {"best": "swing up-left fast", "p_impact": 0.41, "p_parry": 0.22, "p_hit": 0.09},
        "fps": 30.0, "t": time.perf_counter()})
    h.update_state({"t": 754, "held": ["w", "mouse_left"], "impacts": 4, "deaths": 2,
                    "trained": True, "labels": 120, "swings": 13, "landed": 4,
                    "best": "Space (jump) + Left click (attack)", "best_q": 0.55, "q_act": 0.12})
    return h


def texts(ops):
    return " | ".join(op[2] for op in ops if op[0] == "text")


# ---- 1. layout keeps off the game's HUD
try:
    import numpy as np
    from PIL import Image  # noqa: F401
    have_pil = True
except ImportError:
    have_pil = False
    print("SKIP 1-2 layout pixels (pip install pillow numpy)")

if have_pil:
    for W, H in ((2560, 1440), (1920, 1080)):
        for mode in range(3):
            for extra in ("normal", "intro", "done"):
                h = demo(O.HudV2())
                for _ in range(mode):
                    h.toggle()
                if extra == "intro":
                    h.post("GAME BASICS I START WITH:\n[official] one\n[seen in game] two " * 3)
                if extra == "done":
                    h.finish("Report saved to reports/x.md")
                sink = O.PilSink(W, H)
                h.render(sink, W, H, layers=O.HudV2.LAYERS_SLOW)
                a = np.asarray(sink.flush())[..., 3]
                bad = []
                for name, (x1, y1, x2, y2) in O.GAME_HUD.items():
                    n = int((a[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)] > 0).sum())
                    if n:
                        bad.append(f"{name} ({n} px)")
                check(not bad, f"layout {W}x{H} mode {O.HUD_MODES[mode]} {extra}: clear of the game HUD"
                      + (f" -- covers {', '.join(bad)}" if bad else ""))

# ---- 2. stale data
    m = O.PilSink(10, 10).metrics
    h = demo(O.HudV2())
    f = O.Frame(m, 1.0)
    h.render(sink := O.PilSink(2560, 1440), 2560, 1440, layers=("sword",))
    check("P A R R Y" in texts(sink.layers["sword"]).replace(" ", " "),
          "fresh reading: PARRY HERE drawn")
    lv = dict(h.live)
    lv["t"] = time.perf_counter() - (O.LIVE_MAX_AGE + 0.3)
    h.update_live(lv)
    h.render(sink, 2560, 1440, layers=("sword", "model"))
    sw = sink.layers["sword"]
    check(not any(op[0] in ("oval", "line") for op in sw), "stale reading: no parry ring, no next swing")
    check("VISION LAG" in texts(sink.layers["model"]), "stale reading: VISION LAG shown")
    h.state_t = time.perf_counter() - (O.STATE_MAX_AGE + 1)
    h.render(sink, 2560, 1440, layers=("call",))
    check("MODEL BUSY" in texts(sink.layers["call"]).replace(" ", "").replace("   ", " "),
          "old coach-model numbers: best move marked MODEL BUSY")


# ---- 3. a failing layer
class NullSink:
    def __init__(self):
        self.layers = {}
        self.metrics = O._Metrics(lambda s, size, w: len(s) * size * 0.5)

    def commit(self, name, ops):
        self.layers[name] = ops


h = demo(O.HudV2())
h._l_feed = lambda *a: 1 / 0
ns = NullSink()
try:
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()):
        h.render(ns, 2560, 1440)
        h.render(ns, 2560, 1440)
    ok = ns.layers["feed"] == [] and ns.layers["model"] and h.errors.get("feed") == 2
    check(ok, "a raising layer is blanked, counted, the rest still draw")
    check("feed failed" in texts(ns.layers["pill"]), "the pill says which layer failed")
except Exception as e:
    check(False, f"render raised {e!r}")


# ---- 4. retained drawing
class FakeCanvas:
    def __init__(self):
        self.calls, self.n = [], 0

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append(name)
            if name.startswith("create_"):
                self.n += 1
                return self.n
        return f


cv = FakeCanvas()
sink = O.TkCanvasSink(cv)
sink.font = lambda key: key
f1 = [("rect", (0, 0, 5, 5), "#000000", "", 1), ("text", (1, 1), "a", (12, "regular"), "#ffffff", "nw")]
sink.commit("x", f1)
c0 = list(cv.calls)
cv.calls.clear()
sink.commit("x", list(f1))
check(cv.calls == [], "unchanged layer: no canvas calls")
f2 = [f1[0], ("text", (1, 1), "b", (12, "regular"), "#ffffff", "nw")]
sink.commit("x", f2)
check(cv.calls == ["itemconfigure"], f"changed text: patched in place ({cv.calls})")
cv.calls.clear()
sink.commit("x", f2 + [("oval", (0, 0, 2, 2), "#ff0000", "", 1)])
check(cv.calls[0] == "delete" and cv.calls.count("create_oval") == 1, "new shape: that layer rebuilt")
check(c0.count("create_rectangle") == 1 and c0.count("create_text") == 1, "first commit creates items")

# ---- 5. game words
h = O.HudV2()
for why in ("parry", "took a hit", "killed outright", "bled out", "miss", "landed: sever"):
    h.post(f"[1:00] auto-marked BAD ({why})")
labels = [e[1] for e in h.events]
check(labels == ["BLEED START", "KILLED OUTRIGHT", "BLED OUT", "MISS", "SEVERED"],
      f"contacts in the game's words ({labels})")
src = (ROOT / "tools" / "akayuki_overlay.py").read_text(encoding="utf-8")
shown = " ".join(re.findall(r'"([^"]*)"', src)).lower()
check("feint" not in shown, "no 'feint' in anything the HUD shows")

# ---- 6. threads
h, ns, errs = demo(O.HudV2()), NullSink(), []


def poster():
    try:
        for i in range(400):
            h.post(f"[0:{i % 60:02d}] auto-marked GOOD (parry)")
            h.post(f"RULE: tip {i}")
            h.update_state({"t": i, "held": ["w"], "trained": True, "labels": i})
            if i % 50 == 0:
                h.toggle()
    except Exception as e:
        errs.append(e)


ts = [threading.Thread(target=poster) for _ in range(3)]
for t in ts:
    t.start()
try:
    while any(t.is_alive() for t in ts):
        h.render(ns, 2560, 1440)
except Exception as e:
    errs.append(e)
for t in ts:
    t.join()
check(not errs and not h.errors, f"concurrent post / render: no errors {errs or h.errors or ''}")

# ---- 7. no input
check(not re.search(r"SendInput|keybd_event|mouse_event|pynput|pyautogui|pydirectinput", src),
      "the HUD module sends no input")

print("\n" + ("ALL PASS" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
