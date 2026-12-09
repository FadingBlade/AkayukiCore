"""Test 35: the coach's debug view (F6; tools/akayuki_debugview.py + HUD v2's "debug" layer).
No game, no GPU, no Tk window, no pose model needed.

1. off by default; F6 (toggle_debug) shows it, F6 again hides it; it stays up with the HUD hidden
   (F7) and goes when the session is done
2. it draws what the models see: your blade, every enemy blade (track id, confidence,
   nearness, coasting), name tags, threat arrows, and each fighter's box, skeleton, blade type,
   player number and position; a stale reading says so
3. its panel sits clear of the game's own HUD and the coach's panels, at 2560x1440 and 1920x1080
4. decode(): the pose engine's rows (letterbox pixels) come back as fractions of the game area;
   fighters under the score threshold are dropped
5. player numbers stay with a fighter that moves a little, a far jump gets a new number, a thrown /
   landed tanto gets none, and an unseen number is freed
6. PoseWatch: runs the engine only while enabled; without a pose model it says so and runs nothing
7. the coach maps F6 to the debug view and the module sends no input to the game
Needs numpy, Pillow, OpenCV and torch (CPU) for 6.
"""
import pathlib
import re
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_debugview as DV  # noqa: E402
import akayuki_overlay as O  # noqa: E402

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def texts(ops):
    return " | ".join(o[2] for o in ops if o[0] == "text")


def hud_with(live):
    h = O.HudV2()
    h.update_live(live)
    return h


def draw_debug(h, W=2560, H=1440):
    sink = O.PilSink(W, H)
    h.render(sink, W, H, layers=("debug",))
    return sink.layers["debug"]


# 1. off by default, F6 toggles
lv = DV.demo_live()
h = hud_with(lv)
check(draw_debug(h) == [], "off by default: the debug layer draws nothing")
check(h.toggle_debug() is True and draw_debug(h) != [], "F6 shows it")
h.toggle(), h.toggle()                       # F7 twice: HUD hidden
check(not h.visible and draw_debug(h) != [], "it stays up with the HUD hidden (F7)")
check(h.toggle_debug() is False and draw_debug(h) == [], "F6 again hides it")
h.toggle_debug(True)
h.finish("report saved")
check(draw_debug(h) == [], "hidden once the session is done")

# 2. what it draws
h = hud_with(lv)
h.toggle_debug(True)
t = texts(draw_debug(h))
for want, what in (("YOU", "your blade"), ("#3", "enemy track id"), ("87%", "BladeNet confidence"),
                   ("near 0.71", "RangeNet nearness"), ("coasting", "a coasting track"),
                   ("tag", "name tags"), ("threat", "threat arrows"), ("P1", "player number"),
                   ("katana  91%", "blade type and pose score"), ("tachi", "second fighter's blade type"),
                   ("at 0.54, 0.62", "fighter position"), ("DEBUG VIEW", "the panel"),
                   ("2 fighter(s)", "pose count in the panel")):
    check(want in t, f"draws {what} ({want!r})")
ops = draw_debug(h)
n_lines = sum(1 for o in ops if o[0] == "line")
check(n_lines >= 2 * (1 + 2) + 2 * len(DV.SKELETON), f"blades and skeletons drawn as lines ({n_lines})")
old = dict(lv, t=time.perf_counter() - 3.0)
h2 = hud_with(old)
h2.toggle_debug(True)
check("old: positions may be off" in texts(draw_debug(h2)), "a stale reading says so")
h3 = hud_with({k: v for k, v in lv.items() if k != "pose"} | {"pose": {"status": "no pose model: train it", "players": []}})
h3.toggle_debug(True)
check("no pose model" in texts(draw_debug(h3)), "no pose model: the panel says so, the rest still draws")
check("YOU" in texts(draw_debug(h3)), "swords still drawn without a pose model")

# 3. panel placement
for W, H in ((2560, 1440), (1920, 1080)):
    h = hud_with(lv)
    h.toggle_debug(True)
    f = O.Frame(O.PilSink(W, H).metrics, max(0.45, H / 1440.0))
    snap = {"lv": lv, "W": W, "H": H, "lv_age": 0.0}
    DV.draw(f, snap)
    panel = [o for o in f.ops if o[0] == "text" and o[1][0] < DV.PANEL[2] * W and o[1][1] >= DV.PANEL[1] * H - 2]
    sink = O.PilSink(W, H)
    h.intro_until = 0
    h.render(sink, W, H, layers=("model",))
    model_bottom = max(o[1][1] for o in sink.layers["model"] if o[0] == "text") / H if sink.layers["model"] else 0
    ys = [o[1][1] / H for o in panel]
    hit = [n for n, (x1, y1, x2, y2) in O.GAME_HUD.items()
           if any(x1 * W <= o[1][0] <= x2 * W and y1 * H <= o[1][1] + 20 <= y2 * H for o in panel)]
    check(bool(panel) and not hit and min(ys) > model_bottom + 0.02 and max(ys) + 0.02 < 0.77,
          f"{W}x{H}: panel {min(ys):.3f}-{max(ys):.3f} clear of the coach panel (ends {model_bottom:.3f}), "
          f"the chat (0.77) and the game HUD {hit or ''}")

# 4. decode
w, hgt = 2552, 1432
r, nw, nh, x0, y0 = DV.letterbox_geom(w, hgt)


def to_lb(fx, fy):
    return x0 + fx * nw, y0 + fy * nh


truth_box = (0.40, 0.30, 0.55, 0.70)
truth_kps = [(0.47, 0.32), (0.47, 0.40), (0.47, 0.55), (0.43, 0.45), (0.51, 0.45), (0.52, 0.44), (0.60, 0.30)]
row = [*to_lb(*truth_box[:2]), *to_lb(*truth_box[2:]), 0.8, 3]
for kx, ky in truth_kps:
    row += [*to_lb(kx, ky), 0.9]
weak = list(row)
weak[4] = 0.2
got = DV.decode(np.array([row, weak]), w, hgt)
check(len(got) == 1, "decode keeps fighters at or above the threshold, drops the rest")
g = got[0]
err = max(max(abs(a - b) for a, b in zip(g["box"], truth_box)),
          max(abs(a - b) for (a, b, _), tk in zip(g["kps"], truth_kps) for a, b in [(a, tk[0]), (b, tk[1])]))
check(err < 1e-3 and g["cls"] == 3 and abs(g["pos"][0] - 0.475) < 1e-3 and abs(g["pos"][1] - 0.70) < 1e-3,
      f"decode: box, keypoints, class and position back in game-area fractions (max error {err:.1e})")

# 5. player numbers
ids = DV.PlayerIds()


def fighter(x, cls=0):
    return {"box": (x - 0.03, 0.3, x + 0.03, 0.6), "cls": cls, "score": 0.9, "kps": [], "pos": (x, 0.6)}


a = ids.assign([fighter(0.30), fighter(0.70)], 0.0)
b = ids.assign([fighter(0.72), fighter(0.33)], 0.1)
check([f["id"] for f in a] == [1, 2] and [f["id"] for f in b] == [2, 1], "numbers follow fighters that move a little")
c = ids.assign([fighter(0.33), fighter(0.05)], 0.2)
check(c[0]["id"] == 1 and c[1]["id"] == 3, "a far jump gets a new number")
check(ids.assign([fighter(0.5, cls=7)], 0.3)[0]["id"] is None, "a thrown tanto gets no number")
ids.assign([], 2.0)
check(ids.tracks == {}, "unseen numbers are freed")

# 6. PoseWatch with a fake source and engine
class FakeSource:
    def __init__(self):
        self.seq, self.frame = 0, np.zeros((360, 640, 4), np.uint8)

    def wait_new(self, seq, timeout=0.5):
        time.sleep(0.01)
        self.seq += 1
        return self.seq, time.perf_counter(), self.frame, None


calls = []


def fake_loader(path):
    def eng(x):
        calls.append(tuple(x.shape))
        r = np.zeros((300, 27), np.float32)
        r[0, :6] = [*to_lb(0.4, 0.3), *to_lb(0.5, 0.7), 0.9, 0]
        return r
    return eng


model = ROOT / "tests" / "verify" / "t35_debugview.py"          # any existing file stands in for the engine
pw = DV.PoseWatch(FakeSource(), model=str(model), hz=50, engine_loader=fake_loader, device="cpu")
pw.start()
time.sleep(0.3)
check(calls == [], "PoseWatch runs nothing while the debug view is off")
pw.set_enabled(True)
deadline = time.time() + 5
while time.time() < deadline and not pw.latest()["players"]:
    time.sleep(0.05)
lt = pw.latest()
check(lt["status"] == "running" and len(lt["players"]) == 1 and calls and calls[0] == (1, 3, 640, 640),
      f"PoseWatch: enabled, it reads frames (input {calls[0] if calls else None}) and reports fighters")
pw.set_enabled(False)
time.sleep(0.2)
n = len(calls)
time.sleep(0.3)
check(len(calls) <= n + 1, "PoseWatch stops reading when the view is hidden")
pw.stop()
none = DV.PoseWatch(FakeSource(), model=str(ROOT / "no_such.engine"), engine_loader=fake_loader, device="cpu")
none.start()
none.set_enabled(True)
none.join(1.0)
check(not none.is_alive() and "no pose model" in none.latest()["status"], "no pose model: says so, runs nothing")

# 7. coach wiring and no input
coach = (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8")
check('n == "f6"' in coach and "take_debug" in coach and "toggle_debug" in coach, "the coach maps F6 to the debug view")
src = (ROOT / "tools" / "akayuki_debugview.py").read_text(encoding="utf-8")
check(not re.search(r"SendInput|keybd_event|mouse_event|pynput|pyautogui|pydirectinput", src),
      "the debug view sends no input")

print(f"\nt35 debug view: {'PASS' if not fails else 'FAIL'} ({len(fails)} failed)")
sys.exit(1 if fails else 0)
