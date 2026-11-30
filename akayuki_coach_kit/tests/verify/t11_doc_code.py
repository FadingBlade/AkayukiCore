"""Test 11: run the doc's LeadAim and ParryScheduler code (Windows calls mocked) in the simulators."""
import types, sys, collections, numpy as np
clock = {"t": 0.0}
fake_time = types.SimpleNamespace(perf_counter=lambda: clock["t"])
moves = []
# ---- LeadAim exactly as in the doc, with move_rel mocked ----
def move_rel(dx): moves.append(dx)
class LeadAim:
    def __init__(self, kp=0.7, ema=0.5, deadzone=2, max_step=60, px_per_count=1.0):
        self.kp, self.ema, self.dz, self.max, self.g = kp, ema, deadzone, max_step, px_per_count
        self.sent = collections.deque(maxlen=240)
        self.turned_px = 0.0
        self.prev_abs = None; self.v = 0.0; self.acc = 0.0
    def step(self, seen_err_px, t_cap, delay_frames=2, dt=1/60):
        moved_since = sum(c for t, c in self.sent if t > t_cap) * self.g
        turned_at_cap = self.turned_px - moved_since
        enemy_abs = seen_err_px + turned_at_cap
        if self.prev_abs is not None:
            self.v = self.ema * (enemy_abs - self.prev_abs) + (1 - self.ema) * self.v
        self.prev_abs = enemy_abs
        e = (enemy_abs - self.turned_px) + self.v * delay_frames
        if abs(e) < self.dz: e = 0.0
        u = max(-self.max, min(self.max, self.kp * e / self.g)) + self.acc
        m = int(u); self.acc = u - m
        if m:
            move_rel(m); self.sent.append((fake_time.perf_counter(), m)); self.turned_px += m * self.g
        return e
res = []
for seed in range(5):
    rng = np.random.default_rng(seed); t = np.arange(6000) / 60
    target = 180*np.sin(2*np.pi*0.35*t) + 60*np.sign(np.sin(2*np.pi*0.9*t))
    aim = LeadAim(); cam = 0.0; hist = [(0.0, 0.0)] * 2; errs = []
    for i in range(6000):
        clock["t"] = i / 60 + 0.001
        errs.append(target[i] - cam)
        hist.append((target[i] - cam + rng.normal(0, 3), i / 60))   # (seen error, capture time)
        seen, t_cap = hist.pop(0)
        n0 = len(moves); aim.step(seen, t_cap)
        if len(moves) > n0: cam += moves[-1]
    e = np.abs(np.array(errs[600:])); res.append((e.mean(), np.median(e)))
r = np.array(res).mean(0)
print(f"doc LeadAim in simulator: mean {r[0]:.1f}px, median {r[1]:.1f}px (sim reference: 19.7 / 8.0)")

# ---- ParryScheduler exactly as in the doc ----
PARRYABLE = {"light", "heavy"}
class ParryScheduler:
    def __init__(self, ping_ms, pipeline_ms=8, offset_ms=0, hold_ms=120, tti_fallback=None):
        self.ping, self.pipe, self.off = ping_ms / 1e3, pipeline_ms / 1e3, offset_ms / 1e3
        self.hold = hold_ms / 1e3
        self.fallback = tti_fallback or {}
        self.press_at = None; self.release_at = None
    def update(self, now, t_cap, type_probs, tti_pred, tti_head_ok):
        kind = max(type_probs, key=type_probs.get)
        if self.press_at is None and type_probs[kind] > 0.6:
            if kind in PARRYABLE and type_probs["feint"] < 0.5:
                tti = tti_pred if tti_head_ok else self.fallback.get(kind, tti_pred)
                self.press_at = max(now, t_cap + tti - self.ping - self.pipe + self.off)
            elif kind == "special":
                return "dash"
        if self.press_at is not None and now >= self.press_at and self.release_at is None:
            self.release_at = now + self.hold
            return "parry_down"
        if self.release_at is not None and now >= self.release_at:
            self.press_at = self.release_at = None
            return "parry_up"
        return None
ok = tot = 0; rng = np.random.default_rng(1)
for _ in range(3000):
    kind = "light" if rng.random() < 0.6 else "heavy"; windup = {"light": .32, "heavy": .56}[kind] + rng.normal(0, .04)
    ping = rng.choice([0.01, 0.04, 0.075, 0.11])
    ps = ParryScheduler(ping * 1e3, tti_fallback={"light": .32, "heavy": .56})
    press = None
    for f in range(1, 60):
        now = f / 60 + 0.008; t_cap = f / 60
        probs = {"none": .05, "light": .05, "heavy": .05, "special": 0, "feint": .05}
        if f >= 2: probs[kind] = .8          # windup visible from frame 2
        tti = windup - t_cap
        ev = ps.update(now, t_cap, probs, tti, False)
        if ev == "parry_down": press = now; break
    tot += 1
    if press is not None and abs(press + 0.008 + ping - windup) <= 0.09: ok += 1
print(f"doc ParryScheduler: {ok/tot*100:.1f}% of {tot} attacks parried in window across pings 10-110 ms (100% type accuracy, 60 Hz polling)")
