"""Test 3: key flicker. A probability that hovers around 0.5 with frame noise for 10 s at 60 Hz,
with one true 'hold' period. Count press/release events for a single threshold vs hysteresis+min-hold."""
import numpy as np

class KeyGate:
    def __init__(self, on=0.60, off=0.40, min_hold_s=0.06):
        self.on, self.off, self.min_hold = on, off, min_hold_s
        self.down, self.t_down = False, 0.0
    def update(self, p, now):
        if not self.down and p >= self.on:
            self.down, self.t_down = True, now; return "press"
        if self.down and p <= self.off and now - self.t_down >= self.min_hold:
            self.down = False; return "release"
        return None

rng = np.random.default_rng(1)
n = 600
base = np.full(n, 0.45); base[200:320] = 0.85          # 2 s of real intent to hold
p = np.clip(base + rng.normal(0, 0.08, n), 0, 1)
times = np.arange(n) / 60

single = (p > 0.5).astype(int); single_events = int(np.abs(np.diff(single)).sum())
g = KeyGate(); ev = [g.update(pi, ti) for pi, ti in zip(p, times)]
gate_events = sum(e is not None for e in ev)
held = np.zeros(n, bool); d = False
for i, e in enumerate(ev):
    d = True if e == "press" else False if e == "release" else d; held[i] = d
print(f"single threshold 0.5 : {single_events} key events in 10 s")
print(f"KeyGate 0.6/0.4+60ms : {gate_events} key events in 10 s; held during intent window: {held[200:320].mean()*100:.0f}%; held outside: {np.r_[held[:200], held[320:]].mean()*100:.1f}%")
