# REFERENCE CODE from docs/akayuki_design.md. Status: KeyGate tested in t3
# helpers.py: key gate (test 3), stage timer (section 10 checks), bar reader (state 6-8)
import time, collections, statistics, numpy as np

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

class StageTimer:
    def __init__(self, names, window=600):
        self.buf = {n: collections.deque(maxlen=window) for n in names}; self.t = time.perf_counter()
    def add(self, name, ms): self.buf[name].append(ms)
    def maybe_print(self):
        if time.perf_counter() - self.t < 1.0: return
        self.t = time.perf_counter()
        print(" | ".join(f"{n} p50={statistics.median(d):.1f} p95={statistics.quantiles(d, n=20)[18]:.1f}ms"
                         for n, d in self.buf.items() if len(d) > 20))

def bar_fill(frame, y, x0, x1, bgr, tol=40):
    row = frame[y, x0:x1].astype(np.int16)
    return float((np.abs(row - bgr).max(axis=1) < tol).mean())   # 0.0 to 1.0
