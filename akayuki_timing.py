"""
AKAYUKI stage timing (design 12.1): per-stage milliseconds, p50 / p95.

Used by the replay bench (bench/replay_bench.py) and, when switched on, by the live vision loop
(VisionTrack.run, flag off by default: set AKAYUKI_STAGE_TIMER=1 or pass stage_timer=True).
Percentiles are numpy's default (linear interpolation) everywhere, so bench and live agree.
"""
import collections
import time

import numpy as np


def pct(values, q):
    return float(np.percentile(np.asarray(values, np.float64), q)) if len(values) else float("nan")


def summary(values):
    """-> {n, p50, p95, mean, max} in ms (rounded to 3 decimals)"""
    v = np.asarray(values, np.float64)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "p50": round(pct(v, 50), 3), "p95": round(pct(v, 95), 3),
            "mean": round(float(v.mean()), 3), "max": round(float(v.max()), 3)}


class StageTimer:
    """Rolling window of stage times (ms). keep_all=True keeps every value (the bench)."""

    def __init__(self, names=(), window=600, keep_all=False, print_every=1.0, out=print):
        self.window, self.keep_all = window, keep_all
        self.buf = collections.OrderedDict()
        for n in names:
            self._get(n)
        self.print_every, self.out = print_every, out
        self._t_print = time.perf_counter()

    def _get(self, name):
        d = self.buf.get(name)
        if d is None:
            d = self.buf[name] = [] if self.keep_all else collections.deque(maxlen=self.window)
        return d

    def add(self, name, ms):
        self._get(name).append(ms)

    def summary(self):
        return {n: summary(d) for n, d in self.buf.items()}

    def line(self):
        return " | ".join(f"{n} p50={pct(d, 50):.1f} p95={pct(d, 95):.1f}ms"
                          for n, d in self.buf.items() if len(d) > 20)

    def maybe_print(self):
        """at most once per print_every seconds (live loop)"""
        now = time.perf_counter()
        if now - self._t_print < self.print_every:
            return
        self._t_print = now
        s = self.line()
        if s and self.out is not None:
            self.out("[stages] " + s)
