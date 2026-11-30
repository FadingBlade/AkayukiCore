"""Replay test bench: feed a recorded session through pipeline stages as if it were live, with the
original frame timing, and score each stage against labels. Deterministic: same video + same code
= same numbers, so every change can be compared on identical footage.

Usage:  python replay_bench.py session.mp4 [--realtime]
A 'stage' is any callable(frame_bgr, t_seconds) -> dict. Add your detector, anticipation net, etc.
"""
import cv2, time, json, sys, numpy as np, collections, statistics

class VideoSource:
    """Drop-in stand-in for the DXcam capture thread: yields (t_cap, frame) at the video's timing.
    realtime=True sleeps to the original clock, so latency/dropped-frame behaviour matches live play."""
    def __init__(self, path, realtime=False):
        self.cap = cv2.VideoCapture(path); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60
        self.realtime = realtime
    def __iter__(self):
        i, t0 = 0, time.perf_counter()
        while True:
            ok, f = self.cap.read()
            if not ok: return
            t = i / self.fps
            if self.realtime:
                lag = t - (time.perf_counter() - t0)
                if lag > 0: time.sleep(lag)
            yield t, f; i += 1

class HealthBar:
    """Stage: 20-segment bar reader with a persistence filter (doc 5.2 / test 14)."""
    XS = np.linspace(646, 1274, 20).astype(int)
    def __init__(self, hold_s=0.5): self.hold, self.cand, self.cand_t, self.value, self.events = hold_s, None, 0, None, []
    def __call__(self, f, t):
        hsv = cv2.cvtColor(f[1010:1040], cv2.COLOR_BGR2HSV); n = 0
        for x in self.XS:
            h, s, v = hsv[8:22, x - 6:x + 6].reshape(-1, 3).mean(0); n += int((s > 120 and v > 80) or v < 70)
        if n != self.cand: self.cand, self.cand_t = n, t
        if self.cand != self.value and t - self.cand_t >= self.hold:
            if self.value is not None and self.cand < self.value: self.events.append(("hit_taken", round(self.cand_t, 2), self.value, self.cand))
            self.value = self.cand
        return {"bar": n, "bar_filtered": self.value}

def run(path, stages, realtime=False, cuts=()):
    timings = collections.defaultdict(list); out = []
    for t, f in VideoSource(path, realtime):
        row = {"t": round(t, 3)}
        for name, st in stages.items():
            t0 = time.perf_counter(); row.update(st(f, t)); timings[name].append((time.perf_counter() - t0) * 1e3)
        out.append(row)
    for name, d in timings.items():
        print(f"stage {name:10s} p50 {statistics.median(d):6.2f} ms  p95 {statistics.quantiles(d, n=20)[18]:6.2f} ms  frames {len(d)}")
    return out

if __name__ == "__main__":
    path = sys.argv[1]; bar = HealthBar()
    rows = run(path, {"healthbar": bar}, realtime="--realtime" in sys.argv)
    cuts = [8.0, 11.2, 14.4, 19.2, 20.0, 20.6, 26.1, 28.8, 31.9, 35.0, 38.0, 41.2, 42.6, 49.6, 52.8, 55.5, 59.0, 60.1, 61.7, 62.5]
    ev = [e for e in bar.events if all(abs(e[1] - c) > 0.3 for c in cuts)]
    raw_changes = sum(1 for a, b in zip(rows, rows[1:]) if a["bar"] != b["bar"])
    print("raw bar changes:", raw_changes, "| filtered hit_taken events (montage cuts excluded):", ev)
    json.dump({"events": bar.events}, open("bench_result.json", "w"))
