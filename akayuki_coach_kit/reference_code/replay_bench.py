# REFERENCE CODE from docs/akayuki_design.md. Status: tested on the montage (t19)
# replay_bench.py
import cv2, time, json, sys, numpy as np, collections, statistics

class VideoSource:
    """Stand-in for the DXcam thread: yields (t, frame) at the video's own timing."""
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
    """Stage: 20-segment bar reader with the 0.5 s persistence filter (5.2)."""
    XS = np.linspace(646, 1274, 20).astype(int)          # 1920x1080 HUD layout
    def __init__(self, hold_s=0.5):
        self.hold, self.cand, self.cand_t, self.value, self.events = hold_s, None, 0, None, []
    def __call__(self, f, t):
        hsv = cv2.cvtColor(f[1010:1040], cv2.COLOR_BGR2HSV); n = 0
        for x in self.XS:
            h, s, v = hsv[8:22, x - 6:x + 6].reshape(-1, 3).mean(0)
            n += int((s > 120 and v > 80) or v < 70)
        if n != self.cand: self.cand, self.cand_t = n, t
        if self.cand != self.value and t - self.cand_t >= self.hold:
            if self.value is not None and self.cand < self.value:
                self.events.append(("hit_taken", round(self.cand_t, 2), self.value, self.cand))
            self.value = self.cand
        return {"bar": n, "bar_filtered": self.value}

def run(path, stages, realtime=False):
    timings = collections.defaultdict(list); rows = []
    for t, f in VideoSource(path, realtime):
        row = {"t": round(t, 3)}
        for name, stage in stages.items():
            t0 = time.perf_counter(); row.update(stage(f, t))
            timings[name].append((time.perf_counter() - t0) * 1e3)
        rows.append(row)
    for name, d in timings.items():
        print(f"{name}: p50 {statistics.median(d):.2f} ms, p95 {statistics.quantiles(d, n=20)[18]:.2f} ms")
    return rows

if __name__ == "__main__":
    bar = HealthBar()
    run(sys.argv[1], {"healthbar": bar}, realtime="--realtime" in sys.argv)
    json.dump({"events": bar.events}, open("bench_result.json", "w"))   # compare runs with a diff
