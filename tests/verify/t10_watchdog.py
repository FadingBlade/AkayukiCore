"""Test 10: watchdog. A fake detector thread crashes after 1 s; the act loop must release all held
keys within 250 ms of the last good detection and stop sending input."""
import threading, time
class LatestSlot:
    def __init__(self): self._i, self._s, self._cv = None, 0, threading.Condition()
    def put(self, x):
        with self._cv: self._i, self._s = x, self._s + 1; self._cv.notify_all()
    def get_newer_than(self, s, timeout=0.05):
        with self._cv: self._cv.wait_for(lambda: self._s > s, timeout=timeout); return self._s, self._i
held, log, stop = set(), [], threading.Event()
def release_all(): held.clear(); log.append(("release_all", time.perf_counter()))
def detector(slot):
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end: slot.put(time.perf_counter()); time.sleep(1/60)
    raise RuntimeError("simulated TensorRT crash")
def guarded(fn, *a):
    try: fn(*a)
    except Exception as e: log.append(("thread_error", time.perf_counter(), str(e)))
slot = LatestSlot(); th = threading.Thread(target=guarded, args=(detector, slot), daemon=True); th.start()
seq, last_good, sent_after_stale, paused = 0, time.perf_counter(), 0, False
t_stop = time.perf_counter() + 2.0
while time.perf_counter() < t_stop:
    new_seq, item = slot.get_newer_than(seq)
    now = time.perf_counter()
    if new_seq > seq: seq, last_good, paused = new_seq, now, False; held.add("w")   # normal: hold W
    if (now - last_good > 0.25 or not th.is_alive()) and not paused:
        release_all(); paused = True
    if paused and held: sent_after_stale += 1
crash_t = [l[1] for l in log if l[0] == "thread_error"][0]
rel_t = [l[1] for l in log if l[0] == "release_all"][0]
print(f"detector crashed; keys released {1000*(rel_t-crash_t):.0f} ms after the crash; keys held while paused: {len(held)}; inputs after stale: {sent_after_stale}")
