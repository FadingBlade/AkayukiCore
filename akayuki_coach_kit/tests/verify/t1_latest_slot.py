"""Test 1: newest-frame mailbox vs FIFO queue.
Producer at 144 Hz, consumer that takes 12 ms per item (slower than producer).
Measures how old each frame is when the consumer starts working on it."""
import threading, time, queue, statistics

class LatestSlot:
    def __init__(self):
        self._item, self._seq = None, 0
        self._cv = threading.Condition()
    def put(self, item):
        with self._cv:
            self._item, self._seq = item, self._seq + 1
            self._cv.notify_all()
    def get_newer_than(self, seq, timeout=0.1):
        with self._cv:
            self._cv.wait_for(lambda: self._seq > seq, timeout=timeout)
            return self._seq, self._item

def run(mode, seconds=3.0, prod_hz=144, work_s=0.012):
    stop = threading.Event()
    slot, q = LatestSlot(), queue.Queue()
    def producer():
        period = 1 / prod_hz
        nxt = time.perf_counter()
        while not stop.is_set():
            t = time.perf_counter()
            (slot.put(t) if mode == "slot" else q.put(t))
            nxt += period
            time.sleep(max(0, nxt - time.perf_counter()))
    th = threading.Thread(target=producer, daemon=True); th.start()
    ages, seq, t_end = [], 0, time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        if mode == "slot":
            seq, t_cap = slot.get_newer_than(seq)
        else:
            t_cap = q.get()
        ages.append((time.perf_counter() - t_cap) * 1e3)
        time.sleep(work_s)  # simulated detector
    stop.set()
    tail = ages[len(ages)//2:]  # steady state
    return statistics.median(tail), max(tail), len(ages)

for mode in ("queue", "slot"):
    med, mx, n = run(mode)
    print(f"{mode:5s}: frame age when processed  median={med:7.1f} ms  max={mx:7.1f} ms  ({n} frames)")
