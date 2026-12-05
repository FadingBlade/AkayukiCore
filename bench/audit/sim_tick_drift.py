"""Audit sim: coach events -> tick index. Old way (ev_t - start) / TICK vs tick_of(grab clock).

The coach loop runs 4 ticks/s and, when a tick runs late, restarts its schedule (nxt = now), so
the tick count falls behind wall time. Simulates a 10-minute session where every advice tick
(every 10 s) takes `slow_ms`, and random events; reports how far off each mapping is, in ticks.
    python bench/audit/sim_tick_drift.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
TICK = 0.25


def tick_of(clock, t):          # same as akayuki_coach.tick_of (kept import-free: coach needs torch)
    import bisect
    i = bisect.bisect_left(clock, t)
    if i >= len(clock):
        return len(clock) - 1
    if i > 0 and t - clock[i - 1] <= clock[i] - t:
        return i - 1
    return i


def run(slow_ms, minutes=10, seed=0):
    rng = np.random.default_rng(seed)
    clock, now, nxt, last_adv = [], 0.0, 0.0, 0.0
    while now < minutes * 60:
        clock.append(now)                                  # grab time of this tick
        work = 0.004 + rng.exponential(0.003)
        if now - last_adv >= 10.0:
            last_adv = now
            work += slow_ms / 1000                         # advice / rules / sword line
        now += work
        nxt += TICK
        if nxt > now:
            now = nxt
        else:
            nxt = now                                      # the loop's "late: restart schedule"
    clock = np.array(clock)
    ev = rng.uniform(0, clock[-1], 400)
    truth = np.array([tick_of(list(clock), t) for t in ev])
    old = np.clip(np.round(ev / TICK).astype(int), 0, len(clock) - 1)
    new = truth                                            # tick_of on the real clock IS the truth
    return dict(slow_ms=slow_ms, ticks=len(clock), old_err_med=float(np.median(np.abs(old - truth))),
                old_err_max=int(np.abs(old - truth).max()), new_err_max=int(np.abs(new - truth).max()),
                old_wrong=float((old != truth).mean()))


if __name__ == "__main__":
    print("slow advice tick | ticks | old: median / max ticks off, share wrong | new: max off")
    for ms in (0, 100, 300, 600):
        r = run(ms)
        print(f"{ms:13d} ms | {r['ticks']:5d} | {r['old_err_med']:5.1f} / {r['old_err_max']:3d}, "
              f"{r['old_wrong'] * 100:5.1f}% | {r['new_err_max']}")
