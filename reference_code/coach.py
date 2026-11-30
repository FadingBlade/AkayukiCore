# REFERENCE CODE from docs/akayuki_design.md. Status: skeleton: imports modules you still have to write (vision, policy, config)
# coach.py: the act thread (main)
import threading, time, ctypes
from capture import Capture, LatestSlot, roblox_rect
from vision import VisionThread            # detector + anticipation net (sections 4-5)
from camera import LeadAim
from parry import ParryScheduler
from policy import PolicyRunner, KeyGates  # GRU + gates (7.2-7.3)
from safety import Watchdog, guarded
from helpers import StageTimer
from config import load_config

cfg = load_config("config.toml")
stop, fault = threading.Event(), threading.Event()
frames, vis = LatestSlot(), LatestSlot()
threads = [threading.Thread(target=guarded(Capture(frames, stop).run, fault, cfg.log), daemon=True),
           threading.Thread(target=guarded(VisionThread(cfg, frames, vis, stop).run, fault, cfg.log), daemon=True)]
for t in threads: t.start()

hwnd, _ = roblox_rect()
aim = LeadAim(px_per_count=cfg.px_per_count)
parry = ParryScheduler(cfg.ping_ms, offset_ms=cfg.parry_offset_ms, tti_fallback=cfg.tti_by_type)
policy, gates = PolicyRunner(cfg), KeyGates(cfg)
dog = Watchdog(threads, gates.release_all)
timer = StageTimer(["vision", "act", "total"])
ctypes.windll.winmm.timeBeginPeriod(1)
seq = 0
try:
    while not stop.is_set():
        new, v = vis.get_newer_than(seq, timeout=parry.wake_in(time.perf_counter()))  # wakes on time for a parry
        fresh = new > seq
        if fresh: seq = new; dog.fresh()
        if fault.is_set() or not dog.ok_to_send(hwnd) or v is None:
            continue
        now = time.perf_counter()
        ev = parry.update(now, v.t_cap, v.type_probs, v.tti, cfg.tti_head_ok)  # runs on timer wake-ups too
        probs = None
        if fresh:                                  # aim and GRU step once per new frame only
            aim.step(v.aim_err_px, v.t_cap)
            probs = policy.step(v.state, v.embedding)
        gates.apply(probs, ev, now, cfg.difficulty)
        t_in = time.perf_counter()
        timer.add("vision", (v.t_vision - v.t_cap) * 1e3); timer.add("act", (t_in - now) * 1e3)
        timer.add("total", (t_in - v.t_cap) * 1e3); timer.maybe_print()
finally:
    gates.release_all(); stop.set(); ctypes.windll.winmm.timeEndPeriod(1)
