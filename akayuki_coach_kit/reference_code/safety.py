# REFERENCE CODE from docs/akayuki_design.md. Status: watchdog logic tested in t10
# safety.py
import ctypes, threading, traceback, time, atexit
user32 = ctypes.windll.user32

def roblox_focused(hwnd):
    return user32.GetForegroundWindow() == hwnd

def guarded(target, flag: threading.Event, log):
    def run(*a, **k):
        try: target(*a, **k)
        except Exception:
            log.write(traceback.format_exc()); flag.set()
    return run

class Watchdog:
    def __init__(self, threads, release_all, stale_s=0.25):
        self.threads, self.release_all, self.stale = threads, release_all, stale_s
        self.last_good = time.perf_counter(); self.paused = False
        atexit.register(release_all)
    def fresh(self):
        self.last_good = time.perf_counter(); self.paused = False
    def ok_to_send(self, hwnd):
        bad = (time.perf_counter() - self.last_good > self.stale
               or not all(t.is_alive() for t in self.threads)
               or not roblox_focused(hwnd))
        if bad and not self.paused:
            self.release_all(); self.paused = True
        return not bad
