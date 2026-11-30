# REFERENCE CODE from docs/akayuki_design.md. Status: Windows only (SendInput); logic tested in tests/verify/t11_doc_code.py
# camera.py
import ctypes, collections, time

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_void_p)]
class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]   # 40 bytes on x64 (test 7)

def move_rel(dx):
    i = INPUT(0, MOUSEINPUT(dx, 0, 0, 0x0001, 0, None))
    ctypes.windll.user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(i))

class LeadAim:
    def __init__(self, kp=0.7, ema=0.5, deadzone=2, max_step=60, px_per_count=1.0):
        self.kp, self.ema, self.dz, self.max, self.g = kp, ema, deadzone, max_step, px_per_count
        self.sent = collections.deque(maxlen=240)     # (t_sent, counts)
        self.turned_px = 0.0                           # total camera turn in screen px
        self.prev_abs = None; self.v = 0.0; self.acc = 0.0

    def step(self, seen_err_px, t_cap, delay_frames=2, dt=1/60):
        moved_since = sum(c for t, c in self.sent if t > t_cap) * self.g
        turned_at_cap = self.turned_px - moved_since
        enemy_abs = seen_err_px + turned_at_cap       # enemy position in a fixed frame
        if self.prev_abs is not None:
            self.v = self.ema * (enemy_abs - self.prev_abs) + (1 - self.ema) * self.v
        self.prev_abs = enemy_abs
        e = (enemy_abs - self.turned_px) + self.v * delay_frames
        if abs(e) < self.dz: e = 0.0
        u = max(-self.max, min(self.max, self.kp * e / self.g)) + self.acc
        m = int(u); self.acc = u - m
        if m:
            move_rel(m); self.sent.append((time.perf_counter(), m)); self.turned_px += m * self.g
        return e
