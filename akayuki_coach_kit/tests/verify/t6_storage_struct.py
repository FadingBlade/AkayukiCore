"""Test 6: storage formats + Test 7: Windows INPUT struct layout + Test 8: GRU step compute cost."""
import io, ctypes, time, numpy as np, cv2

# ---- storage: 30 min of 60 Hz play ----
rng = np.random.default_rng(0)
N, D = 30 * 60 * 60, 14
t = np.arange(N) / 60
states = np.stack([np.sin(t * (0.3 + 0.2 * k)) + 0.02 * rng.normal(size=N) for k in range(D)], 1).astype(np.float32)
actions = (rng.random((N, 6)) < 0.08)
def size(**arrs):
    b = io.BytesIO(); np.savez_compressed(b, **arrs); return b.tell()
raw32 = states.nbytes + actions.astype(np.float32).nbytes
s32 = size(s=states, a=actions.astype(np.float32))
s16 = size(s=states.astype(np.float16), a=np.packbits(actions, axis=1))
q8 = np.clip(np.round((states + 1.5) / 3 * 255), 0, 255).astype(np.uint8)
s8 = size(s=q8, a=np.packbits(actions, axis=1))
err16 = np.abs(states.astype(np.float16).astype(np.float32) - states).max()
print(f"states+actions, 30 min: raw float32 {raw32/1e6:.1f} MB | npz float32 {s32/1e6:.1f} MB | "
      f"npz float16 + packed bits {s16/1e6:.1f} MB (max error {err16:.4f}) | uint8 {s8/1e6:.1f} MB")

# ---- event crops: 96x96 enemy crops, JPEG q90 vs raw (synthetic scene: shapes + gradient + noise) ----
def fake_crop(i):
    img = np.zeros((96, 96, 3), np.uint8)
    img[:] = np.linspace(40, 160, 96, dtype=np.uint8)[:, None, None]
    cv2.ellipse(img, (48, 50), (18, 34), 0, 0, 360, (60, 60, 200), -1)
    cv2.line(img, (48, 40), (48 + int(30*np.cos(i/5)), 40 - int(30*np.sin(i/5))), (230, 230, 230), 3)
    return cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
jpg = [len(cv2.imencode(".jpg", fake_crop(i), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]) for i in range(200)]
per = np.mean(jpg)
event_frames = 1400 * 45   # ~1400 attacks per 30 min x 45 frames around each (0.75 s)
print(f"96x96 crop: raw {96*96*3/1e3:.1f} KB, JPEG q90 {per/1e3:.1f} KB (synthetic) -> "
      f"every frame 30 min: {N*per/1e9:.2f} GB; event-only (45 frames x 1400 attacks): {event_frames*per/1e6:.0f} MB")

# ---- Windows INPUT struct with Windows type sizes (LONG/DWORD = 4 bytes, ULONG_PTR = 8 on x64) ----
class MI(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_int32), ("dy", ctypes.c_int32), ("mouseData", ctypes.c_uint32),
                ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("dwExtraInfo", ctypes.c_void_p)]
class KI(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_uint16), ("wScan", ctypes.c_uint16), ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32), ("dwExtraInfo", ctypes.c_void_p)]
class U(ctypes.Union):
    _fields_ = [("mi", MI), ("ki", KI)]
class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("u", U)]
print(f"sizeof(INPUT) = {ctypes.sizeof(INPUT)} (Windows x64 expects 40)")

# ---- GRU single step compute (numpy, hidden 96, input 14+feat 16) ----
H, I = 96, 30
W = rng.normal(0, .1, (3*H, I)).astype(np.float32); U_ = rng.normal(0, .1, (3*H, H)).astype(np.float32)
h = np.zeros(H, np.float32); x = rng.normal(size=I).astype(np.float32)
sig = lambda z: 1/(1+np.exp(-z))
def step(x, h):
    a, b = W @ x, U_ @ h
    z = sig(a[:H] + b[:H]); r = sig(a[H:2*H] + b[H:2*H]); n = np.tanh(a[2*H:] + r * b[2*H:])
    return (1 - z) * n + z * h
for _ in range(100): h = step(x, h)
t0 = time.perf_counter();
for _ in range(10000): h = step(x, h)
print(f"GRU step (hidden 96) in plain numpy: {(time.perf_counter()-t0)/10000*1e6:.1f} us per frame; "
      f"multiply-adds per step: {3*H*(I+H):,}")
