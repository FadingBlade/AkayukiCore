"""Test 21: loop vs vectorised health-bar reader on one footage frame (same result, time per call)."""
import cv2, numpy as np, time, sys
c = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 'akayukimontage1.mp4'); c.set(1, 30); f = c.read()[1]
if not c.isOpened():
    sys.exit(f"skip: needs a footage video (python {__file__} <video>); 'akayukimontage1.mp4' isn't here")
XS = np.linspace(646, 1274, 20).astype(int)
def loop(f):
    hsv = cv2.cvtColor(f[1010:1040], cv2.COLOR_BGR2HSV); n = 0
    for x in XS:
        h, s, v = hsv[8:22, x - 6:x + 6].reshape(-1, 3).mean(0); n += int((s > 120 and v > 80) or v < 70)
    return n
cols = (XS[:, None] + np.arange(-6, 6)[None, :]).ravel()
def vec(f):
    hsv = cv2.cvtColor(f[1018:1032][:, cols], cv2.COLOR_BGR2HSV).reshape(14, 20, 12, 3).mean((0, 2))
    return int((((hsv[:, 1] > 120) & (hsv[:, 2] > 80)) | (hsv[:, 2] < 70)).sum())
assert loop(f) == vec(f)
for fn in (loop, vec):
    t = time.perf_counter()
    for _ in range(2000): fn(f)
    print(fn.__name__, f"{(time.perf_counter() - t) / 2000 * 1e6:.0f} us")
