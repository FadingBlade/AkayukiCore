"""Test 15: swing length from footage: track saturated-red blade-trail area per frame (59-69 s)."""
import cv2, numpy as np, sys
c = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 'akayukimontage1.mp4'); fps = 60
s0, s1 = int(59.2 * fps), int(69.0 * fps); c.set(cv2.CAP_PROP_POS_FRAMES, s0); area = []
for i in range(s0, s1):
    ok, f = c.read()
    if not ok: break
    hsv = cv2.cvtColor(f[100:950], cv2.COLOR_BGR2HSV)
    area.append((((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 90)).mean())
a = np.array(area); on = a > max(np.median(a) * 4, 0.004); runs, i = [], 0
while i < len(on):
    if on[i]:
        j = i
        while j < len(on) and on[j]: j += 1
        if j - i >= 3: runs.append((i, j))
        i = j
    else: i += 1
print([(round((s0 + r[0]) / fps, 2), round((r[1] - r[0]) / fps * 1000)) for r in runs])
