"""Test 16: event-feed OCR (offline) on footage frames with known lines. Needs tesseract + pytesseract."""
import cv2, numpy as np, pytesseract, re, sys
c = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 'akayukimontage1.mp4')
if not c.isOpened():
    sys.exit(f"skip: needs a footage video (python {__file__} <video>); 'akayukimontage1.mp4' isn't here")
def frame(t): c.set(cv2.CAP_PROP_POS_FRAMES, int(t * 60)); return c.read()[1]
def feed_img(f):
    hsv = cv2.cvtColor(f[380:560, 1300:1900], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 2] > 175) & (hsv[..., 1] < 90) | ((hsv[..., 1] > 100) & (hsv[..., 2] > 150))
    return cv2.resize(np.where(m, 0, 255).astype(np.uint8), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
truths = {1.0: [("Severed", "left arm"), ("Wounded", "body"), ("Severed", "right arm")], 26.0: [("Wounded", "right arm"), ("Killed", "")],
          54.2: [("Wounded", "left arm"), ("Severed", "right arm"), ("Wounded", "body")],
          55.2: [("Wounded", "left arm"), ("Severed", "right arm"), ("Wounded", "body"), ("Wounded", "right arm"), ("Killed", "")],
          63.6: [("Severed", "right arm"), ("Killed", "")]}
tot = v_ok = p_ok = 0
for t, tr in truths.items():
    lines = [l for l in pytesseract.image_to_string(feed_img(frame(t)), config='--psm 6').upper().splitlines() if re.search(r'SEVER|WOUND|KILL|WON', l)]
    for v, p in tr:
        tot += 1; cand = [l for l in lines if v.upper()[:5] in l]; v_ok += bool(cand)
        p_ok += bool(cand) and (p == "" or any(p.upper().replace(" ", "") in l.replace(" ", "") for l in cand))
print(f"events {tot}: verb {v_ok}, verb+part {p_ok}")
