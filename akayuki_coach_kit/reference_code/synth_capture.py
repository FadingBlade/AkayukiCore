# REFERENCE CODE from docs/akayuki_design.md. Status: label writer tested (t20); capture needs Windows + DXcam
# synth_capture.py  (framecode.py from the test bundle must be next to it)
import dxcam, cv2, numpy as np, os, json
from framecode import decode, KP, SQ, COLS, ROWS

REGION = (0, 0, 1920, 1080)          # the Studio 3D viewport on screen: set yours
OUT, TARGET = "synth", 50_000
os.makedirs(f"{OUT}/images", exist_ok=True); os.makedirs(f"{OUT}/labels", exist_ok=True)
rng, seen, saved, rejected = np.random.default_rng(0), set(), 0, 0
cam = dxcam.create(output_color="BGR"); cam.start(region=REGION, target_fps=60)
try:
    with open(f"{OUT}/anticip.jsonl", "a") as meta:
        while saved < TARGET:
            f = cam.get_latest_frame()
            lbl = decode(f[:ROWS * SQ, :COLS * SQ])
            if lbl is None: rejected += 1; continue
            if lbl["frame"] in seen: continue
            seen.add(lbl["frame"])
            f = f.copy(); f[:ROWS * SQ, :COLS * SQ] = rng.integers(0, 255, (ROWS * SQ, COLS * SQ, 3))
            h, w = f.shape[:2]; lines = []
            for who in ("opp", "me"):
                x1, y1, x2, y2 = lbl[who + "_box"]
                if x2 - x1 < 4 or y2 - y1 < 4: continue
                kp = []
                for x, y, v in (lbl[who][k] for k in KP):
                    inside = 0 < x < w and 0 < y < h
                    vis = 2 if v else (1 if inside else 0)        # 2 visible, 1 hidden, 0 off-screen
                    kp.append(f"{x / w:.5f} {y / h:.5f} {vis}" if vis else "0 0 0")
                lines.append(f"0 {(x1 + x2) / 2 / w:.5f} {(y1 + y2) / 2 / h:.5f} "
                             f"{(x2 - x1) / w:.5f} {(y2 - y1) / h:.5f} " + " ".join(kp))
            name = f"{lbl['frame']:07d}"
            cv2.imwrite(f"{OUT}/images/{name}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(f"{OUT}/labels/{name}.txt", "w").write("\n".join(lines))
            meta.write(json.dumps({k: lbl[k] for k in ("frame", "zone", "phase", "tti_ms", "opp")}) + "\n")
            saved += 1
finally:
    cam.stop(); print(f"saved {saved}, rejected by CRC {rejected}")
