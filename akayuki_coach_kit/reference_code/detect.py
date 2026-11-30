# REFERENCE CODE from docs/akayuki_design.md. Status: needs Ultralytics + GPU
# detect.py
import threading, time, numpy as np, cv2
from ultralytics import YOLO

class Detector(threading.Thread):
    def __init__(self, engine, frames, out, stop, crop=640):
        super().__init__(daemon=True, name="detect")
        self.m = YOLO(engine, task="detect")
        self.frames, self.out, self.stop, self.c = frames, out, stop, crop; self.last_xy = None
        self.lost = 0
    def run(self):
        seq = 0
        while not self.stop.is_set():
            seq, item = self.frames.get_newer_than(seq)
            if item is None: continue
            t_cap, t_present, f = item
            h, w = f.shape[:2]
            cx, cy = self.last_xy or (w // 2, h // 3)          # follow the opponent, not the screen centre
            x0 = int(min(max(cx - self.c // 2, 0), w - self.c)); y0 = int(min(max(cy - self.c // 2, 0), h - self.c))
            use_crop = self.lost < 5 and h >= self.c and w >= self.c
            img = f[y0:y0+self.c, x0:x0+self.c] if use_crop else f
            r = self.m.predict(img, imgsz=self.c, conf=0.30, max_det=8, verbose=False)[0]
            b = r.boxes.data.cpu().numpy()               # x1,y1,x2,y2,conf,cls
            if use_crop and len(b): b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
            enemy = b[b[:, 5] == 0] if len(b) else b
            self.lost = 0 if len(enemy) else self.lost + 1
            crop96 = None
            if len(enemy):
                x1, y1, x2, y2 = enemy[enemy[:, 4].argmax(), :4]
                self.last_xy = ((x1+x2)/2, (y1+y2)/2)
                cx, cy, s = (x1+x2)/2, (y1+y2)/2, max(x2-x1, y2-y1) * 1.3
                xa, ya = int(max(cx - s/2, 0)), int(max(cy - s/2, 0))
                xb, yb = int(min(cx + s/2, w)), int(min(cy + s/2, h))
                if xb - xa > 8 and yb - ya > 8:
                    crop96 = cv2.resize(f[ya:yb, xa:xb], (96, 96), interpolation=cv2.INTER_AREA)
            self.out.put((t_cap, time.perf_counter(), b, crop96, f))
