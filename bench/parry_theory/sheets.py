"""Contact sheets for eye checks: for each contact, frames i0-4 .. i0+3 (every frame) with YOLO
blades drawn (yours cyan, enemy magenta), 2 rows of 4. -> <S>/sheets/<session>_<frame>.jpg"""
import json
import pathlib
import sys

import cv2
import numpy as np

S = pathlib.Path(sys.argv[1])
ROOT = pathlib.Path(r"C:\Users\korpf\Downloads\Akayuki AI")
only = set(sys.argv[2:])
d = json.loads((S / "contacts.json").read_text())
(S / "sheets").mkdir(exist_ok=True)
paths = {p.stem: p for p in list((ROOT / "data/video").glob("*.m*")) + [ROOT / "data/heldout/session_20261126_011156.mp4"]}
by = {}
for c in d["contacts"]:
    if only and c["session"] not in only:
        continue
    by.setdefault(c["session"], []).append(c)
for sess, cs in by.items():
    sw = np.load(S / "out" / f"{sess}.swords.npz")
    cap = cv2.VideoCapture(str(paths[sess]))
    for c in cs:
        i0 = c["frame"]
        tiles = []
        for i in range(i0 - 4, i0 + 4):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(i, 0))
            ok, f = cap.read()
            if not ok:
                f = np.zeros((518, 960, 3), np.uint8)
            h, w = f.shape[:2]
            if w > 1000:
                f = cv2.resize(f, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
                h, w = f.shape[:2]
            def line(b, col):
                if np.isnan(b[0]):
                    return
                p, q = (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h))
                cv2.line(f, p, q, col, 1, cv2.LINE_AA)
                cv2.circle(f, q, 3, col, -1)
            if 0 <= i < len(sw["own"]):
                line(sw["own"][i], (255, 255, 0))
                for b in sw["en"][i]:
                    line(b, (255, 0, 255))
            cv2.putText(f, f"{i - i0:+d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            # crop the centre 60 % so blades are bigger
            y0, x0 = int(h * 0.15), int(w * 0.2)
            tiles.append(f[y0:h - y0, x0:w - x0])
        r1 = np.hstack(tiles[:4]); r2 = np.hstack(tiles[4:])
        im = np.vstack([r1, r2]); im = cv2.resize(im, (1700, int(im.shape[0] * 1700 / im.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(S / "sheets" / f"{sess}_{i0}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(sess, len(cs), flush=True)
