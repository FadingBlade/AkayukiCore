# v1 barcode (design 13.3), kept for reference; the format in use is v2: studio/framecode.py (test 20 = tests/verify/framecode.py)
"""Frame barcode: the Roblox Studio scene draws its exact labels as coloured squares in the top-left
corner; Python decodes them from the captured frame. Each square carries 6 bits (2 bits per RGB
channel, levels 0/85/170/255), so small colour errors from scaling or tone mapping don't flip bits.
Layout: 2 rows x 48 squares, 6x6 px each, = 576 bits: CRC16 + payload.
Must match the Luau encoder in the doc exactly."""
import numpy as np, zlib

SQ, COLS, ROWS = 6, 48, 2
KP = ["head", "chest", "hips", "l_hand", "r_hand", "hilt", "tip"]   # per fighter
LEVELS = np.array([0, 85, 170, 255])

def pack(fields):                       # list of (value, nbits) -> bit list
    bits = []
    for v, n in fields: bits += [(int(v) >> (n - 1 - i)) & 1 for i in range(n)]
    return bits

def payload_fields(lbl):
    f = [(lbl["frame"], 20), (lbl["zone"], 3), (lbl["phase"], 2), (min(lbl["tti_ms"], 1023), 10)]
    for who in ("opp", "me"):
        f += [(v, 11) for v in lbl[who + "_box"]]          # x1, y1, x2, y2
        for k in KP:
            x, y, vis = lbl[who][k]
            f += [(x, 11), (y, 11), (vis, 1)]
    return f

def encode(lbl):
    bits = pack(payload_fields(lbl))
    crc = zlib.crc32(bytes(np.packbits(bits))) & 0xFFFF
    bits = pack([(crc, 16)]) + bits
    bits += [0] * (COLS * ROWS * 6 - len(bits))
    img = np.zeros((ROWS * SQ, COLS * SQ, 3), np.uint8)
    for i in range(COLS * ROWS):
        b = bits[i * 6:(i + 1) * 6]; r, g, bl = b[0] * 2 + b[1], b[2] * 2 + b[3], b[4] * 2 + b[5]
        y, x = divmod(i, COLS)
        img[y * SQ:(y + 1) * SQ, x * SQ:(x + 1) * SQ] = (LEVELS[bl], LEVELS[g], LEVELS[r])   # BGR
    return img

def decode(corner):
    bits = []
    for i in range(COLS * ROWS):
        y, x = divmod(i, COLS)
        px = corner[y * SQ + 2:(y + 1) * SQ - 2, x * SQ + 2:(x + 1) * SQ - 2].reshape(-1, 3).mean(0)  # centre of square
        bl, g, r = [int(np.abs(LEVELS - c).argmin()) for c in px]
        bits += [r >> 1, r & 1, g >> 1, g & 1, bl >> 1, bl & 1]
    def take(n):
        nonlocal bits
        v = 0
        for b in bits[:n]: v = (v << 1) | b
        bits = bits[n:]; return v
    crc = take(16); rest = bits[:]
    names = ["frame", "zone", "phase", "tti_ms"]; lbl = {}
    for n, w in zip(names, (20, 3, 2, 10)): lbl[n] = take(w)
    for who in ("opp", "me"):
        lbl[who + "_box"] = tuple(take(11) for _ in range(4))
        lbl[who] = {k: (take(11), take(11), take(1)) for k in KP}
    used = sum(n for _, n in payload_fields(lbl))
    ok = (zlib.crc32(bytes(np.packbits(rest[:used]))) & 0xFFFF) == crc
    return lbl if ok else None

if __name__ == "__main__":
    import cv2
    rng = np.random.default_rng(0); ok = bad = wrong = 0
    for trial in range(2000):
        lbl = {"frame": int(rng.integers(0, 2**20)), "zone": int(rng.integers(0, 6)), "phase": int(rng.integers(0, 3)),
               "tti_ms": int(rng.integers(0, 1024)),
               "opp": {k: (int(rng.integers(0, 1920)), int(rng.integers(0, 1080)), int(rng.integers(0, 2))) for k in KP},
               "me": {k: (int(rng.integers(0, 1920)), int(rng.integers(0, 1080)), int(rng.integers(0, 2))) for k in KP},
               "opp_box": tuple(int(v) for v in rng.integers(0, 1920, 4)), "me_box": tuple(int(v) for v in rng.integers(0, 1920, 4))}
        img = encode(lbl).astype(np.int16)
        img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)   # colour noise / tone mapping
        if trial % 2: img = cv2.GaussianBlur(img, (3, 3), 0)                          # slight blur on half
        out = decode(img)
        if out is None: bad += 1
        elif out == lbl: ok += 1
        else: wrong += 1
    print(f"framecode: {ok} decoded exactly, {bad} rejected by CRC, {wrong} silently wrong (of 2000; noise sigma 18, blur on half)")
