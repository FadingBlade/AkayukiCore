"""Frame barcode, format v2 (Prompt 9). The Roblox Studio scene draws its exact labels as coloured
squares in a corner of the viewport; Python decodes them from the captured frame.

Must match studio/lua/SynthCode.lua exactly. Each square carries 6 bits (2 bits per RGB channel,
levels 0/85/170/255), so small colour errors from scaling or tone mapping don't flip bits.
Layout: 2 rows x 48 squares, 6x6 px each = 576 bits: CRC16 + payload (522 bits used).

Payload: ver 4 (=2), frame 20, clip 14, zone 3, phase 2, tti_ms 10, arena 3; then for opp and me:
blade 3, box x1 y1 x2 y2 (12 bits each), 7 keypoints x (x 12, y 12, vis 2).
vis is already the YOLO pose value: 0 off screen, 1 on screen but hidden, 2 visible.
blade is the pose class id (pose/common.py BLADE_TYPES order).

v1 (design 13.3, tests/verify/framecode_v1.py) had 11-bit coordinates (x clipped at 2047, too small
for a 2560-wide viewport) and no blade type. v1 frames fail the v2 CRC, so they are never misread.

    python studio/framecode.py          # test 20 (v2): 2000 noisy frames + the Luau vectors
Runs on Python 3.13 and 3.15 (numpy only; cv2 for the blur part of the test).
"""
import json
import pathlib
import zlib

import numpy as np

VERSION = 2
SQ, COLS, ROWS = 6, 48, 2
CODE_W, CODE_H = COLS * SQ, ROWS * SQ          # 288 x 12 px
KP = ("head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip")   # = pose/common.py KPTS
BLADES = ("katana", "katana_dual", "katana_iai", "tachi", "tachi_onehand", "tanto")
ZONES = ("none", "head", "torso", "left_arm", "right_arm", "legs")          # zone 0 = no attack
PHASES = ("idle", "pull_back", "arc")
LEVELS = np.array([0, 85, 170, 255])
TEST_CLIP = 16383
HEAD = (("ver", 4), ("frame", 20), ("clip", 14), ("zone", 3), ("phase", 2), ("tti_ms", 10), ("arena", 3))
VECTORS = pathlib.Path(__file__).resolve().parent / "luau_vectors.json"


def pack(fields):                       # list of (value, nbits) -> bit list (values clamped like Luau)
    bits = []
    for v, n in fields:
        v = min(max(int(v), 0), (1 << n) - 1)
        bits += [(v >> (n - 1 - i)) & 1 for i in range(n)]
    return bits


def payload_fields(lbl):
    f = [(VERSION, 4), (lbl["frame"] % (1 << 20), 20), (lbl["clip"] % (1 << 14), 14), (lbl["zone"], 3),
         (lbl["phase"], 2), (min(lbl["tti_ms"], 1023), 10), (lbl["arena"], 3)]
    for who in ("opp", "me"):
        d = lbl[who]
        f.append((d["blade"], 3))
        f += [(v, 12) for v in d["box"]]
        for k in KP:
            x, y, vis = d["kp"][k]
            f += [(x, 12), (y, 12), (vis, 2)]
    return f


PAYLOAD_BITS = 4 + 20 + 14 + 3 + 2 + 10 + 3 + 2 * (3 + 4 * 12 + len(KP) * 26)   # 522


def crc16(bits):
    return zlib.crc32(bytes(np.packbits(np.array(bits, np.uint8)))) & 0xFFFF


def encode_bits(lbl):
    bits = pack(payload_fields(lbl))
    bits = pack([(crc16(bits), 16)]) + bits
    return bits + [0] * (COLS * ROWS * 6 - len(bits))


def bits_to_image(bits):
    """576 bits -> the 12 x 288 BGR barcode image"""
    img = np.zeros((CODE_H, CODE_W, 3), np.uint8)
    for i in range(COLS * ROWS):
        b = bits[i * 6:(i + 1) * 6]
        r, g, bl = b[0] * 2 + b[1], b[2] * 2 + b[3], b[4] * 2 + b[5]
        y, x = divmod(i, COLS)
        img[y * SQ:(y + 1) * SQ, x * SQ:(x + 1) * SQ] = (LEVELS[bl], LEVELS[g], LEVELS[r])   # BGR
    return img


def encode(lbl):
    return bits_to_image(encode_bits(lbl))


def read_bits(code):
    """12 x 288 BGR barcode crop -> 576 bits (centre 2x2 px of each square, nearest level)"""
    c = np.asarray(code, np.float32)[:CODE_H, :CODE_W]
    sq = c.reshape(ROWS, SQ, COLS, SQ, 3)[:, 2:SQ - 2, :, 2:SQ - 2].mean((1, 3)).reshape(-1, 3)
    lv = np.abs(sq[:, :, None] - LEVELS[None, None, :]).argmin(2)          # (96, 3) in BGR order
    r, g, b = lv[:, 2], lv[:, 1], lv[:, 0]
    return np.stack([r >> 1, r & 1, g >> 1, g & 1, b >> 1, b & 1], 1).reshape(-1).tolist()


def decode(code):
    """barcode crop (BGR) -> label dict, or None if the CRC or the version doesn't match"""
    if code is None or code.shape[0] < CODE_H or code.shape[1] < CODE_W:
        return None
    bits = read_bits(code)
    pos = 0

    def take(n):
        nonlocal pos
        v = 0
        for b in bits[pos:pos + n]:
            v = (v << 1) | b
        pos += n
        return v
    crc = take(16)
    if crc16(bits[16:16 + PAYLOAD_BITS]) != crc:
        return None
    lbl = {name: take(n) for name, n in HEAD}
    if lbl.pop("ver") != VERSION:
        return None
    for who in ("opp", "me"):
        blade = take(3)
        box = tuple(take(12) for _ in range(4))
        lbl[who] = {"blade": blade, "box": box, "kp": {k: (take(12), take(12), take(2)) for k in KP}}
    return lbl


def test_pattern(vw, vh, code_x, code_y):
    """the fixed known label SynthCode.testPattern draws (13.7 round trip)"""
    def kps(seed):
        return {k: ((seed + 37 * i) % 4096, (seed * 3 + 53 * i) % 4096, i % 3) for i, k in enumerate(KP, 1)}
    return {"frame": 777777, "clip": TEST_CLIP, "zone": 3, "phase": 2, "tti_ms": 512, "arena": 5,
            "opp": {"blade": 4, "box": (101, 202, 1303, 1404), "kp": kps(1000)},
            "me": {"blade": 2, "box": (vw, vh, code_x, code_y), "kp": kps(2000)}}


def is_test_pattern(lbl):
    if lbl is None or lbl["clip"] != TEST_CLIP:
        return False
    return lbl == test_pattern(*lbl["me"]["box"])


def to_json(lbl):
    """label dict -> JSON-friendly dict (tuples become lists)"""
    return json.loads(json.dumps(lbl))


def from_json(d):
    out = {k: d[k] for k, _ in HEAD if k != "ver"}
    for who in ("opp", "me"):
        out[who] = {"blade": d[who]["blade"], "box": tuple(d[who]["box"]),
                    "kp": {k: tuple(d[who]["kp"][k]) for k in KP}}
    return out


def random_label(rng, w=2560, h=1440):
    def fighter():
        return {"blade": int(rng.integers(0, 6)), "box": tuple(int(v) for v in rng.integers(0, 4096, 4)),
                "kp": {k: (int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(0, 3))) for k in KP}}
    return {"frame": int(rng.integers(0, 1 << 20)), "clip": int(rng.integers(0, 1 << 14)),
            "zone": int(rng.integers(0, 6)), "phase": int(rng.integers(0, 3)),
            "tti_ms": int(rng.integers(0, 1024)), "arena": int(rng.integers(0, 8)),
            "opp": fighter(), "me": fighter()}


def luau_labels(seed, n):
    """the labels the Studio side drew for luau_vectors.json (MINSTD, same draw order as Luau)"""
    x = seed

    def rand(m):
        nonlocal x
        x = (x * 48271) % 2147483647
        return x % m

    def fighter():
        f = {"blade": rand(6), "box": tuple(rand(4096) for _ in range(4)), "kp": {}}
        for k in KP:
            f["kp"][k] = (rand(2560), rand(1440), rand(3))
        return f
    out = []
    for _ in range(n):
        lbl = {"frame": rand(1 << 20), "clip": rand(1 << 14), "zone": rand(6), "phase": rand(3),
               "tti_ms": rand(1500), "arena": rand(8)}
        lbl["opp"] = fighter()
        lbl["me"] = fighter()
        out.append(lbl)
    return out


def check_luau_vectors(path=VECTORS):
    """Labels encoded by SynthCode.lua inside Roblox Studio vs this encoder, bit for bit; each
    Luau barcode must also decode back to its label (tti_ms clamped to 1023)."""
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    labels = luau_labels(doc["seed"], doc["n_random"]) + [test_pattern(*doc["test_pattern"])]
    good = 0
    for lbl, hx in zip(labels, doc["hex"]):
        luau_bits = [int(b) for h in hx for b in f"{int(h, 16):04b}"]
        want = dict(lbl, tti_ms=min(lbl["tti_ms"], 1023))
        good += luau_bits == encode_bits(lbl) and decode(bits_to_image(luau_bits)) == want
    return good, len(doc["hex"])


def main():
    import cv2
    assert PAYLOAD_BITS == len(pack(payload_fields(random_label(np.random.default_rng(1))))) <= COLS * ROWS * 6 - 16
    rng = np.random.default_rng(0)
    ok = bad = wrong = 0
    for trial in range(2000):
        lbl = random_label(rng)
        img = encode(lbl).astype(np.int16)
        img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)   # colour noise / tone mapping
        if trial % 2:
            img = cv2.GaussianBlur(img, (3, 3), 0)                                    # slight blur on half
        out = decode(img)
        if out is None:
            bad += 1
        elif out == lbl:
            ok += 1
        else:
            wrong += 1
    print(f"framecode v2: {ok} decoded exactly, {bad} rejected by CRC, {wrong} silently wrong "
          f"(of 2000; noise sigma 18, blur on half; payload {PAYLOAD_BITS} + 16 CRC bits of {COLS * ROWS * 6})")
    tp = test_pattern(1920, 1080, 0, 0)
    assert decode(encode(tp)) == tp and is_test_pattern(decode(encode(tp)))
    v1 = pathlib.Path(__file__).resolve().parent.parent / "tests" / "verify" / "framecode_v1.py"
    if v1.exists():          # a v1 frame must be rejected, never misread
        import importlib.util
        spec = importlib.util.spec_from_file_location("framecode_v1", v1)
        m1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m1)
        r1 = np.random.default_rng(5)
        mis = 0
        for _ in range(500):
            l1 = {"frame": int(r1.integers(0, 2 ** 20)), "zone": 1, "phase": 1, "tti_ms": 100,
                  "opp": {k: (1, 2, 1) for k in m1.KP}, "me": {k: (3, 4, 0) for k in m1.KP},
                  "opp_box": (1, 2, 3, 4), "me_box": (5, 6, 7, 8)}
            mis += decode(m1.encode(l1)) is not None
        print(f"v1 frames read by the v2 decoder: {mis} of 500 accepted (must be 0)")
        wrong += mis
    lv = check_luau_vectors()
    if lv is None:
        print(f"Luau vectors: {VECTORS.name} missing (made in Studio, see studio/CHECKLIST.md)")
    else:
        print(f"Luau vectors (SynthCode.lua run in Roblox Studio): {lv[0]} of {lv[1]} identical bits and decodes")
        wrong += lv[1] - lv[0]
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
