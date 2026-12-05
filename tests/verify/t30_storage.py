#!/usr/bin/env python3
"""
t30: storage savings (docs/storage.md) change no data.

Records the same synthetic attack twice with recorder v2, once per clip pack ("zip" = one stored
zip per clip inside the tar shard, the default since 5 Dec; "files" = one tar member per JPEG, the
layout before), and checks:
  - iter_clip_shard() gives the same names and the same JPEG bytes from both shards
  - anticip.dataset.read_clips() gives the same clips from both (it reads old shards as before)
  - akayuki_reccheck passes on both folders
  - the "zip" shard is smaller
  - CLIP_JPEG_OPTIMIZE (optimised Huffman tables) decodes to exactly the pixels of a plain JPEG
    at the same quality, and is smaller
Runs in a few seconds on the CPU, on .venv-live (3.13) or .venv-lab (3.15). Needs OpenCV and the
coach's imports (akayuki_vision).
"""
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import cv2  # noqa: E402
import akayuki_recorder as R  # noqa: E402
import akayuki_reccheck as RC  # noqa: E402
import akayuki_vision as V  # noqa: E402
from anticip import dataset as D  # noqa: E402

H, W = 1432, 2552


def frame(k, rng):
    a = rng.integers(0, 60, (H, W, 4), dtype=np.uint8)          # noisy background: JPEGs of a real size
    x, y = 600 + 24 * k, 700
    a[y - 30:y + 30, x - 30:x + 30, :3] = (40, 200, 255)
    return a, x


def record(folder, pack):
    rng = np.random.default_rng(7)                               # same frames for both packs
    meta = R.session_meta(control_mode="free", game_version="test")
    rec = R.Recorder(folder, meta, keys=False, mouse=False, hard=False, clip_pack=pack)
    vi = V.VI
    for k in range(60):                                          # 2 s of readings at 30/s
        arr, x = frame(k, rng)
        row = np.zeros(len(V.VIS_COLS), np.float32)
        row[vi["en_seen"]] = 1
        if 10 <= k < 20:
            row[vi["en_turn_peak"]] = 8.0                         # windup
        if k == 25:
            row[vi["clash"]] = 1.0
        en = {"id": 1, "hilt": (x / W, 660 / H), "tip": (x / W, 740 / H)}
        rec.on_reading(k / 30, arr, None, row, {"enemy": en, "enemies": [en], "names": [], "dead": False})
    s = rec.close()
    assert s["error"] is None, s
    return folder


def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    out = {p: record(tmp / p, p) for p in R.CLIP_PACKS}
    shards = {p: next((f / "clips").glob("clips_*.tar")) for p, f in out.items()}
    got = {p: list(R.iter_clip_shard(s)) for p, s in shards.items()}
    jz = {n: d for n, d in got["zip"] if n.endswith(".jpg")}
    jf = {n: d for n, d in got["files"] if n.endswith(".jpg")}
    assert jz and list(jz) == list(jf), "different JPEG names / order"
    assert all(jz[n] == jf[n] for n in jz), "JPEG bytes differ between packs"
    infos = {p: [json.loads(d) for n, d in g if n.endswith(".json")] for p, g in got.items()}
    for a, b in zip(infos["zip"], infos["files"]):
        assert a.pop("pack") == "zip" and a == b, (a, b)
    rc = {p: D.read_clips(f) for p, f in out.items()}
    assert len(rc["zip"]) == len(rc["files"]) > 0
    for (ia, ja), (ib, jb) in zip(rc["zip"], rc["files"]):
        assert ja == jb and ia["frames"] == ib["frames"]
    for p, f in out.items():
        res = RC.check(f)
        assert not res["fail"], (p, res["fail"])
        m = json.loads((f / "meta.json").read_text())["clips"]
        assert m["pack"] == p and m["jpeg_optimize"] is R.CLIP_JPEG_OPTIMIZE
    sz = {p: s.stat().st_size for p, s in shards.items()}
    print(f"{len(jz)} clip JPEGs: shard files {sz['files']} B, zip {sz['zip']} B "
          f"({100 * (1 - sz['zip'] / sz['files']):.0f}% smaller), same bytes")
    assert sz["zip"] < sz["files"]

    # optimised Huffman tables: same pixels, fewer bytes
    plain = opt = 0
    for n, d in jz.items():
        img = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
        ok, b0 = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, R.CLIP_JPEG_Q])
        ok, b1 = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, R.CLIP_JPEG_Q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
        assert np.array_equal(cv2.imdecode(b0, cv2.IMREAD_COLOR), cv2.imdecode(b1, cv2.IMREAD_COLOR)), n
        plain, opt = plain + b0.nbytes, opt + b1.nbytes
    print(f"JPEG optimize: {plain} -> {opt} B ({100 * (1 - opt / plain):.0f}% smaller), identical pixels")
    assert opt < plain
    print("t30 OK")


if __name__ == "__main__":
    main()
