"""Test 27: anticip/dataset.py reads both recorder clip formats (Prompt 6 + recorder --clip-rate capture).

A small synthetic session is written once in the default format (one clip frame per states row), then
its clips are rewritten the way `--clip-rate capture` stores them (JPEG name = grabbed-frame number,
"rows" = states row, "t_ms" = the frame's own time, an extra frame between readings). The reader must
map frames to rows, keep the labels of the row, and shorten time to contact for the in-between frames.
No GPU, no game. Needs OpenCV.
"""
import io
import json
import pathlib
import shutil
import sys
import tarfile
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from anticip import dataset as D  # noqa: E402
from anticip import labeller as L  # noqa: E402
from anticip import synth  # noqa: E402

tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_t27_"))
try:
    D.CACHE = tmp / "cache"
    a, b = tmp / "reading", tmp / "capture"
    synth.make_session(a, 8, seed=7)
    L.label_folder(a)
    shutil.copytree(a, b)
    st_t = np.load(a / "states.npz")["t_ms"].astype(np.int64)
    # rewrite b's clips in the capture layout: frame number = 2 * row (60/s), plus one frame between readings
    src = D.read_clips(a)
    (b / "clips" / "clips_000.tar").unlink()
    with tarfile.open(b / "clips" / "clips_000.tar", "w") as tar:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
        for info, jpgs in src:
            name = f"clip_{info['clip']:06d}"
            frames, rows, t_ms, boxes = [], [], [], []
            for r, box in zip(info["frames"], info["boxes"]):
                for half in (0, 1):                         # the reading itself, then a frame 16 ms later
                    n = 2 * r + half
                    add(f"{name}/{n:07d}.jpg", jpgs[r])
                    frames.append(n)
                    rows.append(r)
                    t_ms.append(int(st_t[r] + 16 * half))
                    boxes.append(box)
            add(f"{name}.json", json.dumps(dict(info, frames=frames, rows=rows, t_ms=t_ms, boxes=boxes,
                                                rate="capture")).encode())
    da, db = D.build_session(a, post=lambda s: None), D.build_session(b, post=lambda s: None)
    assert len(db["row"]) == 2 * len(da["row"])
    assert (db["row"][0::2] == da["row"]).all() and (db["row"][1::2] == da["row"]).all(), "frames mapped to rows"
    assert (db["t_ms"][0::2] == da["t_ms"]).all() and (db["t_ms"][1::2] == da["t_ms"] + 16).all()
    for k in ("zone", "miss", "swing", "mask", "aux", "path"):
        assert np.array_equal(db[k][0::2], da[k], equal_nan=True), k
    assert np.allclose(db["tti"][0::2], da["tti"], equal_nan=True)
    ok = np.isfinite(db["tti"][1::2])
    assert np.allclose(db["tti"][1::2][ok], da["tti"][ok] - 0.016, atol=1e-6), "in-between frames: 16 ms less"
    late = np.isfinite(da["tti"]) & ~ok                     # in-between frames past the contact reading
    assert not db["attack"][1::2][late].any()
    assert np.array_equal(np.asarray(db["frames"])[0::2], np.asarray(da["frames"]))
    print(f"t27 dataset capture: PASS  ({len(da['row'])} reading frames, {len(db['row'])} capture frames, "
          f"{int(late.sum())} in-between frames past contact dropped from attacks)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
