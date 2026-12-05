#!/usr/bin/env python3
"""
AKAYUKI storage bench (docs/storage.md): how much smaller could the files the program writes be,
what does it cost in time, and is the data still exactly the same? Reads only; it writes its trial
copies to a temp folder and deletes them.

    python bench/storage_bench.py                          every session .npz + every v2 clip shard
    python bench/storage_bench.py --npz data/sessions/session_20261204_194600.npz --clips ""
    python bench/storage_bench.py --out bench/storage.json

Session .npz (frames uint8 [N, 64, 112, 3] + small arrays), each rewritten with:
    deflate6   np.savez_compressed (what the coach writes now)
    deflate9   same format, zlib level 9
    bzip2 / lzma   other zip methods: np.load still reads them on any Python, no reader change
    webp-ll    frames as lossless WebP (a new format: readers would need a change)
  size, write s, full load s (best of 3), identical arrays?
  (zstd inside a zip needs Python 3.14+ (zipfile.ZIP_ZSTANDARD): .venv-live (3.13) couldn't read it.)
Clip shards (data/sessions/<v2 folder>/clips/*.tar and bench/runs/*/clips/*.tar):
    JPEG optimize   optimised Huffman tables: same pixels? bytes, encode ms per crop
    pack zip        one stored zip per clip inside the tar (akayuki_recorder CLIP_PACKS): bytes
"""
import argparse
import io
import json
import pathlib
import sys
import tarfile
import tempfile
import time
import zipfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_recorder as R  # noqa: E402

try:
    import cv2
except Exception:
    cv2 = None

NPZ_METHODS = {"deflate6": (zipfile.ZIP_DEFLATED, None), "deflate9": (zipfile.ZIP_DEFLATED, 9),
               "bzip2": (zipfile.ZIP_BZIP2, 9), "lzma": (zipfile.ZIP_LZMA, None)}


def _write_npz(path, arrays, ctype, level):
    from numpy.lib import format as F
    with zipfile.ZipFile(path, "w", compression=ctype, compresslevel=level) as z:
        for k, v in arrays.items():
            with z.open(k + ".npy", "w", force_zip64=True) as f:
                F.write_array(f, np.asanyarray(v), allow_pickle=False)


def _load(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _best_of(fn, n=3):
    best = 1e9
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def bench_npz(paths, tmp):
    tot = {m: {"bytes": 0, "write_s": 0.0, "load_s": 0.0, "identical": True}
           for m in ["original", *NPZ_METHODS, "webp-ll"]}
    for p in paths:
        ref = _load(p)
        o = tot["original"]
        o["bytes"] += p.stat().st_size
        o["load_s"] += _best_of(lambda: _load(p))[0]
        for name, (ct, lv) in NPZ_METHODS.items():
            q = tmp / f"t_{name}.npz"
            t = time.perf_counter()
            _write_npz(q, ref, ct, lv)
            r = tot[name]
            r["write_s"] += time.perf_counter() - t
            r["bytes"] += q.stat().st_size
            lt, got = _best_of(lambda: _load(q))
            r["load_s"] += lt
            r["identical"] &= all(np.array_equal(ref[k], got[k]) and ref[k].dtype == got[k].dtype for k in ref)
            q.unlink()
        if cv2 is not None and "frames" in ref:
            fr = ref["frames"]
            t = time.perf_counter()
            bufs = [cv2.imencode(".webp", x, [cv2.IMWRITE_WEBP_QUALITY, 101])[1] for x in fr]   # 101 = lossless
            r = tot["webp-ll"]
            r["write_s"] += time.perf_counter() - t
            rest = sum(zipfile.ZipFile(p).getinfo(k + ".npy").compress_size for k in ref if k != "frames")
            r["bytes"] += sum(b.nbytes for b in bufs) + rest
            lt, back = _best_of(lambda: np.stack([cv2.imdecode(b, cv2.IMREAD_UNCHANGED) for b in bufs]), 1)
            r["load_s"] += lt
            r["identical"] &= bool(np.array_equal(back, fr))
        print(f"  {p.name}: done", flush=True)
    base = tot["original"]["bytes"]
    for v in tot.values():
        v["mb"] = round(v.pop("bytes") / 1e6, 2)
        v["vs_original"] = round(v["mb"] * 1e6 / base, 3) if base else None
        v["write_s"], v["load_s"] = round(v["write_s"], 2), round(v["load_s"], 2)
    return tot


def bench_clips(shards):
    res = {"shards": len(shards), "jpegs": 0, "jpeg_bytes": 0, "jpeg_opt_bytes": 0, "same_pixels": True,
           "enc_ms_plain": 0.0, "enc_ms_opt": 0.0, "tar_bytes": 0, "zip_pack_bytes": 0}
    for s in shards:
        res["tar_bytes"] += s.stat().st_size
        clips = {}
        for name, data in R.iter_clip_shard(s):
            clips.setdefault(name.split("/")[0].replace(".json", ""), []).append((name, data))
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            def add(n, d):
                ti = tarfile.TarInfo(n)
                ti.size = len(d)
                tar.addfile(ti, io.BytesIO(d))
            for clip, items in clips.items():
                jp = [(n.split("/", 1)[1], d) for n, d in items if n.endswith(".jpg")]
                if jp:
                    zb = io.BytesIO()
                    with zipfile.ZipFile(zb, "w", zipfile.ZIP_STORED) as z:
                        for n, d in jp:
                            z.writestr(n, d)
                    add(f"{clip}.zip", zb.getvalue())
                for n, d in items:
                    if n.endswith(".json"):
                        add(n, d)
                if cv2 is None:
                    continue
                for n, d in jp:      # re-encode the decoded crop both ways: same pixels in, compare out
                    img = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
                    t = time.perf_counter()
                    _, b0 = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, R.CLIP_JPEG_Q])
                    t1 = time.perf_counter()
                    _, b1 = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, R.CLIP_JPEG_Q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
                    t2 = time.perf_counter()
                    res["enc_ms_plain"] += (t1 - t) * 1000
                    res["enc_ms_opt"] += (t2 - t1) * 1000
                    res["jpegs"] += 1
                    res["jpeg_bytes"] += b0.nbytes
                    res["jpeg_opt_bytes"] += b1.nbytes
                    res["same_pixels"] &= bool(np.array_equal(cv2.imdecode(b0, 1), cv2.imdecode(b1, 1)))
        res["zip_pack_bytes"] += len(buf.getvalue())
    if res["jpegs"]:
        res["enc_ms_plain"] = round(res["enc_ms_plain"] / res["jpegs"], 4)
        res["enc_ms_opt"] = round(res["enc_ms_opt"] / res["jpegs"], 4)
        res["jpeg_opt_vs_plain"] = round(res["jpeg_opt_bytes"] / res["jpeg_bytes"], 3)
    if res["tar_bytes"]:
        res["zip_pack_vs_tar"] = round(res["zip_pack_bytes"] / res["tar_bytes"], 3)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", nargs="*", help="session .npz files (default: data/sessions + data/heldout)")
    ap.add_argument("--clips", nargs="*", help="clip shards (default: every clips_*.tar under data/sessions and bench/runs)")
    ap.add_argument("--out", default=str(ROOT / "bench" / "storage.json"))
    a = ap.parse_args(argv)
    npz = [pathlib.Path(p) for p in a.npz] if a.npz is not None else sorted(
        [*(ROOT / "data/sessions").glob("session_*.npz"), *(ROOT / "data/heldout").glob("session_*[0-9].npz")])
    npz = [p for p in npz if p.is_file() and p.stat().st_size > 1000]      # skip Git LFS pointers
    shards = [pathlib.Path(p) for p in a.clips if p] if a.clips is not None else sorted(
        [*(ROOT / "data/sessions").glob("*/clips/clips_*.tar"), *(ROOT / "bench/runs").glob("*/clips/clips_*.tar")])
    shards = [s for s in shards if s.stat().st_size > 1000]
    out = {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__ if cv2 else None}
    with tempfile.TemporaryDirectory() as tmp:
        if npz:
            print(f"session .npz: {len(npz)} files")
            out["npz"] = {"files": [p.name for p in npz], "methods": bench_npz(npz, pathlib.Path(tmp))}
            for k, v in out["npz"]["methods"].items():
                print(f"  {k:9s} {v['mb']:8.1f} MB ({v['vs_original']:.2f}x)  write {v['write_s']:6.1f} s  "
                      f"load {v['load_s']:6.2f} s  identical {v['identical']}")
    if shards:
        print(f"clip shards: {len(shards)}")
        c = out["clips"] = bench_clips(shards)
        print(f"  JPEG optimize: {c['jpeg_bytes'] / 1e6:.2f} -> {c['jpeg_opt_bytes'] / 1e6:.2f} MB "
              f"({c.get('jpeg_opt_vs_plain')}x), encode {c['enc_ms_plain']} -> {c['enc_ms_opt']} ms per crop, "
              f"same pixels {c['same_pixels']}")
        print(f"  pack zip: {c['tar_bytes'] / 1e6:.2f} -> {c['zip_pack_bytes'] / 1e6:.2f} MB ({c.get('zip_pack_vs_tar')}x)")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
