#!/usr/bin/env python3
"""
AKAYUKI video reader - read recorded videos without the damaged end, and check them.

The coach records fragmented MP4 (a small index box 'moof' + the frames 'mdat', about one a
second), so a recording that was cut off (PC froze, crashed, disk full) still opens: only its
last fragment is short. Reading it with plain cv2.VideoCapture runs into that short fragment,
FFmpeg prints "Invalid NAL unit size", "missing picture in access unit", "partial file", and the
last frame or two it hands back can be half-decoded garbage.

open_video() reads the MP4's own index first, finds where the file ends early, and stops reading
a safety margin before the first damaged fragment, so FFmpeg never touches the damaged part
(no messages, no garbage frames). It prints one line per damaged file instead.

    python tools/akayuki_videoread.py              check every video under data/ (index only, fast)
    python tools/akayuki_videoread.py --decode     also decode every frame and count what reads
                                                   (slow: minutes for the multi-GB raw_*.mkv)
    python tools/akayuki_videoread.py --decode FILE ...   just these files

Videos are never changed, moved or re-encoded here.
"""
import argparse
import os
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")
# frames kept back from the first damaged fragment: the decoder reads a few packets ahead of the
# frame it returns (frame threads + B-frame reorder), so stopping exactly at the cut would still
# make FFmpeg read the damaged packet. Measured 9 Dec on both cut-off session videos (30 fps):
# stopping 0-16 frames early still printed FFmpeg errors, 32 printed none. 64 = headroom.
MARGIN = 64

_cache = {}


# ------------------------------------------------------------------------- MP4 index reading
def _boxes(f, start, end):
    """(type, box start, header size, box size) of the boxes in [start, end) of an open file"""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        h = f.read(16)
        if len(h) < 8:
            return
        n, t = struct.unpack(">I4s", h[:8])
        hl = 8
        if n == 1:
            if len(h) < 16:
                return
            n, hl = struct.unpack(">Q", h[8:16])[0], 16
        elif n == 0:
            n = end - pos
        if n < hl:
            return
        yield t.decode("latin1"), pos, hl, n
        pos += n


def _video_track(f, moov_pos, moov_n):
    """track_ID of the video track (hdlr 'vide'), and its trex default sample size"""
    tid, size_default = None, {}
    for t, p, hl, n in _boxes(f, moov_pos + 8, moov_pos + moov_n):
        if t == "trak":
            this, vide = None, False
            for t2, p2, hl2, n2 in _boxes(f, p + hl, p + n):
                if t2 == "tkhd":
                    f.seek(p2 + hl2)
                    ver = f.read(1)[0]
                    f.seek(p2 + hl2 + (20 if ver == 1 else 12))
                    this = struct.unpack(">I", f.read(4))[0]
                elif t2 == "mdia":
                    for t3, p3, hl3, n3 in _boxes(f, p2 + hl2, p2 + n2):
                        if t3 == "hdlr":
                            f.seek(p3 + hl3 + 8)
                            vide = f.read(4) == b"vide"
            if vide and tid is None:
                tid = this
        elif t == "mvex":
            for t2, p2, hl2, n2 in _boxes(f, p + hl, p + n):
                if t2 == "trex":
                    f.seek(p2 + hl2 + 4)
                    track, _, _, dsize = struct.unpack(">IIII", f.read(16))
                    size_default[track] = dsize
    return tid, size_default


def _fragment(f, moof_pos, moof_n, tid, trex_size):
    """-> (sample count, [end byte of each sample's data]) for the video track of one moof"""
    count, ends = 0, []
    for t, p, hl, n in _boxes(f, moof_pos + 8, moof_pos + moof_n):
        if t != "traf":
            continue
        base, dsize, this = moof_pos, None, None
        for t2, p2, hl2, n2 in _boxes(f, p + hl, p + n):
            f.seek(p2 + hl2)
            if t2 == "tfhd":
                flags = int.from_bytes(f.read(4)[1:], "big")
                this = struct.unpack(">I", f.read(4))[0]
                if flags & 0x1:
                    base = struct.unpack(">Q", f.read(8))[0]
                if flags & 0x2:
                    f.read(4)
                if flags & 0x8:
                    f.read(4)
                if flags & 0x10:
                    dsize = struct.unpack(">I", f.read(4))[0]
            elif t2 == "trun" and (tid is None or this == tid):
                flags = int.from_bytes(f.read(4)[1:], "big")
                k = struct.unpack(">I", f.read(4))[0]
                off = struct.unpack(">i", f.read(4))[0] if flags & 0x1 else 0
                if flags & 0x4:
                    f.read(4)
                per = 4 * sum(bool(flags & b) for b in (0x100, 0x200, 0x400, 0x800))
                rows = f.read(per * k)
                pos = base + off
                for i in range(k):
                    r = rows[i * per:(i + 1) * per]
                    j = 4 if flags & 0x100 else 0
                    if flags & 0x200 and len(r) >= j + 4:
                        sz = struct.unpack(">I", r[j:j + 4])[0]
                    else:
                        sz = dsize if dsize is not None else trex_size.get(this, 0)
                    pos += sz
                    ends.append(pos)
                count += k
        if tid is None:
            break
    return count, ends


def damage(path):
    """What is wrong with this video, from its container index (no decoding).
    -> {"kind": "ok" | "truncated" | "no index" | "not mp4" | "unreadable",
        "size", "missing_bytes", "frames" (in the index), "complete" (frames whose data is all
        in the file), "safe" (frames open_video() reads, None = all)}"""
    path = pathlib.Path(path)
    try:
        st = path.stat()
    except OSError as e:
        return {"kind": "unreadable", "why": str(e), "safe": 0}
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _cache:
        return _cache[key]
    size = st.st_size
    out = {"kind": "ok", "size": size, "missing_bytes": 0, "frames": None, "complete": None, "safe": None}
    if path.suffix.lower() not in (".mp4", ".mov", ".m4v"):
        out["kind"] = "not mp4"
        _cache[key] = out
        return out
    try:
        with open(path, "rb") as f:
            boxes = list(_boxes(f, 0, size))
            moov = next(((p, n) for t, p, hl, n in boxes if t == "moov"), None)
            if moov is None or moov[0] + moov[1] > size:
                out.update(kind="no index", safe=0)       # FFmpeg can't open it at all
                _cache[key] = out
                return out
            tid, trex = _video_track(f, *moov)
            last = boxes[-1] if boxes else None
            if last and last[1] + last[3] > size:
                out["kind"] = "truncated"
                out["missing_bytes"] = last[1] + last[3] - size
            moofs = [(p, n) for t, p, hl, n in boxes if t == "moof"]
            if moofs:
                frames = complete = 0
                cut = None                              # number of the first damaged sample
                for p, n in moofs:
                    if p + n > size:                    # the moof itself is cut off
                        cut = frames if cut is None else cut
                        break
                    k, ends = _fragment(f, p, n, tid, trex)
                    ok = sum(e <= size for e in ends) if ends else (k if p + n <= size else 0)
                    if ok < k and cut is None:
                        cut = frames + ok               # the first sample whose data is cut off
                    frames += k
                    complete += ok
                out["frames"], out["complete"] = frames, complete
                if out["kind"] == "truncated" or complete < frames:
                    out["kind"] = "truncated"
                    # samples are stored in decode order, so the first damaged one is number
                    # `complete` (or the start of a fragment whose index box is itself cut off)
                    out["safe"] = max(0, min(complete, cut if cut is not None else complete) - MARGIN)
            elif out["kind"] == "truncated":
                # plain (not fragmented) MP4 cut short: its index doesn't say where the cut
                # falls in frame terms without parsing the sample tables; read it all (rare: only
                # downloaded clips are plain MP4)
                out["safe"] = None
    except (OSError, struct.error, IndexError) as e:
        out.update(kind="unreadable", why=str(e), safe=0)
    _cache[key] = out
    return out


# --------------------------------------------------------------------------------- reading
class SafeCapture:
    """cv2.VideoCapture that stops (read() -> False) before a damaged end. Same methods."""

    def __init__(self, cap, limit):
        self.cap, self.limit, self.i = cap, limit, 0

    def read(self):
        if self.limit is not None and self.i >= self.limit:
            return False, None
        ok, f = self.cap.read()
        self.i += ok
        return ok, f

    def grab(self):
        if self.limit is not None and self.i >= self.limit:
            return False
        ok = self.cap.grab()
        self.i += ok
        return ok

    def retrieve(self, *a):
        return self.cap.retrieve(*a)

    def get(self, prop):
        import cv2
        v = self.cap.get(prop)
        if prop == cv2.CAP_PROP_FRAME_COUNT and self.limit is not None:
            return float(min(v, self.limit)) if v > 0 else float(self.limit)
        return v

    def set(self, prop, value):
        import cv2
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.i = int(value)
            if self.limit is not None and self.i >= self.limit:
                return True                     # past the safe part: the next read() says no
        return self.cap.set(prop, value)

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.cap.release()


def describe(path, d):
    name = pathlib.Path(path).name
    if d["kind"] == "truncated":
        lost = (d["frames"] - d["safe"]) if d.get("frames") is not None and d["safe"] is not None else None
        return (f"{name}: cut off early ({d['missing_bytes'] / 1e3:.0f} kB missing at the end)"
                + (f"; reading its first {d['safe']} of {d['frames']} frames, skipping the last {lost}"
                   if lost is not None else ""))
    if d["kind"] == "no index":
        return f"{name}: has no readable index (cut off before it was written): skipped"
    if d["kind"] == "unreadable":
        return f"{name}: can't be read ({d.get('why', '?')}): skipped"
    return None


def open_video(path, post=print):
    """cv2.VideoCapture for `path` that stops cleanly before a damaged end. Prints one line
    (through post) for a damaged file. Unknown containers (mkv, avi) are read as they are."""
    import cv2
    d = damage(path)
    msg = describe(path, d)
    if msg and post:
        post("  " + msg)
    cap = cv2.VideoCapture(str(path))
    if d["kind"] in ("no index", "unreadable"):
        return SafeCapture(cap, 0)
    return SafeCapture(cap, d["safe"]) if d["safe"] is not None else cap


def safe_frames(path):
    """how many frames of this video are safe to use (None = all of them)"""
    return damage(path)["safe"]


# ----------------------------------------------------------------------------------- check
def all_videos(root=None):
    root = pathlib.Path(root or P.DATA)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT and p.is_file())


def decode_count(path):
    """frames FFmpeg can decode and its header frame count, counted in a child process with
    FFmpeg's own log off (OPENCV_FFMPEG_LOGLEVEL only works when set before the process starts)"""
    code = ("import cv2,sys,json; c=cv2.VideoCapture(sys.argv[1]); n=0\n"
            "h=c.get(cv2.CAP_PROP_FRAME_COUNT); fps=c.get(cv2.CAP_PROP_FPS)\n"
            "while c.grab(): n+=1\n"
            "print(json.dumps([n, h, fps, c.isOpened()]))")
    env = dict(os.environ, OPENCV_FFMPEG_LOGLEVEL="-8")
    r = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, env=env)
    import json
    try:
        n, h, fps, opened = json.loads(r.stdout.strip().splitlines()[-1])
        return {"decoded": n, "header": round(h), "fps": fps, "opened": opened, "stderr": r.stderr.strip()}
    except Exception:
        return {"decoded": None, "header": None, "fps": None, "opened": False, "stderr": r.stderr.strip()[-300:]}


def main():
    ap = argparse.ArgumentParser(description="list truncated or damaged videos under data/")
    ap.add_argument("files", nargs="*", help="videos to check (default: every video under data/)")
    ap.add_argument("--decode", action="store_true", help="also decode every frame (slow)")
    a = ap.parse_args()
    files = [pathlib.Path(f) for f in a.files] or all_videos()
    bad = 0
    for p in files:
        d = damage(p)
        rel = p.resolve().relative_to(P.ROOT).as_posix() if p.resolve().is_relative_to(P.ROOT) else str(p)
        line = f"{rel}  {p.stat().st_size / 1e6:,.0f} MB  {d['kind']}"
        if d.get("frames") is not None:
            line += f"  index {d['frames']} frames, complete {d['complete']}"
        if d["kind"] == "truncated":
            line += f", {d['missing_bytes']:,} bytes missing; readers use the first {d['safe']}"
        if a.decode:
            c = decode_count(p)
            line += f"  | decoded {c['decoded']} / header {c['header']}"
            if c["decoded"] is not None and c["header"] and c["decoded"] < c["header"]:
                line += f" ({c['header'] - c['decoded']} short)"
            if c["stderr"]:
                line += f"  stderr: {c['stderr'][:120]!r}"
        bad += d["kind"] != "ok" and d["kind"] != "not mp4"
        print(line, flush=True)
    print(f"\n{bad} damaged of {len(files)} video(s)." if bad else f"\nAll {len(files)} video(s) look complete"
          + ("" if a.decode else " (index check; mkv/avi need --decode)") + ".")


if __name__ == "__main__":
    main()
