#!/usr/bin/env python3
"""
AKAYUKI fast watchers in their own processes: the impact-flash watcher (~40 looks/s) and the
cursor-dot tracker (~30 looks/s).

As threads inside the coach they competed with the vision for Python's global lock (only
one thread runs Python code at a time). Here each runs in a separate process with its own
Python, so they never hold up the vision. The screen is still grabbed ONCE (the coach's
ScreenSource): every new frame is copied into a ring of shared-memory slots that both
watchers read directly; results come back through a queue.

This module is deliberately light (numpy only, no PyTorch): it's what the watcher
processes import, and on an 8 GB laptop each extra PyTorch would cost ~300 MB.

Also here: the detection rules themselves (impact frame / death screen statistics, the
cursor-dot finder). akayuki_coach.py imports them from this file.
"""
import multiprocessing as mp
import queue as _queue
import sys
import threading
import time

import numpy as np

# ==== DETECTION RULES ======================================================
# Automatic GOOD / BAD labels from what is on screen. The thresholds come from measuring a
# real clip of the game (normal play vs impact frames) and your death-screen screenshot:
#                  colourless pixels   two-tone (top 2 brightness bands)   lasts
#   normal play         ~0-5%                 ~70% in pale scenes              -
#   impact frame        ~100%                 ~97% (black + light grey)        ~0.1 s
#   death screen        ~100%                 ~30% (smooth grey)               1 s or more
WHITE_PIXEL = 225        # a pixel counts as "white" if all channels are above this
WHITE_FRAC = 0.60        # plain white flash: this much of the screen is white
GREY_DIFF = 3            # a pixel is "colourless" if max(R,G,B) - min(R,G,B) is at most this
GREY_FRAC = 0.97         # impact/death frames: this share of the screen has no colour at all
TWO_TONE = 0.85          # impact frame: the two most common brightness bands cover this much
FLASH_MAX = 1.5          # a flash longer than this (seconds) is a menu/loading screen, not an impact


def stats_from_rgb(arr):
    """arr: uint8 [h, w, 3] (any channel order). Returns the numbers the detector uses."""
    a = arr.astype(np.int16)
    mx, mn = a.max(2), a.min(2)
    lum = a.sum(2) // 3
    h = np.bincount((lum >> 3).ravel(), minlength=32).astype(np.float64)
    h /= max(h.sum(), 1.0)
    return {"white": float((mn > WHITE_PIXEL).mean()),
            "grey": float(((mx - mn) <= GREY_DIFF).mean()),      # share with no colour at all
            "bright": float(lum.mean() / 255.0),
            "dark": float((lum < 48).mean()),
            "top2": float(np.sort(h)[-2:].sum())}                # how two-tone the picture is


def impact_like(s):
    """The quick impact frame: colourless AND two-tone (black ink + light grey), or plain white."""
    if s["grey"] < GREY_FRAC:
        return False
    if s["white"] >= WHITE_FRAC:
        return True
    return s["top2"] >= TWO_TONE and s["bright"] >= 0.30 and 0.01 <= s["dark"] <= 0.85


def death_like(s):
    """The death screen: colourless but smooth (not two-tone), and not a black screen."""
    return (s["grey"] >= GREY_FRAC and s["top2"] < TWO_TONE
            and 0.10 <= s["bright"] <= 0.90 and s["white"] < 0.5)


def flash_sample(arr):
    """What the fast flash watcher looks at: the middle ninth of the frame, every 4th pixel."""
    h, w = arr.shape[0] // 3, arr.shape[1] // 3
    return arr[h:2 * h:4, w:2 * w:4, :3]


class FlashEdge:
    """Turns a stream of yes/no impact-frame samples into ONE event per flash. A flash is
    reported when it ends (so a long white loading screen can be ignored); the value
    returned is the time it started."""

    def __init__(self, max_len=FLASH_MAX, gap=0.06):
        self.start = self.last = None
        self.max_len, self.gap = max_len, gap

    def update(self, flag, t):
        out = None
        if flag:
            if self.start is None:
                self.start = t
            self.last = t
        elif self.start is not None and t - self.last >= self.gap:
            if self.last - self.start <= self.max_len:
                out = self.start
            self.start = None
        return out


# Akayuki draws its own cursor: a flat cyan dot with a red-pink outline that the sword
# follows. Roblox hides / re-centres the real mouse in first person, so reading the OS mouse
# gives nothing useful. Instead we find the dot ON SCREEN. It is a flat UI colour (no lighting
# or fog), so two exact colours find it. Measured on a real screenshot:
#   fill  RGB (0, 255, 243)    ring  RGB (255, 0, 84)
DOT_FILL_TOL = 40        # a pixel is "fill" if R <= 40, G >= 215, B >= 203 (room for scaling blur)
DOT_RING_TOL = 40        # ring pixel: R >= 215, G <= 40, 44 <= B <= 124
DOT_MIN_PIX = 6          # fewer fill pixels than this (at half resolution) = no dot
DOT_MIN_RING = 4         # a cyan blob only counts as the cursor if red ring pixels surround it


def _dot_masks(a):
    """a: uint8 [h, w, >=3] in B, G, R order (what mss gives). -> (fill mask, ring mask)"""
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    fill = (r <= DOT_FILL_TOL) & (g >= 255 - DOT_FILL_TOL) & (b >= 243 - DOT_FILL_TOL)
    ring = (r >= 255 - DOT_RING_TOL) & (g <= DOT_RING_TOL) & (b >= 84 - DOT_RING_TOL) \
        & (b <= 84 + DOT_RING_TOL)
    return fill, ring


# The aim dot is customised by each player (1.4.4), so its colours can come from a calibrated
# profile: assets/dot_profile.json, written by tools/akayuki_dot_calib.py from YOUR current dot.
# No profile file = the constants above (cyan fill, red ring), exactly as before.

def load_dot_profile(path=None):
    """the calibrated profile dict, or None (then the built-in colours are used)"""
    import json
    import pathlib
    p = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parent.parent / "assets" / "dot_profile.json"
    try:
        prof = json.loads(p.read_text(encoding="utf-8"))
        return prof if prof.get("colors") else None
    except Exception:
        return None


def _profile_masks(a, prof):
    """masks from a calibrated profile: (fill, ring or None). a: B, G, R order."""
    out = {}
    for c in prof["colors"]:
        lo = np.array([max(0, v - c["tol"]) for v in c["bgr"]], np.int16)
        hi = np.array([min(255, v + c["tol"]) for v in c["bgr"]], np.int16)
        m = (a[..., 0] >= lo[0]) & (a[..., 0] <= hi[0]) & (a[..., 1] >= lo[1]) & (a[..., 1] <= hi[1])             & (a[..., 2] >= lo[2]) & (a[..., 2] <= hi[2])
        out[c["role"]] = m if c["role"] not in out else (out[c["role"]] | m)
    return out.get("fill"), out.get("ring")


class DotFinder:
    """Finds the cursor dot in one full-resolution BGR(A) frame. Looks near where it last
    was first (fast), then falls back to scanning the whole frame.

    profile: a calibrated colour profile (akayuki_dot_calib.py); "auto" (default) loads
    assets/dot_profile.json if it exists, else the built-in cyan / red colours are used."""

    def __init__(self, profile="auto"):
        self.last = None            # (x, y) in pixels
        self.profile = load_dot_profile() if profile == "auto" else profile
        if self.profile is not None:
            pr = self.profile
            area = float(pr.get("fill_area_px", 40))
            # sampled every 2nd pixel: a quarter of the fill area; accept 30% .. 3x of it
            self._min_pix = max(3, int(0.3 * area / 4))
            self._max_pix = max(self._min_pix + 4, int(3.0 * area / 4))
            self._need_ring = any(c["role"] == "ring" for c in pr["colors"])
            self._min_ring = max(2, int(0.25 * float(pr.get("ring_area_px", 16)) / 4))

    def find(self, arr):
        if self.profile is not None:
            return self._find_profile(arr)
        h, w = arr.shape[:2]
        if self.last is not None:
            r = max(80, int(0.18 * w))
            x0, y0 = max(0, int(self.last[0]) - r), max(0, int(self.last[1]) - r)
            x1, y1 = min(w, int(self.last[0]) + r), min(h, int(self.last[1]) + r)
            hit = self._scan(arr[y0:y1, x0:x1])
            if hit is not None:
                self.last = (hit[0] + x0, hit[1] + y0)
                return self.last
        hit = self._scan(arr)
        self.last = hit
        return hit

    @staticmethod
    def _scan(sub):
        step = 2
        s = sub[::step, ::step]
        fill, _ = _dot_masks(s)
        ys, xs = np.nonzero(fill)
        if len(xs) < DOT_MIN_PIX:
            return None
        cs = 12                                     # grid cell (in sampled pixels)
        key = (ys // cs) * (s.shape[1] // cs + 2) + (xs // cs)
        counts = np.bincount(key)
        pad = max(24, sub.shape[1] // 40)
        for k in np.argsort(counts)[::-1][:3]:      # densest blob first; try a few
            if counts[k] < DOT_MIN_PIX:
                break
            m = key == k
            mx, my = xs[m].mean(), ys[m].mean()
            near = (np.abs(xs - mx) <= 2 * cs) & (np.abs(ys - my) <= 2 * cs)
            cx, cy = xs[near].mean() * step, ys[near].mean() * step
            ix, iy = int(cx), int(cy)
            wy0, wx0 = max(0, iy - pad), max(0, ix - pad)
            win = sub[wy0:iy + pad, wx0:ix + pad]
            _, ring = _dot_masks(win[::2, ::2])
            if int(ring.sum()) < DOT_MIN_RING:
                continue                            # cyan but no red ring: not the cursor
            # refine at full resolution for a sub-pixel centre
            fy0, fx0 = max(0, iy - pad), max(0, ix - pad)
            f2, _ = _dot_masks(sub[fy0:iy + pad, fx0:ix + pad])
            fy, fx = np.nonzero(f2)
            if len(fx) >= DOT_MIN_PIX:
                return float(fx.mean() + fx0), float(fy.mean() + fy0)
            return float(cx), float(cy)
        return None

    # ---- calibrated profile (any colours; ring optional)
    def _find_profile(self, arr):
        h, w = arr.shape[:2]
        if self.last is not None:
            r = max(80, int(0.18 * w))
            x0, y0 = max(0, int(self.last[0]) - r), max(0, int(self.last[1]) - r)
            x1, y1 = min(w, int(self.last[0]) + r), min(h, int(self.last[1]) + r)
            hit = self._scan_profile(arr[y0:y1, x0:x1])
            if hit is not None:
                self.last = (hit[0] + x0, hit[1] + y0)
                return self.last
        hit = self._scan_profile(arr)
        self.last = hit
        return hit

    def _scan_profile(self, sub):
        pr = self.profile
        step = 2
        s = sub[::step, ::step]
        fill, _ = _profile_masks(s, pr)
        ys, xs = np.nonzero(fill)
        if len(xs) < self._min_pix:
            return None
        rad = max(2.0, float(pr.get("radius_px", 6)))
        cs = max(3, int(round(rad / step)))           # grid cell: about half a dot across (sampled px)
        gh, gw = s.shape[0] // cs + 2, s.shape[1] // cs + 2
        grid = np.bincount((ys // cs) * gw + (xs // cs), minlength=gh * gw).reshape(gh, gw)
        # every 3x3-cell window (holds a whole dot wherever it falls) and the 7x7 cells around it:
        # a dot is a dot-sized blob of its colour with (almost) nothing of that colour around it,
        # so colour that also fills the scenery (big patches) is skipped
        c = np.pad(np.cumsum(np.cumsum(grid, 0), 1), ((1, 0), (1, 0)))

        def box(k):
            out = np.zeros_like(grid)
            r = k // 2
            y0 = np.clip(np.arange(gh) - r, 0, gh)
            y1 = np.clip(np.arange(gh) + r + 1, 0, gh)
            x0 = np.clip(np.arange(gw) - r, 0, gw)
            x1 = np.clip(np.arange(gw) + r + 1, 0, gw)
            out[:] = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
            return out
        near, wide = box(3), box(7)
        ok = (near >= self._min_pix) & (near <= self._max_pix) & (wide <= 1.3 * near + 2) & (grid > 0)
        cand = np.argwhere(ok)
        if not len(cand):
            return None
        cand = cand[np.argsort(-near[ok])][:12]
        pad = max(8, int(3 * rad))
        for gy, gx in cand:
            sel = (np.abs(ys // cs - gy) <= 1) & (np.abs(xs // cs - gx) <= 1)
            if not sel.any():
                continue
            ix, iy = int(xs[sel].mean() * step), int(ys[sel].mean() * step)
            fy0, fx0 = max(0, iy - pad), max(0, ix - pad)
            win = sub[fy0:iy + pad, fx0:ix + pad]
            f2, ring = _profile_masks(win, pr)
            if self._need_ring and (ring is None or int(ring.sum()) < 4 * self._min_ring):
                continue
            fy, fx = np.nonzero(f2)
            if len(fx) < self._min_pix:
                continue
            return float(fx.mean() + fx0), float(fy.mean() + fy0)
        return None


# ==== SHARED FRAMES ========================================================
SLOTS = 3                # ring of frame slots: a reader has 2 frame periods to finish one
HDR_N = 4 + 4 * SLOTS    # int64: [frames published, max bytes per slot, -, -] + per slot [seq, h, w, c]


class FrameShare:
    """The coach side: copies frames from a ScreenSource into shared memory, up to `hz`
    times a second, on one small thread (the copy itself runs outside Python's lock)."""

    def __init__(self, source, hz):
        from multiprocessing import shared_memory
        self.source, self.hz = source, hz
        self.max_bytes = None
        self.hdr_shm = shared_memory.SharedMemory(create=True, size=HDR_N * 8 + SLOTS * 8)
        self.hdr = np.ndarray((HDR_N,), np.int64, self.hdr_shm.buf)
        self.times = np.ndarray((SLOTS,), np.float64, self.hdr_shm.buf, offset=HDR_N * 8)
        self.hdr[:] = 0
        self.times[:] = 0
        self.frame_shm = None
        self.halt = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name="frame-share")
        self.thread.start()

    def _alloc(self, arr):
        from multiprocessing import shared_memory
        mon = getattr(self.source, "mon", None) or {}
        biggest = max(arr.nbytes, int(mon.get("width", 0)) * int(mon.get("height", 0)) * 4)
        self.max_bytes = biggest
        self.frame_shm = shared_memory.SharedMemory(create=True, size=biggest * SLOTS)
        self.hdr[1] = biggest
        self.ready.set()

    def _run(self):
        try:
            seq, n, last = 0, 0, 0.0
            while not self.halt.is_set():
                seq, t, arr, _ = self.source.wait_new(seq)
                if arr is None or t - last < 0.8 / self.hz:    # hz can rise when a 2nd watcher joins
                    continue
                last = t
                if self.frame_shm is None:
                    self._alloc(arr)
                if arr.nbytes > self.max_bytes or arr.ndim != 3:
                    continue                      # bigger than the monitor: can't happen
                k = n % SLOTS
                base = 4 + 4 * k
                self.hdr[base] = -1               # being written: readers skip this slot
                dst = np.ndarray(arr.shape, np.uint8, self.frame_shm.buf, offset=k * self.max_bytes)
                np.copyto(dst, arr)
                self.times[k] = t
                self.hdr[base + 1:base + 4] = arr.shape
                n += 1
                self.hdr[base] = n
                self.hdr[0] = n
        except Exception as e:
            self.error = e
            self.ready.set()

    def names(self):
        self.ready.wait(5.0)
        if self.frame_shm is None:
            raise RuntimeError(f"no frames to share ({self.error or 'screen capture not running'})")
        return self.hdr_shm.name, self.frame_shm.name

    def close(self):
        self.halt.set()
        self.thread.join(timeout=1.0)
        for s in (self.frame_shm, self.hdr_shm):
            if s is not None:
                try:
                    s.close()
                    s.unlink()
                except Exception:
                    pass


class _Reader:
    """The watcher side: newest complete frame from the shared slots (a copy-free view)."""

    def __init__(self, hdr_name, frame_name):
        from multiprocessing import shared_memory
        self.hdr_shm = shared_memory.SharedMemory(name=hdr_name)
        self.frame_shm = shared_memory.SharedMemory(name=frame_name)
        self.hdr = np.ndarray((HDR_N,), np.int64, self.hdr_shm.buf)
        self.times = np.ndarray((SLOTS,), np.float64, self.hdr_shm.buf, offset=HDR_N * 8)
        self.max_bytes = int(self.hdr[1])
        self.seen = 0

    def next(self, timeout=0.5):
        """-> (seq, time, frame view) of a frame newer than the last one, or None"""
        end = time.perf_counter() + timeout
        while True:
            n = int(self.hdr[0])
            if n > self.seen:
                k = (n - 1) % SLOTS
                base = 4 + 4 * k
                if int(self.hdr[base]) == n:
                    h, w, c = (int(v) for v in self.hdr[base + 1:base + 4])
                    self.seen = n
                    arr = np.ndarray((h, w, c), np.uint8, self.frame_shm.buf, offset=k * self.max_bytes)
                    return n, float(self.times[k]), arr
            if time.perf_counter() > end:
                return None
            time.sleep(0.002)

    def still_valid(self, n):
        """False if the writer has started reusing that frame's slot (the reading is torn)."""
        return int(self.hdr[4 + 4 * ((n - 1) % SLOTS)]) == n

    def close(self):
        for s in (self.hdr_shm, self.frame_shm):
            try:
                s.close()
            except Exception:
                pass


# ==== WATCHER PROCESSES ====================================================
def _flash_main(hdr_name, frame_name, hz, out, stop):
    """Process: impact flashes -> out.put(("flash", start time)); ("n", looks) now and then."""
    rd = None
    try:
        rd = _Reader(hdr_name, frame_name)
        edge, period, looks, nxt = FlashEdge(), 1.0 / hz, 0, time.perf_counter()
        while not stop.is_set():
            got = rd.next()
            if got is None:
                continue
            n, t, arr = got
            flag = impact_like(stats_from_rgb(flash_sample(arr)))
            if not rd.still_valid(n):
                continue
            start = edge.update(flag, t)
            looks += 1
            if start is not None:
                out.put(("flash", start))
            if looks % 40 == 0:
                out.put(("n", looks))
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                stop.wait(d)
            else:
                nxt = time.perf_counter()
    except Exception as e:
        out.put(("error", repr(e)))
    finally:
        if rd is not None:
            rd.close()


def _dot_main(hdr_name, frame_name, hz, out, stop):
    """Process: every look -> out.put(("look", t, hit or None, w, h))."""
    rd = None
    try:
        rd = _Reader(hdr_name, frame_name)
        finder, period, nxt = DotFinder(), 1.0 / hz, time.perf_counter()
        while not stop.is_set():
            got = rd.next()
            if got is None:
                continue
            n, t, arr = got
            hit = finder.find(arr)
            if not rd.still_valid(n):
                finder.last = None
                continue
            out.put(("look", t, hit, arr.shape[1], arr.shape[0]))
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                stop.wait(d)
            else:
                nxt = time.perf_counter()
    except Exception as e:
        out.put(("error", repr(e)))
    finally:
        if rd is not None:
            rd.close()


def _spawn(target, args):
    """Start a process WITHOUT re-running the coach script in it. Windows starts a new Python
    that normally imports the main script first (here: PyTorch, ~300 MB and seconds); hiding
    the script's name for the moment of start() skips that. The target lives in this light
    module, so the child only imports numpy."""
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=target, args=args, daemon=True)
    main = sys.modules.get("__main__")
    saved = {}
    if main is not None:
        for k in ("__file__", "__spec__"):
            if k in main.__dict__:
                saved[k] = main.__dict__[k]
        main.__dict__.pop("__file__", None)
        main.__dict__["__spec__"] = None
    try:
        p.start()
    finally:
        if main is not None:
            main.__dict__.pop("__spec__", None)
            main.__dict__.update(saved)
    return p


_SHARES = {}             # one FrameShare per ScreenSource, shared by both watchers


def share_for(source, hz):
    sh = _SHARES.get(id(source))
    if sh is None or sh.halt.is_set():
        sh = _SHARES[id(source)] = FrameShare(source, hz)
    else:
        sh.hz = max(sh.hz, hz)
    return sh


class _ProcWatcher:
    """Common part: start / stop the process, collect its messages."""
    target = None

    def __init__(self, source, hz):
        self.source, self.hz = source, hz
        self.error = None
        self.proc = None
        self.share = None
        ctx = mp.get_context("spawn")
        self.out = ctx.Queue()
        self.stop_ev = ctx.Event()

    def start(self):
        self.share = share_for(self.source, self.hz)
        hdr, frames = self.share.names()
        self.proc = _spawn(type(self).target, (hdr, frames, self.hz, self.out, self.stop_ev))

    def _drain(self):
        msgs = []
        while True:
            try:
                msgs.append(self.out.get_nowait())
            except _queue.Empty:
                break
            except Exception:
                break
        for m in msgs:
            if m[0] == "error":
                self.error = RuntimeError(m[1])
        if self.error is None and self.proc is not None and not self.proc.is_alive() \
                and not self.stop_ev.is_set():
            self.error = RuntimeError(f"watcher process ended (exit code {self.proc.exitcode})")
        return msgs

    def stop(self):
        self.stop_ev.set()
        if self.proc is not None:
            self.proc.join(timeout=2.0)
            if self.proc.is_alive():
                self.proc.terminate()
        sh = self.share
        if sh is not None and not any(w.proc is not None and w.proc.is_alive() for w in _LIVE if w is not self):
            sh.close()
            _SHARES.pop(id(self.source), None)

    def join(self, timeout=None):
        if self.proc is not None:
            self.proc.join(timeout)


_LIVE = []


class FlashWatcherProc(_ProcWatcher):
    """Same use as akayuki_coach.FlashWatcher: start(), take() -> [(start time, reason)],
    error, samples, stop()."""
    target = staticmethod(_flash_main)

    def __init__(self, source, hz):
        super().__init__(source, hz)
        self.samples = 0
        _LIVE.append(self)

    def take(self):
        ev = []
        for m in self._drain():
            if m[0] == "flash":
                ev.append((m[1], "impact flash"))
            elif m[0] == "n":
                self.samples = m[1]
        return ev


class DotTrackProc(_ProcWatcher):
    """Same use as akayuki_coach.DotTrack: start(), snapshot(), current(), error, stop().
    The looks arrive from the process; the per-tick sums are made here (cheap)."""
    target = staticmethod(_dot_main)

    def __init__(self, source, hz, tracker):
        super().__init__(source, hz)
        self.tr = tracker               # an akayuki_coach.DotTrack, used only for its sums
        _LIVE.append(self)

    def _pull(self):
        for m in self._drain():
            if m[0] == "look":
                _, t, hit, w, h = m
                self.tr.ingest(t, hit, w, h)

    def snapshot(self, mon=None):
        self._pull()
        return self.tr.snapshot(mon)

    def current(self, max_age=0.4):
        self._pull()
        return self.tr.current(max_age)
