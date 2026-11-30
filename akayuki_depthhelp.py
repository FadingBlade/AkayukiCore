#!/usr/bin/env python3
"""
AKAYUKI depth helper - the full depth model, asked only when the vision is unsure.

RangeNet (akayuki_range.py) says how near every enemy sword is, every frame, almost for free.
In a few moments a better answer matters more than speed:
    * RangeNet's answer for the main enemy is right on a near / mid / far boundary
    * an enemy sword is close to yours ON SCREEN: is it really there (a clash), or behind?
    * an enemy with no sword seen is in the middle of the screen (sheathed: iai draw?)
Then the vision hands the frame to this helper: a separate process running Depth Anything
V2 Small on the GPU (~60-90 ms), at most HELPER_HZ times a second. Its answers replace
RangeNet's for those swords for a second, and every frame it reads is saved with its answers
(data/range/helper/) so RangeNet learns exactly the moments it was unsure about.

Desktop with an NVIDIA GPU only (on the laptop it would take the whole iGPU).
"""
import json
import multiprocessing as mp
import pathlib
import queue as _queue
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

HELPER_HZ = 3.0          # at most this many depth readings a second
HOLD = 1.0               # s: a helper answer replaces RangeNet's for this long
SAVE_MAX = 4000          # frames kept in data/range/helper/ (training data for RangeNet)
UNSURE = 0.06            # RangeNet nearness this close to a near/mid/far boundary = unsure
EXTRA = P.RANGE_DATA / "helper"


def available():
    """depth model files present and an NVIDIA GPU"""
    try:
        import torch
        return torch.cuda.is_available() and (P.DEPTH_MODEL / "depth_anything_v2_vits.pth").exists()
    except Exception:
        return False


def _main(req, out, stop, save):
    """the helper process: depth for each request -> nearness of each segment"""
    try:
        import cv2
        import numpy as np
        import akayuki_depth as D
        if D.load_model() is None:
            out.put(("error", "depth model missing"))
            return
        out.put(("ready", None))
        n_saved = len(list(EXTRA.glob("*.json"))) if save else 0
        while not stop.is_set():
            try:
                r = req.get(timeout=0.5)
            except _queue.Empty:
                continue
            seq, t, rgb, segs, ids, reason = r
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            d = D.depth_map(bgr)
            rng = D.depth_range(d)
            near = [D.nearness(d, s, rng) for s in segs]
            out.put(("depth", (seq, t, ids, near, reason)))
            if save and n_saved < SAVE_MAX:
                EXTRA.mkdir(parents=True, exist_ok=True)
                stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{seq:06d}"
                cv2.imwrite(str(EXTRA / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (EXTRA / f"{stem}.json").write_text(json.dumps(
                    {"segs": [[round(float(v), 4) for v in s] for s in segs],
                     "near": [round(float(v), 4) for v in near], "reason": reason}), encoding="utf-8")
                n_saved += 1
    except Exception as e:
        out.put(("error", repr(e)))


class DepthHelper:
    """The vision's side: ask() when unsure (returns False when busy / too soon), poll() for answers."""

    def __init__(self, save=True):
        ctx = mp.get_context("spawn")
        self.req, self.out, self.stop_ev = ctx.Queue(maxsize=1), ctx.Queue(), ctx.Event()
        self.save = save
        self.proc = None
        self.busy = False
        self.ready = False
        self.error = None
        self.last = 0.0
        self.seq = 0
        self.asked = self.answered = 0
        self.reasons = {}

    def start(self):
        import akayuki_watch as W               # its start-up trick: don't re-run the coach in the child
        self.proc = W._spawn(_main, (self.req, self.out, self.stop_ev, self.save))
        return self

    def ask(self, t, rgb, segs, ids, reason):
        if not self.ready or self.busy or not segs or time.perf_counter() - self.last < 1.0 / HELPER_HZ:
            return False
        self.seq += 1
        try:
            self.req.put_nowait((self.seq, t, rgb, segs, ids, reason))
        except Exception:
            return False
        self.busy, self.last = True, time.perf_counter()
        self.asked += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return True

    def poll(self):
        """-> [(t, ids, nearness list, reason)] answers that arrived"""
        res = []
        while True:
            try:
                kind, v = self.out.get_nowait()
            except _queue.Empty:
                break
            except Exception:
                break
            if kind == "ready":
                self.ready = True
            elif kind == "error":
                self.error = v
                self.busy = False
            else:
                seq, t, ids, near, reason = v
                self.busy = False
                self.answered += 1
                res.append((t, ids, near, reason))
        if self.proc is not None and not self.proc.is_alive() and not self.stop_ev.is_set() and self.error is None:
            self.error = f"depth helper ended (exit code {self.proc.exitcode})"
        return res

    def stop(self):
        self.stop_ev.set()
        if self.proc is not None:
            self.proc.join(timeout=3.0)
            if self.proc.is_alive():
                self.proc.terminate()


def triggers(cur, near_cuts):
    """Why the vision should ask (or None), and which swords / spots: from Tracker.current().
    -> (reason, segs, track ids) or None"""
    import akayuki_vision as V
    en, own = cur.get("enemy"), cur.get("own")
    enemies = cur.get("enemies") or []
    if cur.get("dead"):
        return None
    segs = [[*e["hilt"], *e["tip"]] for e in enemies]
    ids = [e.get("id") for e in enemies]
    if en is not None and own is not None and en.get("gap") is not None and en["gap"] <= 2 * V.CLASH_DIST:
        return "clash?", segs, ids
    if en is not None and en.get("near") is not None and min(abs(en["near"] - c) for c in near_cuts) < UNSURE:
        return "unsure", segs, ids
    if cur.get("tag_bare"):
        names = cur.get("names") or []
        if names:
            nx, ny = min(names, key=lambda n: abs(n[0] - 0.5))
            # the body under the tag stands in for the sheathed player
            return "sheathed?", segs + [[nx, ny + 0.04, nx, ny + 0.22]], ids + [None]
    return None
