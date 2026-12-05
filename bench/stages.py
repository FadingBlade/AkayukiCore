"""
Bench stages = the live vision pipeline, exactly what VisionTrack.run calls per frame:

    read   FrameReader.read(frame, t=t)      (screen reading: shrink, rule readers, BladeNet, RangeNet)
    track  Tracker.feed(t, reading)          (smoothing, blade tracks, events)
    record Recorder.on_reading(...)          (recorder v2, only with recorder=...: per-reading row,
                                              keys, raw mouse, clip ring crop, hard-frame check)
    clip tap Recorder.on_frame(...)          (only with clip_rate="capture": cut + shrink the crop of
                                              each grabbed frame; live this runs in its own thread)

With split=True, parts of `read` are timed too, by wrapping the reader's own methods on this
instance (the code itself is not changed):

    read.prep      _prep            shrink to the 640-wide working image + upload
    read.rules     _hit_death _feed _status _names _own_blade _arrows _steel   (colour / template rules)
    read.bladenet  find_tensor _motion _enemy_crops _learned_steel              (the trained blade net)
    read.range     RangeEstimator.predict                                        (how near each enemy sword is)
    read.other     the rest of read (dict building, glue)

Split timing calls torch.cuda.synchronize() before and after each part so GPU work is billed to
the part that queued it. That removes some CPU/GPU overlap, so read's total under --split can be
a little higher than without it: compare like with like.
"""
import time

import numpy as np

RULES = ("_hit_death", "_feed", "_status", "_names", "_own_blade", "_arrows", "_steel")
NET = ("_motion", "_enemy_crops", "_learned_steel")


class Pipeline:
    def __init__(self, split=False, recorder=None, hud=True):
        import akayuki_vision as V
        import torch
        self.V = V
        V.DEPTH_HELPER = False                 # the bench never starts the depth helper process
        V.HUD_READERS = hud                    # tools/hud.py readers inside read (Prompt 4); --no-hud = off
        self.reader = V.FrameReader()
        self.track = V.Tracker()
        # same coasting VisionTrack sets for its 30/s readings
        self.track.blades.coast = max(V.TRACK_COAST, 2.0 / 30)
        self.split = split
        self.recorder = recorder                # akayuki_recorder.Recorder or None
        self.track.per_frame = recorder is not None
        self.parts = {}                         # part -> ms in the current frame
        cuda = torch.cuda.is_available() and str(self.reader.dev).startswith("cuda")
        self._sync = torch.cuda.synchronize if cuda else (lambda: None)
        # the HUD readers (CPU only, no GPU sync needed) are always timed: stage "hud" = their
        # share of read + BloodEvents.update (the live event logic)
        self.blood = None
        if self.reader.hud is not None:
            import hud as H
            self.blood = H.BloodEvents()
            self._wrap(self.reader, ("_hud",), "hud", sync=False)
        if split:
            self._wrap(self.reader, ("_prep",), "read.prep")
            self._wrap(self.reader, RULES, "read.rules")
            self._wrap(self.reader, NET, "read.bladenet")
            if self.reader.blade_det is not None:
                self._wrap(self.reader.blade_det, ("find_tensor",), "read.bladenet")
            if self.reader.range is not None:
                self._wrap(self.reader.range, ("predict",), "read.range")

    def _wrap(self, obj, names, part, sync=True):
        sync, parts = (self._sync if sync else (lambda: None)), self.parts
        for name in names:
            fn = getattr(obj, name, None)
            if fn is None:
                continue

            def timed(*a, _fn=fn, **k):
                sync()
                t0 = time.perf_counter()
                try:
                    return _fn(*a, **k)
                finally:
                    sync()
                    parts[part] = parts.get(part, 0.0) + (time.perf_counter() - t0) * 1e3
            setattr(obj, name, timed)

    def info(self):
        r = self.reader
        return {"device": str(r.dev), "blade_mode": r.steel_mode, "own_mode": r.own_mode,
                "bladenet": r.blade_det is not None, "rangenet": r.range is not None,
                "close_ups": bool(r.use_crops), "work_w": self.V.WORK_W}

    def step(self, rgb, t, bgr=None):
        """rgb: RGB frame; t: its time (s); bgr: the same frame in B, G, R order, contiguous (as
        VisionTrack passes the grabber's BGRA; only used by the live-size resize path).
        -> (reading, {stage: ms})"""
        self.parts.clear()
        c0 = time.perf_counter()
        res = self.reader.read(rgb, bgra=bgr, t=t)
        c1 = time.perf_counter()
        self.track.feed(t, res)
        c2 = time.perf_counter()
        ms = {"read": (c1 - c0) * 1e3, "track": (c2 - c1) * 1e3}
        if self.blood is not None:
            h0 = time.perf_counter()
            if res.get("hud") is not None:
                self.blood.update(t, res["hud"])
            ms["hud"] = self.parts.get("hud", 0.0) + (time.perf_counter() - h0) * 1e3
            c2 = time.perf_counter()
        if self.recorder is not None:
            if self.recorder.clip_rate == "capture":
                # live: the tap thread gets every grabbed frame before the vision reads it; here the
                # grabbed frames ARE the readings (the bench clip is 30/s), so each one goes first
                c3 = time.perf_counter()
                self.recorder.on_frame(t, bgr if bgr is not None else rgb[..., ::-1])
                ms["clip tap"] = (time.perf_counter() - c3) * 1e3
                c2 = time.perf_counter()
            # live passes the grabber's BGRA frame; the bench has the decoded BGR one
            self.recorder.on_reading(t, bgr if bgr is not None else rgb[..., ::-1], res,
                                     self.track.frame_row, self.track.latest)
            ms["record"] = (time.perf_counter() - c2) * 1e3
        if self.split:
            for k in ("read.prep", "read.rules", "read.bladenet", "read.range"):
                ms[k] = self.parts.get(k, 0.0)
            ms["read.other"] = ms["read"] - sum(v for k, v in self.parts.items() if k != "hud") - self.parts.get("hud", 0.0)
        return res, ms

    def take_all_events(self):
        """every new tracker event (clashes included), oldest first; clears them"""
        with self.track.lock:
            ev, self.track.fresh = list(self.track.fresh), []
        return ev

    def snapshot(self):
        return self.track.snapshot()


def frames(video, times):
    """(index, time, RGB frame, BGR frame, decode ms) from the MP4, timed by its .times.npy (variable frame timing).
    Frames past the end of the times file get none (the recorder writes one time per frame)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    i = 0
    try:
        while i < len(times):
            d0 = time.perf_counter()
            ok, f = cap.read()
            if not ok:
                return
            rgb = np.ascontiguousarray(f[..., ::-1])     # same as akayuki_reread (BGR -> RGB)
            yield i, float(times[i]), rgb, f, (time.perf_counter() - d0) * 1e3
            i += 1
    finally:
        cap.release()
