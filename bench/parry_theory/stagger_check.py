#!/usr/bin/env python3
"""Does a blade contact put "Staggered" on screen? (11 Dec 2026)

For every contact candidate in contacts.json (each one checked by eye in eye.json), reads your status text
("Staggered" / "Weakened" / "Safe zone", above the poise bar) on every video frame from 0.5 s before to
1.0 s after the contact. It uses the same templates and rule as akayuki_vision.FrameReader._status.

    python bench/parry_theory/stagger_check.py          -> bench/parry_theory/stagger.json + a summary

The HUD pass in hud_read.py read stagger from a full poise bar only, so it missed this text.
"""
import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_paths as P  # noqa: E402
import akayuki_vision as V  # noqa: E402

TMPL = {c: cv2.imread(str(P.TEMPLATES / f"status_{f}.png"), 0).astype(np.float32) for f, c in V.STATUS_NAMES.items()}
KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
BEFORE_S, AFTER_S = 0.5, 1.0
ONSET_S = 0.17          # a stagger "from the contact" starts at most this long after it (5 frames at 30 fps)
MIN_LEN_S = 0.3         # and lasts at least this long (shorter blips are a frame or two of misreads)


def status(frame_bgr):
    """-> "staggered" / "weakened" / "safe_zone" or None; akayuki_vision.FrameReader._status on a BGR frame"""
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = V.STATUS_BOX
    reg = frame_bgr[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]
    if W != 960:
        reg = cv2.resize(reg, (max(1, round(reg.shape[1] * 960 / W)), max(1, round(reg.shape[0] * 960 / W))),
                         interpolation=cv2.INTER_AREA)
    th = cv2.morphologyEx(cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY), cv2.MORPH_TOPHAT, KERNEL).astype(np.float32)
    sc = {c: float(cv2.matchTemplate(th, t, cv2.TM_CCOEFF_NORMED).max()) for c, t in TMPL.items()
          if th.shape[0] >= t.shape[0] and th.shape[1] >= t.shape[1]}
    order = sorted(sc.items(), key=lambda kv: -kv[1])
    if not order:
        return None
    second = order[1][1] if len(order) > 1 else 0.0
    return order[0][0] if order[0][1] >= V.STATUS_THR and order[0][1] - second >= V.STATUS_MARGIN else None


def frame_times(video, fps):
    """real time (s) of every frame: <video>.times.npy from the recorder. The container says 30 fps, but a busy
    PC drops frames (session 25 Nov: 24/s on average, 30 frames = up to 1.65 s), so frame counts / fps under-
    measured onset and length (audit X-M5). Without times.npy: frame / fps."""
    tp = video.with_suffix(".times.npy")
    if tp.exists():
        t = np.load(tp).astype(np.float64)
        return t - t[0]
    n = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    return np.arange(n) / (fps or 30.0)


def window(tt, frame, before_s, after_s):
    """frames from before_s before `frame` to after_s after it, by real time -> (first, end)"""
    t0 = tt[frame]
    return int(np.searchsorted(tt, t0 - before_s, "left")), int(np.searchsorted(tt, t0 + after_s, "right"))


def frame_len(tt, i):
    """how long frame i was on screen (s): to the next frame; a long gap counts as at most 0.1 s"""
    d = float(tt[i + 1] - tt[i]) if i + 1 < len(tt) else float(np.median(np.diff(tt))) if len(tt) > 1 else 1 / 30
    return min(d, 0.1)


def video_for(session):
    for p in (ROOT / "data" / "video" / f"{session}.mp4", ROOT / "data" / "video" / f"{session}.mkv",
              ROOT / "data" / "heldout" / f"{session}.mp4"):
        if p.exists() and p.stat().st_size > 1000:       # not a Git LFS pointer
            return p
    return None


def main():
    contacts = json.loads((HERE / "contacts.json").read_text(encoding="utf-8"))["contacts"]
    eye = json.loads((HERE / "eye.json").read_text(encoding="utf-8"))
    rows, missing = [], set()
    for c in contacts:
        key = f"{c['session']}_{c['frame']}"
        v = video_for(c["session"])
        if v is None:
            missing.add(c["session"])
            continue
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        tt = frame_times(v, fps)
        f0, f1 = window(tt, c["frame"], BEFORE_S, AFTER_S)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        offs, length = [], 0.0
        for i in range(f0, f1):
            ok, fr = cap.read()
            if not ok:
                break
            if status(fr) == "staggered":
                dt = float(tt[i] - tt[c["frame"]])
                offs.append(dt)
                if dt >= -0.05:
                    length += frame_len(tt, i)
        after = [t for t in offs if t >= -0.05]
        start = min(after) if after else None
        own, en = c.get("own") or {}, c.get("enemy") or {}
        rows.append({"key": key, "eye": eye.get(key, "?"), "outcome": c["outcome"],
                     "own_turn": own.get("ang"), "enemy_turn": en.get("ang"),
                     "staggered_before": any(t < -0.05 for t in offs),
                     "stagger_start_s": None if start is None else round(start, 3), "stagger_len_s": round(length, 3),
                     "stagger_from_contact": start is not None and start <= ONSET_S and length >= MIN_LEN_S})
    groups = {"real (clash or contact)": [r for r in rows if r["eye"] in ("clash", "contact")],
              "fake": [r for r in rows if r["eye"] == "fake"], "unclear": [r for r in rows if r["eye"] == "unclear"]}
    summary = {g: {"n": len(v), "stagger_from_contact": sum(r["stagger_from_contact"] for r in v),
                   "stagger_lengths_s": sorted(r["stagger_len_s"] for r in v if r["stagger_from_contact"])}
               for g, v in groups.items()}
    out = {"rule": f"'Staggered' starts within {ONSET_S} s after the contact and lasts at least {MIN_LEN_S} s",
           "summary": summary, "missing_videos": sorted(missing), "contacts": rows}
    (HERE / "stagger.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for g, s in summary.items():
        print(f"{g:24s} {s['stagger_from_contact']:2d} of {s['n']:2d} show 'Staggered' from the contact  {s['stagger_lengths_s']}")
    if missing:
        print("videos not here (git lfs pull them):", ", ".join(sorted(missing)))


if __name__ == "__main__":
    main()
