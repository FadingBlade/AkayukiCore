#!/usr/bin/env python3
"""
t24: recorder v2 clip modes (--clip-crop steady, --clip-rate capture) without the game.

A fake ScreenSource publishes synthetic 1432x2552 frames at 60/s (a bright square = the enemy,
moving right); the test calls Recorder.on_reading at 30/s on every other frame, like VisionTrack,
with a Tracker-style `latest` (one blade at the square) and a vision row with a windup and a clash.
The real tap thread (Recorder.attach_source) cuts the capture-rate crops. Checks:
  - the clip has ~2 frames per reading, frames between readings included, rows / t_ms in order
  - every crop shows the square near its middle (the box follows the enemy, between readings too)
  - akayuki_reccheck passes on the folder
Runs in a few seconds on the CPU. Needs OpenCV and the coach's imports (akayuki_vision).
"""
import json
import pathlib
import sys
import tarfile
import tempfile
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import cv2  # noqa: E402
import akayuki_recorder as R  # noqa: E402
import akayuki_reccheck as RC  # noqa: E402
import akayuki_vision as V  # noqa: E402

H, W = 1432, 2552
SQ = 60


def enemy_x(k):
    return 600 + 12 * k          # px; 12 px per grabbed frame = 720 px/s


def frame(k):
    a = np.zeros((H, W, 4), np.uint8)
    x, y = enemy_x(k), 700
    a[y - SQ // 2:y + SQ // 2, x - SQ // 2:x + SQ // 2, :3] = 255
    return a


class FakeSource:
    def __init__(self):
        self.cond = threading.Condition()
        self.seq, self.t, self.frame, self.rect = 0, 0.0, None, None
        self.halt = threading.Event()
        self.error = None

    def publish(self, arr):
        with self.cond:
            self.frame, self.seq, self.t = arr, self.seq + 1, time.perf_counter()
            self.cond.notify_all()
            return self.seq, self.t

    def wait_new(self, seq, timeout=0.5):
        with self.cond:
            if self.seq <= seq and not self.halt.is_set():
                self.cond.wait(timeout)
            return self.seq, self.t, self.frame, self.rect

    def latest(self):
        with self.cond:
            return self.seq, self.t, self.frame, self.rect


def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    meta = R.session_meta(control_mode="free", game_version="test")
    rec = R.Recorder(tmp / "s", meta, keys=False, mouse=False, hard=False,
                     clip_crop="steady", clip_rate="capture")
    src = FakeSource()
    rec.attach_source(src)
    time.sleep(0.05)
    vi = V.VI
    n_frames = 120                                   # 2 s at 60/s
    for k in range(n_frames):
        arr = frame(k)
        _, t = src.publish(arr)
        time.sleep(1 / 60)
        if k % 2 == 0:                               # the vision reads every other grabbed frame
            row = np.zeros(len(V.VIS_COLS), np.float32)
            row[vi["en_seen"]] = 1
            if 40 <= k < 60:
                row[vi["en_turn_peak"]] = 8.0        # windup
            if k == 70:
                row[vi["clash"]] = 1.0
            x = enemy_x(k) / W
            en = {"id": 1, "hilt": (x, 660 / H), "tip": (x, 740 / H)}
            rec.on_reading(t, arr, None, row, {"enemy": en, "enemies": [en], "names": [], "dead": False})
    src.halt.set()
    s = rec.close()
    assert s["error"] is None, s
    folder = tmp / "s"
    with tarfile.open(next((folder / "clips").glob("clips_*.tar"))) as tf:
        infos = [json.loads(tf.extractfile(m).read()) for m in tf if m.name.endswith(".json")]
        assert len(infos) == 1, infos
        info = infos[0]
        jp = {int(m.name.split("/")[1][:-4]): tf.extractfile(m).read() for m in tf if m.name.endswith(".jpg")}
    m = json.loads((folder / "meta.json").read_text())["clips"]
    print(f"clip: {len(info['frames'])} frames over {len(set(info['rows']))} readings; "
          f"also readings {m['frames_also_readings']}, between {m['frames_between_readings']}, "
          f"tap skipped {m['tap_skipped']}")
    assert len(info["frames"]) >= 1.6 * len(set(info["rows"])), "not ~2 frames per reading"
    assert m["frames_between_readings"] > 0
    off = []
    for fr, b in zip(info["frames"], info["boxes"]):
        img = cv2.imdecode(np.frombuffer(jp[fr], np.uint8), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(img > 128)
        assert len(xs), f"frame {fr}: enemy not in the crop"
        off.append(abs(xs.mean() - 48) / 96)
    print(f"enemy offset from the crop middle (share of the crop): max {max(off):.2f}, mean {np.mean(off):.2f}")
    assert max(off) < 0.25
    res = RC.check(folder)
    assert not res["fail"], res["fail"]
    print("t24 OK")


if __name__ == "__main__":
    main()
