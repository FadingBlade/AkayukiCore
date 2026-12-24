"""Check that blood-bar sampling follows the captured frame size, not a fixed pixel resolution."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import hud  # noqa: E402


def frame_at_size(width, height, blood=14):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    x0, x1 = (round(x * width) for x in hud.BAR_X)
    y0, y1 = (round(y * height) for y in hud.BAR_Y)
    segment_width = (x1 - x0) / hud.BAR_SEGS
    for i in range(blood):
        left = round(x0 + i * segment_width)
        right = round(x0 + (i + 1) * segment_width)
        frame[y0:y1, left:right] = hud.BAR_FULL
    return frame


def main():
    failures = []
    for width, height in ((1280, 720), (1600, 900), (1920, 1200), (2560, 1080), (2560, 1440)):
        result = hud.HudReader(load_templates=False).read(frame_at_size(width, height))
        ok = result["blood"] == 14
        print(f"{'PASS' if ok else 'FAIL'} {width}x{height}: blood={result['blood']}")
        if not ok:
            failures.append((width, height, result["blood"]))
    if failures:
        raise SystemExit(f"resolution scaling failed: {failures}")


if __name__ == "__main__":
    main()
