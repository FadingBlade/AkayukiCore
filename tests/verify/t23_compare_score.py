"""Test 23 (Prompt 9): the scorer of studio/compare_abcd.py (design 13.6: blade tip within 10 px).
Known ground truth and predictions; checks matching (IoU >= 0.5, one-to-one by confidence), tip
accuracy with misses counted, the 10 px edge, keypoint confidence, blade-type accuracy and that
tantos in flight (class 7) are not scored as fighters. Runs on 3.13 and 3.15, no ultralytics.

    python tests/verify/t23_compare_score.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "studio"))
import compare_abcd as M  # noqa: E402


def kp(tip, v=2):
    k = np.zeros((7, 3), np.float32)
    k[:, :2] = 50
    k[:, 2] = v
    k[6] = (*tip, v)
    return k


def main():
    gt = [[(0, 0, 0, 100, 200, kp((90, 10))), (3, 300, 0, 400, 200, kp((390, 10))), (7, 500, 0, 520, 20, kp((510, 5)))],
          [(5, 0, 0, 100, 200, kp((50, 50)))],
          [(1, 0, 0, 100, 200, kp((0, 0), v=0))]]                       # tip not labelled: not counted
    pk = lambda tip, c=0.9: np.concatenate([kp(tip)[:, :2], np.full((7, 1), c)], 1)  # noqa: E731
    pred = [[(0, 2, 0, 100, 200, pk((96, 18)), 0.9),       # tip 10.0 px away: hit (<= 10)
             (4, 300, 0, 400, 200, pk((390, 21)), 0.8),    # 11 px: miss; class 4 vs 3: wrong blade
             (0, 305, 0, 405, 200, pk((390, 10)), 0.3),    # duplicate on the same fighter, lower conf: unmatched
             (7, 500, 0, 520, 20, pk((510, 5)), 0.9)],     # thrown tanto: ignored
            [(5, 0, 0, 100, 200, pk((50, 50), c=0.2), 0.9)],  # right place, keypoint conf too low: miss
            []]
    s = M.score(gt, pred)
    fails = []
    want = {"tips_labelled": 3, "fighters_labelled": 4, "blade_type_scored": 3}
    for k, v in want.items():
        if s[k] != v:
            fails.append(f"{k} = {s[k]}, want {v}")
    if abs(s["tip_acc_10px"] - 1 / 3) > 1e-9:
        fails.append(f"tip_acc = {s['tip_acc_10px']}, want 1/3")
    if abs(s["box_recall_iou50"] - 3 / 4) > 1e-9:
        fails.append(f"box recall = {s['box_recall_iou50']}, want 3/4")
    if abs(s["blade_type_acc"] - 2 / 3) > 1e-9:
        fails.append(f"blade type acc = {s['blade_type_acc']}, want 2/3")
    print(s["tip_acc_10px"], s["box_recall_iou50"], s["blade_type_acc"])
    print("t23 compare scorer: " + ("PASS" if not fails else "FAIL\n  " + "\n  ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
