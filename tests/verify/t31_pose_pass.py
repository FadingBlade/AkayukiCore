"""Test 31: anticip/pose_pass.py (Prompt 3c -> 6 hand-over) writes a pose.npz the labeller can use.

A synthetic session (anticip/synth.py) gives the true keypoints of both fighters. A small lossless
video is written for it (every frame carries its own number in its pixels), with frame times on the
same clock as states.npz, one stretch of dropped frames and a 2x different frame size from the game
area. A fake detector reads the frame number back and returns the true fighters in shuffled order,
plus a bystander that walks right up to the opponent, plus a low-confidence stretch.

Checks: rows line up with the right frames (dropped stretch -> NaN), you and the opponent are told
apart (never the bystander while the vision row sees the enemy blade), keypoints are scaled back to
game-area pixels, low-confidence points are NaN unless the vision row has that blade (src = 2),
pose.npz is never overwritten without force, and the labeller gives the same swings on the written
pose as on the true pose. No GPU, no game, no model files. Needs OpenCV.
"""
import pathlib
import shutil
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from anticip import interfaces as I  # noqa: E402
from anticip import labeller as L  # noqa: E402
from anticip import pose_pass as PP  # noqa: E402
from anticip import synth  # noqa: E402
from anticip.common import K  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


# --- rows_to_frames on its own
times = np.array([0.0, 0.033, 0.067, 0.3, 0.333])
got = PP.rows_to_frames(np.array([0.0, 0.034, 0.15, 0.31, 0.5]), times, 0.05)
check(got.tolist() == [0, 1, -1, 3, -1], f"rows_to_frames nearest frame, gaps -> -1 ({got.tolist()})")

# --- pick_pair on its own: your blade drawn over a small far-away enemy (seen on real footage) must not
# make that enemy "you"; the big close fighter is you, the far one the opponent
def det(x0, y0, x1, y1, hand):
    k = np.zeros((7, 3))
    k[:, :2] = ((x0 + x1) / 2, (y0 + y1) / 2)
    k[:, 2] = 0.9
    k[K["right_hand"], :2] = hand
    return PP.Det((x0, y0, x1, y1), 0.9, 0, k)


far = det(900, 400, 960, 520, (950, 470))            # 120 px of 1440: a far enemy
close = det(1000, 500, 1500, 1400, (1300, 900))       # 900 px: you, camera close behind
km, ko = PP.pick_pair([far, close], np.array([952.0, 468.0]), None, None, np.array([930.0, 450.0]), None, (2560, 1440))
check((km, ko) == (1, 0), f"your blade over a far enemy: you = the close fighter, opponent = the far one ({km}, {ko})")

tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_t31_"))
try:
    ses = tmp / "s1"
    synth.make_session(ses, 16, seed=3)
    truth = dict(np.load(ses / "pose.npz"))
    truth_dir = tmp / "truth"
    shutil.copytree(ses, truth_dir)
    L.label_folder(truth_dir)
    (ses / "pose.npz").unlink()

    # states.npz: a perf_counter start and the vision row columns the recorder writes (fractions)
    z = dict(np.load(ses / "states.npz"))
    n = len(z["t_ms"])
    W, H = synth.W, synth.H
    me_t, opp_t = truth["me"], truth["opp"]
    cols = list(z["vis_cols"]) + ["own_seen", "own_hilt_x", "own_hilt_y", "own_tip_x", "own_tip_y",
                                  "en_hilt_x", "en_hilt_y", "en_tip_x", "en_tip_y", "tag_count", "tag_x", "tag_y"]
    extra = np.zeros((n, 12), np.float32)
    extra[:, 0] = 1
    extra[:, 1:3] = me_t[:, K["hilt"], :2] / (W, H)
    extra[:, 3:5] = me_t[:, K["tip"], :2] / (W, H)
    extra[:, 5:7] = opp_t[:, K["hilt"], :2] / (W, H)
    extra[:, 7:9] = opp_t[:, K["tip"], :2] / (W, H)
    blind = np.zeros(n, bool)
    blind[200:260] = True                       # the vision row loses the enemy blade here: follow by position
    z["vis"] = np.c_[z["vis"].astype(np.float32), extra].astype(np.float16)
    z["vis"][blind, cols.index("en_seen")] = 0
    z["vis_cols"] = np.array(cols)
    T0 = 1234.5
    z["t0_pc"] = np.float64(T0)
    I.save_npz(ses / "states.npz", **z)
    (ses / "meta.json").write_text('{"capture": {"game_area": [%d, %d]}}' % (W, H), encoding="utf-8")

    # video: 60 fps, 1280x720 (half the game area), frame number in the pixels, frames 400-430 dropped
    FW, FH = W // 2, H // 2
    sc = 0.5
    t_end = T0 + z["t_ms"][-1] / 1000 + 0.2
    ft = np.arange(T0 - 0.1, t_end, 1 / 60)
    drop_t = (T0 + z["t_ms"][400] / 1000, T0 + z["t_ms"][430] / 1000)
    ft = ft[(ft < drop_t[0] - 0.02) | (ft > drop_t[1] + 0.02)]
    vid = tmp / "video" / "session_test.mkv"
    vid.parent.mkdir()
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"FFV1"), 60, (FW, FH))
    assert wr.isOpened(), "no FFV1 writer"
    small = np.zeros((FH, FW, 3), np.uint8)
    for i in range(len(ft)):
        small[:4, :3] = np.array([i & 255, (i >> 8) & 255, (i >> 16) & 255], np.uint8)[None, None, ::-1]
        wr.write(small)
    wr.release()
    np.save(vid.with_name("session_test.times.npy"), ft)
    frame_t = ft

    calls = []

    class Fake:
        source = "fake detector (test 31)"

        def __call__(self, bgr):
            b, g, r = (int(v) for v in bgr[1, 1])
            i = r | (g << 8) | (b << 16)
            calls.append(i)
            # the states row this frame stands for (nearest in time) -> its true pose, in frame pixels
            row = int(np.argmin(np.abs((T0 + z["t_ms"] / 1000) - frame_t[i])))
            out = []
            for who, kp in (("me", me_t[row]), ("opp", opp_t[row])):
                k = kp.astype(np.float64).copy()
                k[:, :2] *= sc
                k[:, 2] = 0.9
                if 500 <= row < 520:
                    k[K["tip"], 2] = 0.1                   # model unsure of the tip: vision row fills it
                x0, y0 = k[:5, :2].min(0) - 10          # body box without the blade (labelling guide)
                x1, y1 = k[:5, :2].max(0) + 10
                if who == "me":                            # your whole body, head to feet: ~0.6 of the frame
                    y1 = y0 + 0.6 * FH
                out.append(PP.Det((x0, y0, x1, y1), 0.9, 0, k))
            # a bystander: far away, then standing right next to the opponent (rows 100-180)
            o = opp_t[row].astype(np.float64).copy()
            o[:, 2] = 0.9
            o[:, 0] += 180 if 100 <= row < 180 else 900
            o[:, :2] *= sc
            x0, y0 = o[:5, :2].min(0) - 10
            x1, y1 = o[:5, :2].max(0) + 10
            out.append(PP.Det((x0, y0, x1, y1), 0.95, 0, o))
            rng = np.random.default_rng(i)
            return [out[j] for j in rng.permutation(len(out))]

    PP.pose_session(ses, Fake(), video=vid, post=lambda *a: None)
    p = np.load(ses / "pose.npz")
    me, opp, src_opp, frame = p["me"], p["opp"], p["src_opp"], p["frame"]
    check(len(set(calls)) == len(calls), f"each frame detected once ({len(calls)} calls)")
    gap = frame < 0
    check(gap[401:430].all() and gap.sum() < 40, f"dropped stretch -> no frame ({int(gap.sum())} rows)")
    check(np.isnan(me[gap]).all() and np.isnan(opp[gap, :5]).all(), "rows with no frame have no body points")
    ok = ~gap
    body = [K[k] for k in ("head", "chest", "hips", "left_hand", "right_hand")]
    exact = ok & (np.abs(frame_t[np.maximum(frame, 0)] - (T0 + z["t_ms"] / 1000)) < 1 / 120 + 1e-6)
    ok_lc = exact.copy()
    ok_lc[500:520] = False
    # rows next to the dropped stretch take a frame up to 50 ms away, which the fake maps to a neighbouring
    # row: compare only rows whose frame is the nearest 60/s frame (within 8.3 ms)
    e_me = np.nanmax(np.abs(me[ok_lc][:, :, :2] - me_t[ok_lc][:, :, :2]))
    e_opp = np.nanmax(np.abs(opp[ok_lc][:, :, :2] - opp_t[ok_lc][:, :, :2]))
    check(e_me < 0.01 and e_opp < 0.01, f"keypoints back in game-area pixels (max err me {e_me:.3g}, opp {e_opp:.3g} px)")
    chosen_far = np.abs(opp[ok, K["chest"], 0] - opp_t[ok, K["chest"], 0]) > 50
    check(not chosen_far.any(), f"bystander never taken for the opponent ({int(chosen_far.sum())} rows)")
    check(np.isfinite(opp[200:260, K["chest"], 0]).all(), "opponent followed while the vision row lost the enemy blade")
    lc = slice(500, 520)
    check((src_opp[lc, K["tip"]] == 2).all() and np.allclose(opp[lc, K["tip"], 2], PP.VISION_CONF),
          "low-confidence tip -> the vision row's tip, marked src 2")
    check(np.allclose(opp[lc, K["tip"], :2], opp_t[lc, K["tip"], :2], atol=2.0), "vision tip in the right place")
    check((src_opp[ok_lc][:, body] == 1).all(), "model points marked src 1")

    # the loaders and the labeller accept it
    I.load_pose(ses, n)
    msgs = []
    PP.pose_session(ses, Fake(), video=vid, post=msgs.append)
    check(any("exists" in m for m in msgs), "an existing pose.npz is kept without --force")
    lab = L.label_folder(ses)
    ref = np.load(truth_dir / "labels.npz")
    new = np.load(ses / "labels.npz")
    same = ok & ok_lc
    agree = float((new["zone"][same] == ref["zone"][same]).mean())
    check(agree >= 0.98, f"labeller zones on the written pose match the true pose ({agree:.1%} of rows)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("t31:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
