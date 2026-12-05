"""Audit sim: how steady is the recorder's clip crop? crop "main" (old) vs "steady" (recorder v2
Follower) vs "hold" (this audit's steady crop, merged as a third mode on 5 Dec).

1. Replay on the bench recording (bench/runs/rec_raw_20261201_193435_py3.13): each reading's row
   gives the main enemy blade, the second blade and the nearest name tag. The "main" replay is
   checked against the boxes stored in the clips first (so the replay is faithful).
2. Synthetic: 2-3 opponents walk around; the vision's "main enemy" flips between them now and then
   and blades / tags drop out. Truth = the opponent who swings. Reports how often the crop is on
   the swinging opponent during swings, and jumps > half a crop side.
    python bench/audit/sim_clip_follow.py
"""
import json
import pathlib
import sys
import tarfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_recorder as R  # noqa: E402

H, W = 1432, 2552
MODES = ("main", "steady", "hold")


def maker(mode, vi):
    return R.ClipMaker("/nonexistent", None, vi, crop=mode)


def latest_from_row(r, vi):
    ens = []
    if r[vi["en_seen"]] > 0:
        ens.append({"tip": (r[vi["en_tip_x"]], r[vi["en_tip_y"]]), "hilt": (r[vi["en_hilt_x"]], r[vi["en_hilt_y"]]), "id": 1})
    lat = {"enemy": ens[0] if ens else None, "enemies": list(ens), "en_turn": float(r[vi["en_turn_peak"]])}
    if r[vi["en2_seen"]] > 0:
        lat["enemies"].append({"tip": (r[vi["en2_x"]], r[vi["en2_y"]]), "hilt": (r[vi["en2_x"]], r[vi["en2_y"]]), "id": 2})
    return lat


def jumps(boxes, side):
    b = np.array(boxes, float)
    d = np.hypot(np.diff(b[:, 0]), np.diff(b[:, 1]))
    return int((d > side / 2).sum()), len(d), float(np.median(d))


def bench():
    d = ROOT / "bench/runs/rec_raw_20261201_193435_py3.13"
    st = np.load(d / "states.npz")
    cols = [str(c) for c in st["vis_cols"]]
    vi = {c: i for i, c in enumerate(cols)}
    V = st["vis"].astype(np.float32)
    tf = tarfile.open(d / "clips/clips_000.tar")
    clips = [json.load(tf.extractfile(m)) for m in tf.getmembers() if m.name.endswith(".json")]
    res = {}
    for mode in MODES:
        cm = maker(mode, vi)
        boxes = {i: cm._box(H, W, V[i], latest_from_row(V[i], vi), i / 30)[0] for i in range(len(V))}
        nj = ns = 0
        match = tot = 0
        for c in clips:
            bx = [boxes[i] for i in c["frames"]]
            j, n, _ = jumps(bx, bx[0][2])
            nj, ns = nj + j, ns + n
            if mode == "main":
                for i, b in zip(c["frames"], c["boxes"]):
                    tot += 1
                    match += max(abs(boxes[i][0] - b[0]), abs(boxes[i][1] - b[1])) <= 2
        res[mode] = (nj, ns)
        if mode == "main":
            print(f"replay check: 'main' replay equals the stored clip box on {match}/{tot} frames "
                  f"(the vision row holds the tracked blade, the live crop the raw one, so a few differ)")
    stored = 0
    sn = 0
    for c in clips:
        j, n, _ = jumps(c["boxes"], c["boxes"][0][2])
        stored, sn = stored + j, sn + n
    print(f"bench clips ({len(clips)}): steps moving the crop > half its side: stored {stored}/{sn} "
          f"({stored / sn:.1%}), main replay {res['main'][0]}/{res['main'][1]} ({res['main'][0] / res['main'][1]:.1%}), "
          + ", ".join(f"{m} {res[m][0]}/{res[m][1]} ({res[m][0] / res[m][1]:.1%})" for m in MODES[1:]))


def synthetic(seed=0, n=9000, fps=30):
    rng = np.random.default_rng(seed)
    vi = {c: i for i, c in enumerate(["tag_count", "tag_x", "tag_y"])}
    k = 3
    pos = rng.uniform([0.2, 0.3], [0.8, 0.6], (k, 2))
    vel = np.zeros((k, 2))
    main = 0
    swinger, swing_left = 0, 0
    out = {m: [] for m in MODES}
    truth, swinging = [], []
    makers = {m: maker(m, vi) for m in out}
    for i in range(n):
        vel = 0.9 * vel + rng.normal(0, 0.004, (k, 2))
        pos = np.clip(pos + vel, [0.05, 0.2], [0.95, 0.75])
        if swing_left <= 0 and rng.random() < 0.02:
            swinger, swing_left = int(rng.integers(k)), int(rng.integers(4, 10))
        swing_left -= 1
        if rng.random() < 0.04:                       # the vision's main pick flips now and then
            main = int(rng.integers(k))
        if swing_left > 0 and rng.random() < 0.7:     # a swinging opponent's blade nears yours: main
            main = swinger
        seen = rng.random(k) > 0.25                   # blades drop out (blur, turned away)
        if swing_left > 0:
            seen[swinger] = rng.random() > 0.1
        tags = [(float(pos[j, 0]), float(pos[j, 1] - 0.12)) for j in range(k) if rng.random() > 0.3]
        ens = [{"tip": (pos[j, 0] + 0.03, pos[j, 1] - 0.05), "hilt": (pos[j, 0] - 0.01, pos[j, 1] + 0.02), "id": j}
               for j in range(k) if seen[j]]
        mj = main if seen[main] else (int(np.flatnonzero(seen)[0]) if seen.any() else None)
        en = {"tip": (pos[mj, 0] + 0.03, pos[mj, 1] - 0.05), "hilt": (pos[mj, 0] - 0.01, pos[mj, 1] + 0.02), "id": mj} \
            if mj is not None else None
        lat = {"enemy": en, "enemies": ens, "names": tags,
               "en_turn": 9.0 if (swing_left > 0 and mj == swinger) else 1.0}
        row = np.array([len(tags) / 6, tags[0][0], tags[0][1]] if tags else [0, 0, 0], np.float32)
        for m, cm in makers.items():
            out[m].append(cm._box(H, W, row, lat, i / fps)[0])
        truth.append(pos.copy())
        swinging.append(swinger if swing_left > 0 else -1)
    side = out["main"][0][2]
    print(f"synthetic ({k} opponents, {n} readings at {fps}/s, main pick flips 4% of readings, = the swinger 70% of swing readings):")
    for m, bx in out.items():
        b = np.array(bx, float)
        c = (b[:, :2] + side / 2) / [W, H]
        on = [abs(c[i, 0] - truth[i][s, 0]) * W < side / 2 and abs(c[i, 1] - truth[i][s, 1]) * H < side / 2
              for i, s in enumerate(swinging) if s >= 0]
        # whose crop is it: nearest opponent to the crop centre
        who = [int(np.argmin(np.hypot(*(truth[i] - c[i]).T))) for i in range(n)]
        switches = int(sum(a != b for a, b in zip(who, who[1:])))
        j, ns, med = jumps(bx, side)
        print(f"  {m:6s}: jumps > half side {j}/{ns} ({j / ns:.1%}), switches of person {switches}, "
              f"swinging opponent inside the crop {np.mean(on):.1%} of swing readings, median step {med:.0f} px")


if __name__ == "__main__":
    bench()
    synthetic()
