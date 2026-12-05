#!/usr/bin/env python3
"""
How steady are the attack-clip crops of a recorder-v2 folder? (clip modes, docs/recorder_v2.md)

    python bench/clip_steadiness.py bench/runs/rec_raw_20261201_193435_py3.13 [more folders]

Per folder, over all clips:
  jump rate     share of consecutive clip frames whose crop centre moved by more than half the
                crop side (the crop jumped to another place / person mid-clip). Reported per
                clip-frame step and per reading step (for "capture" clips: the box at the last
                frame of each states row against the previous row's, so both modes compare alike)
  step px       p50 / p95 of the crop centre's move per step
  main blade in crop
                share of clip frames whose states row has the main enemy blade (en_seen) with its
                midpoint inside the crop box (what the old mode centred on; a steady crop that
                follows another opponent can legitimately score lower here)
  ... before contacts
                the same over the 6 readings up to each contact (clash, hit, landed, death): the
                attacker's blade should be in the crop when it matters most
  frames, MB    clip frames and tar bytes; MB per 30 min scaled by the states duration
Writes nothing; prints one block per folder and a JSON line (--json FILE also saves it).
"""
import argparse
import json
import pathlib
import tarfile

import numpy as np


def clips(folder):
    for shard in sorted((pathlib.Path(folder) / "clips").glob("clips_*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf:
                if m.name.endswith(".json"):
                    yield json.loads(tf.extractfile(m).read())


def centre(b):
    return b[0] + b[2] / 2, b[1] + b[2] / 2


def measure(folder):
    folder = pathlib.Path(folder)
    st = np.load(folder / "states.npz")
    cols = list(st["vis_cols"])
    vis = st["vis"].astype(np.float32)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    W, H = meta["capture"]["game_area"]
    secs = float(st["t_ms"][-1]) / 1000
    ci = {c: cols.index(c) for c in ("en_seen", "en_tip_x", "en_tip_y", "en_hilt_x", "en_hilt_y")}
    steps, jumps, rsteps, rjumps, inside, seen, nfr, ncl = [], 0, 0, 0, 0, 0, 0, 0
    opp_ids = []
    c_in = c_n = 0
    for info in clips(folder):
        ncl += 1
        boxes = info["boxes"]
        rows = info.get("rows", info["frames"])
        nfr += len(boxes)
        for a, b in zip(boxes, boxes[1:]):
            (ax, ay), (bx, by) = centre(a), centre(b)
            d = float(np.hypot(bx - ax, by - ay))
            steps.append(d)
            jumps += d > b[2] / 2
        # per reading: the last box of each states row
        last = {}
        for r, b in zip(rows, boxes):
            last[r] = b
        rb = [last[r] for r in sorted(last)]
        for a, b in zip(rb, rb[1:]):
            (ax, ay), (bx, by) = centre(a), centre(b)
            rsteps += 1
            rjumps += np.hypot(bx - ax, by - ay) > b[2] / 2
        for r, b in zip(rows, boxes):
            v = vis[r]
            if v[ci["en_seen"]] > 0:
                seen += 1
                mx = (v[ci["en_tip_x"]] + v[ci["en_hilt_x"]]) / 2 * W
                my = (v[ci["en_tip_y"]] + v[ci["en_hilt_y"]]) / 2 * H
                inside += b[0] <= mx < b[0] + b[2] and b[1] <= my < b[1] + b[2]
        last_box = {r: b for r, b in zip(rows, boxes)}
        for ci_, _ in info["contacts"]:
            for r in range(ci_ - 5, ci_ + 1):
                if r in last_box and vis[r, ci["en_seen"]] > 0:
                    b = last_box[r]
                    mx = (vis[r, ci["en_tip_x"]] + vis[r, ci["en_hilt_x"]]) / 2 * W
                    my = (vis[r, ci["en_tip_y"]] + vis[r, ci["en_hilt_y"]]) / 2 * H
                    c_n += 1
                    c_in += b[0] <= mx < b[0] + b[2] and b[1] <= my < b[1] + b[2]
        opp = info.get("opponent")
        if opp:
            ids = [i for i in opp["id"] if i is not None]
            opp_ids.append(len(set(ids)))
    cbytes = sum(f.stat().st_size for f in (folder / "clips").glob("clips_*.tar"))
    s = np.asarray(steps) if steps else np.zeros(1)
    out = {"folder": folder.name, "crop": meta["clips"].get("crop", "main"),
           "rate": meta["clips"].get("rate", "reading"), "clips": ncl, "frames": nfr,
           "jump_rate_per_frame_step": round(jumps / max(1, len(steps)), 4),
           "jump_rate_per_reading_step": round(rjumps / max(1, rsteps), 4),
           "reading_steps": rsteps,
           "step_px_p50_p95": [round(float(np.percentile(s, 50)), 1), round(float(np.percentile(s, 95)), 1)],
           "main_blade_in_crop": round(inside / max(1, seen), 3), "frames_with_main_blade": seen,
           "main_blade_in_crop_before_contacts": round(c_in / max(1, c_n), 3), "contact_readings": c_n,
           "clips_MB": round(cbytes / 1e6, 2), "clips_MB_per_30min": round(cbytes / 1e6 * 1800 / secs, 1),
           "bytes_per_frame": round(cbytes / max(1, nfr)),
           "follow": meta["clips"].get("follow"),
           "blade_tracks_per_clip_mean": round(float(np.mean(opp_ids)), 2) if opp_ids else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = [measure(f) for f in a.folders]
    for r in res:
        print(f"{r['folder']}  crop {r['crop']}, rate {r['rate']}: {r['clips']} clips, {r['frames']} frames, "
              f"jump rate {100 * r['jump_rate_per_reading_step']:.1f}% per reading step "
              f"({100 * r['jump_rate_per_frame_step']:.1f}% per frame step), step px p50/p95 {r['step_px_p50_p95']}, "
              f"main blade in crop {100 * r['main_blade_in_crop']:.1f}% "
              f"({100 * r['main_blade_in_crop_before_contacts']:.1f}% before contacts), {r['clips_MB']} MB "
              f"({r['clips_MB_per_30min']} MB / 30 min, {r['bytes_per_frame']} B/frame)")
    print(json.dumps(res))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
