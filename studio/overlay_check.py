#!/usr/bin/env python3
"""Overlay check for a synthetic capture run (design 13.7, Prompt 9). Runs on Python 3.13 and 3.15.

Draws the decoded labels back onto the captured frames, so you can see whether they sit where they
should, and checks the labels for consistency:

  * 50 frames (spread over the run, or --frames), each with
      - boxes: opponent orange, you blue, with the blade type;
      - keypoints in a fixed colour each (head, chest, hips, left hand, right hand, hilt, tip):
        filled = visible (2), ring = hidden behind something (1), absent = off screen (0);
      - zone / phase / tti_ms of the opponent's swing;
      - a strip of 6x close-ups of the opponent's hands, hilt and tip with a 2 px ring, for the
        "within 2 px" check; with --prev, the previous frame's points as grey crosses (lag check:
        if the drawn hands sit where the grey crosses are, the hands lag one frame ->
        synth_dataset.py --shift-hands 1).
  * contact_sheet.jpg: all 50 small, to scan quickly.
  * timing (13.7 check 3, the label side): per clip the phase goes idle -> pull-back -> arc, tti_ms
    falls by one frame (16-17 ms) per frame and ends at 0. Whether phase 2 starts when the arc starts
    ON SCREEN is for your eyes: --clip N draws every frame of clip N.
  * CRC rejection rate from meta.json (13.7 check 4, < 1%).
  * how often each keypoint is visible / hidden / off screen, and the blade-type counts.

Output: debug/synth_overlay/<run>/ (+ report.json). Exit code 1 if a label check fails.

    python studio/overlay_check.py data/synth/20261202_1
    python studio/overlay_check.py data/synth/20261202_1 --prev --clip 12
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import framecode as F  # noqa: E402

OUT = ROOT / "debug" / "synth_overlay"
KP_BGR = {"head": (255, 255, 255), "chest": (0, 255, 255), "hips": (255, 0, 255),
          "left_hand": (0, 255, 0), "right_hand": (0, 0, 255), "hilt": (255, 255, 0), "tip": (0, 128, 255)}
WHO_BGR = {"opp": (0, 140, 255), "me": (255, 120, 0)}
ZOOM_KP = ("left_hand", "right_hand", "hilt", "tip")
ZOOM, ZR = 6, 16           # 6x close-ups of a 32x32 px window


def load_run(run):
    recs = [json.loads(ln) for ln in (run / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in recs:
        r["_key"] = (r["clip"], r["frame"])
    return recs


def timing_check(recs, step_ms=1000 / 60):
    """label-side timing per clip; only clips seen from the first to the last frame are judged"""
    by_clip = {}
    for r in sorted(recs, key=lambda r: (r["clip"], r["frame"])):
        by_clip.setdefault(r["clip"], []).append(r)
    problems, judged, gaps = [], 0, 0
    lengths = {"idle": [], "pull": [], "arc": []}
    for clip, rows in by_clip.items():
        frames = [r["frame"] for r in rows]
        missing = (frames[-1] - frames[0] + 1) - len(frames)
        gaps += missing
        complete = rows[-1]["phase"] == 2 and rows[-1]["tti_ms"] == 0 and rows[0]["phase"] == 0
        prev = None
        for r in rows:
            if r["phase"] == 0 and (r["zone"] != 0 or r["tti_ms"] != 1023):
                problems.append(f"clip {clip} frame {r['frame']}: idle but zone {r['zone']} / tti {r['tti_ms']}")
            if r["phase"] > 0 and not 1 <= r["zone"] <= 5:
                problems.append(f"clip {clip} frame {r['frame']}: phase {r['phase']} with zone {r['zone']}")
            if prev is not None:
                if r["phase"] < prev["phase"]:
                    problems.append(f"clip {clip} frame {r['frame']}: phase went back {prev['phase']} -> {r['phase']}")
                if r["phase"] > 0 and prev["phase"] > 0:
                    d = (prev["tti_ms"] - r["tti_ms"]) / (r["frame"] - prev["frame"])
                    if abs(d - step_ms) > 1.5:
                        problems.append(f"clip {clip} frame {r['frame']}: tti fell {d:.1f} ms per frame (want {step_ms:.1f})")
            prev = r
        if complete and not missing:
            judged += 1
            for name, ph in (("idle", 0), ("pull", 1), ("arc", 2)):
                lengths[name].append(sum(r["phase"] == ph for r in rows))
    summary = {"clips": len(by_clip), "complete_clips_judged": judged, "missing_frames_inside_clips": gaps,
               "problems": len(problems)}
    for k, v in lengths.items():
        if v:
            summary[f"{k}_frames_min_median_max"] = [int(min(v)), float(np.median(v)), int(max(v))]
    return summary, problems


def visibility_stats(recs):
    out = {}
    for who in ("opp", "me"):
        for k in F.KP:
            v = np.array([r[who]["kp"][k][2] for r in recs])
            out[f"{who}.{k}"] = {"visible": round(float((v == 2).mean()), 3),
                                 "hidden": round(float((v == 1).mean()), 3),
                                 "off_screen": round(float((v == 0).mean()), 3)}
    blades = {}
    for r in recs:
        for who in ("opp", "me"):
            b = F.BLADES[r[who]["blade"]] if r[who]["blade"] < len(F.BLADES) else f"bad_{r[who]['blade']}"
            blades[b] = blades.get(b, 0) + 1
    return out, blades


def draw(img, rec, prev=None):
    import cv2
    out = img.copy()
    for who in ("opp", "me"):
        d = rec[who]
        x1, y1, x2, y2 = d["box"]
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            cv2.rectangle(out, (x1, y1), (x2, y2), WHO_BGR[who], 1)
            cv2.putText(out, f"{who}: {F.BLADES[d['blade']]}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHO_BGR[who], 1, cv2.LINE_AA)
        if prev is not None:
            for k in F.KP:
                x, y, v = prev[who]["kp"][k]
                if v:
                    cv2.drawMarker(out, (x, y), (150, 150, 150), cv2.MARKER_CROSS, 7, 1)
        for k in F.KP:
            x, y, v = d["kp"][k]
            if v == 2:
                cv2.circle(out, (x, y), 3, KP_BGR[k], -1, cv2.LINE_AA)
            elif v == 1:
                cv2.circle(out, (x, y), 4, KP_BGR[k], 1, cv2.LINE_AA)
    txt = (f"clip {rec['clip']} frame {rec['frame']} arena {rec['arena']}  zone {F.ZONES[rec['zone']]}  "
           f"phase {F.PHASES[rec['phase']]}  tti {rec['tti_ms']} ms")
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    # close-up strip: the opponent's hands, hilt and tip, 6x, a 2 px ring around the labelled point
    tiles = []
    h, w = img.shape[:2]
    for k in ZOOM_KP:
        x, y, v = rec["opp"]["kp"][k]
        tile = np.zeros((2 * ZR * ZOOM, 2 * ZR * ZOOM, 3), np.uint8)
        if v:
            pad = cv2.copyMakeBorder(img, ZR, ZR, ZR, ZR, cv2.BORDER_CONSTANT)
            crop = pad[y:y + 2 * ZR, x:x + 2 * ZR]
            tile = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
            c = ZR * ZOOM + ZOOM // 2
            cv2.circle(tile, (c, c), 2 * ZOOM, KP_BGR[k], 1, cv2.LINE_AA)
            if prev is not None and prev["opp"]["kp"][k][2]:
                px, py = prev["opp"]["kp"][k][:2]
                cv2.drawMarker(tile, (c + (px - x) * ZOOM, c + (py - y) * ZOOM), (150, 150, 150),
                               cv2.MARKER_CROSS, 14, 1)
        cv2.putText(tile, f"{k} {'vis' if v == 2 else 'hid' if v == 1 else 'off'}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, KP_BGR[k], 1, cv2.LINE_AA)
        tiles.append(tile)
    strip = np.hstack(tiles)
    if strip.shape[1] > w:
        strip = cv2.resize(strip, (w, int(strip.shape[0] * w / strip.shape[1])))
    strip = cv2.copyMakeBorder(strip, 0, 0, 0, w - strip.shape[1], cv2.BORDER_CONSTANT)
    return np.vstack([out, strip])


def contact_sheet(images, cols=5, width=360):
    import cv2
    if not images:
        return None
    thumbs = [cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1]))) for im in images]
    th = max(t.shape[0] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs]
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    return np.vstack(rows)


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder, e.g. data/synth/20261202_1")
    ap.add_argument("--n", type=int, default=50, help="frames to draw")
    ap.add_argument("--frames", help="comma-separated clip_frame names instead, e.g. 00012_0000345")
    ap.add_argument("--clip", type=int, action="append", help="draw every frame of this clip (timing check)")
    ap.add_argument("--prev", action="store_true", help="also draw the previous frame's points (lag check)")
    ap.add_argument("--out", help=f"default {OUT}/<run name>")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    recs = load_run(run)
    if not recs:
        sys.exit(f"{run}/labels.jsonl is empty")
    by_key = {r["_key"]: r for r in recs}
    out = pathlib.Path(a.out) if a.out else OUT / run.name
    out.mkdir(parents=True, exist_ok=True)

    if a.frames:
        want = set(a.frames.split(","))
        pick = [r for r in recs if r["img"].rsplit(".", 1)[0] in want]
    else:
        idx = np.linspace(0, len(recs) - 1, min(a.n, len(recs))).round().astype(int)
        pick = [recs[i] for i in sorted(set(idx.tolist()))]
    for c in a.clip or []:
        pick += sorted((r for r in recs if r["clip"] == c), key=lambda r: r["frame"])
    drawn = []
    for r in pick:
        img = cv2.imread(str(run / "raw" / r["img"]))
        if img is None:
            print(f"  missing image {r['img']}")
            continue
        prev = by_key.get((r["clip"], r["frame"] - 1)) if a.prev else None
        im = draw(img, r, prev)
        cv2.imwrite(str(out / r["img"]), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if len(drawn) < a.n:
            drawn.append(im)
    sheet = contact_sheet(drawn)
    if sheet is not None:
        cv2.imwrite(str(out / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    timing, problems = timing_check(recs)
    vis, blades = visibility_stats(recs)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8")) if (run / "meta.json").exists() else {}
    rate = meta.get("crc_rejection_rate")
    report = {"run": str(run), "frames": len(recs), "drawn": len(pick), "timing": timing,
              "timing_problems_first_50": problems[:50], "crc_rejection_rate": rate,
              "crc_counts": meta.get("counts"), "blade_counts": blades, "visibility": vis}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"{len(recs)} labelled frames in {run}; drew {len(pick)} -> {out}")
    print(f"  timing (label side): {timing['complete_clips_judged']} complete clips of {timing['clips']}, "
          f"{timing['problems']} problems, {timing['missing_frames_inside_clips']} frames missing inside clips")
    for k in ("idle", "pull", "arc"):
        if f"{k}_frames_min_median_max" in timing:
            print(f"    {k} frames min / median / max: {timing[f'{k}_frames_min_median_max']}")
    for p in problems[:10]:
        print("    " + p)
    if rate is not None:
        print(f"  CRC rejection rate: {rate:.2%} ({'ok' if rate < 0.01 else 'TOO HIGH: >= 1%'})")
    print("  blades: " + ", ".join(f"{k} {v}" for k, v in sorted(blades.items())))
    for k in ("opp.right_hand", "opp.hilt", "opp.tip", "me.tip"):
        v = vis[k]
        print(f"  {k}: visible {v['visible']:.0%}, hidden {v['hidden']:.0%}, off screen {v['off_screen']:.0%}")
    print("  now look at the close-up strips: the rings must sit on the hands, the hilt (blade meets guard) "
          "and the tip (end of the steel) within 2 px")
    bad = timing["problems"] > 0 or (rate is not None and rate >= 0.01) or any(b.startswith("bad_") for b in blades)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
