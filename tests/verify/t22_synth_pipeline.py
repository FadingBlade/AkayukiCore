"""Test 22 (Prompt 9): the synthetic-data pipeline without Studio.

Makes fake 'Studio' frames (a v2 barcode bottom-left, like SynthDriver draws it, plus 3 clips of
labels with a known swing), including a clip-switch frame (all-black barcode), a corrupted barcode,
a repeated frame and a frame with JPEG-like noise. Then runs
  synth_capture.py --from-images  ->  overlay_check.py  ->  synth_dataset.py
and checks: right counts (saved / CRC rejected / clip switch / repeated), the barcode is noised out in
the saved image, the timing check passes on good labels and catches a broken one, and every YOLO label
line equals the expected class / box / keypoints (format of pose/build_dataset.py, kpt_shape [7,3]).
Everything is written to a temporary folder and removed (data/synth is not touched).

    python tests/verify/t22_synth_pipeline.py
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))
import framecode as F  # noqa: E402

W, H = 1280, 720


def label(clip, frame, phase, tti, zone, rng):
    def fighter(blade, cx):
        kp = {}
        for i, k in enumerate(F.KP):
            kp[k] = (cx + int(rng.integers(-60, 60)), 200 + 50 * i, int(rng.integers(1, 3)))
        if blade == 5:
            kp["tip"] = (0, 0, 0)                                          # an off-screen point
        return {"blade": blade, "box": (cx - 100, 150, cx + 100, 600), "kp": kp}
    return {"frame": frame, "clip": clip, "zone": zone if phase else 0, "phase": phase,
            "tti_ms": tti if phase else 1023, "arena": 1,
            "opp": fighter(clip % 6, 400), "me": fighter((clip + 2) % 6, 900)}


def frames():
    rng = np.random.default_rng(3)
    out, frame = [], 0
    for clip in (1, 2, 3):
        plan = [(0, 1023)] * 4 + [(1, round((5 - i + 3) / 60 * 1000)) for i in range(1, 6)] + \
               [(2, round((3 - i) / 60 * 1000)) for i in range(1, 4)]
        out.append(("switch", None))
        for ph, tti in plan:
            frame += 1
            out.append(("ok", label(clip, frame, ph, tti, 2, rng)))
    return out


def render(lbl, rng, kind):
    img = np.full((H, W, 3), 90, np.uint8)
    img[:] = (np.linspace(40, 200, W)[None, :, None]).astype(np.uint8)
    if lbl is not None:
        for who in ("opp", "me"):
            for k in F.KP:
                x, y, v = lbl[who]["kp"][k]
                if v:
                    img[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = (0, 0, 255)
    code = np.zeros((F.CODE_H, F.CODE_W, 3), np.uint8) if kind == "switch" else F.encode(lbl)
    if kind == "corrupt":
        code = code.copy()
        code[:, 100:106] = 255 - code[:, 100:106]
    img[H - F.CODE_H:, :F.CODE_W] = code
    if kind == "noisy":
        img = np.clip(img.astype(np.int16) + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
    return img


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    import cv2
    rng = np.random.default_rng(0)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="t22_"))
    synth = ROOT / "data" / "synth"
    run_name = f"_t22_{tmp.name}"
    run_dir = synth / run_name
    fails = []
    try:
        shots = tmp / "shots"
        shots.mkdir()
        seq = frames()
        expected = [l for k, l in seq if k == "ok"]
        i = 0
        for kind, lbl in seq:
            cv2.imwrite(str(shots / f"{i:04d}.png"), render(lbl, rng, kind if kind == "switch" else ("noisy" if i % 7 == 3 else "ok")))
            i += 1
        cv2.imwrite(str(shots / f"{i:04d}.png"), render(expected[5], rng, "ok"))          # repeated frame
        cv2.imwrite(str(shots / f"{i + 1:04d}.png"), render(expected[6], rng, "corrupt"))  # broken barcode
        rc, out = run(["studio/synth_capture.py", "--from-images", str(shots), "--run", run_name, "--search"])
        print(out.strip())
        meta = json.loads((run_dir / "meta.json").read_text())
        c = meta["counts"]
        want = {"saved": len(expected), "clip_switch": 3, "repeated": 1, "crc_rejected": 1}
        for k, v in want.items():
            if c[k] != v:
                fails.append(f"capture count {k} = {c[k]}, want {v}")
        recs = [json.loads(l) for l in (run_dir / "labels.jsonl").read_text().splitlines()]
        for r, e in zip(recs, expected):
            if F.from_json(r) != e:
                fails.append(f"label of frame {e['frame']} differs after capture")
        img = cv2.imread(str(run_dir / "raw" / recs[0]["img"]))
        if F.decode(img[H - F.CODE_H:, :F.CODE_W]) is not None:
            fails.append("barcode still decodable in the saved image (must be noised out)")

        rc, out = run(["studio/overlay_check.py", str(run_dir), "--n", "8", "--prev", "--out", str(tmp / "ov")])
        print(out.strip())
        rep = json.loads((tmp / "ov" / "report.json").read_text())
        if rep["timing"]["problems"] or rep["timing"]["complete_clips_judged"] != 3:
            fails.append("overlay_check timing check failed on good labels")
        if rc != 1 or abs(rep["crc_rejection_rate"] - 1 / 38) > 1e-4:   # 1 broken barcode of 38 decoded: > 1%
            fails.append("overlay_check did not flag the 2.6% CRC rejection rate")
        if len(list((tmp / "ov").glob("*.jpg"))) < 9:
            fails.append("overlay_check wrote too few images")
        # a broken label must be caught by the timing check
        bad = list(recs)
        bad[6] = dict(bad[6], tti_ms=bad[6]["tti_ms"] + 40)
        bad_dir = tmp / "badrun"
        (bad_dir / "raw").mkdir(parents=True)
        (bad_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in bad) + "\n")
        rc_bad, out_bad = run(["studio/overlay_check.py", str(bad_dir), "--n", "0", "--out", str(tmp / "ov_bad")])
        if rc_bad == 0:
            fails.append("overlay_check missed a tti jump")

        rc, out = run(["studio/synth_dataset.py", str(run_dir), "--out", str(tmp / "yolo"), "--crops", "1"])
        print(out.strip())
        if rc != 0:
            fails.append("synth_dataset failed: " + out[-500:])
        yaml_t = (tmp / "yolo" / "dataset.yaml").read_text()
        if "kpt_shape: [7, 3]" not in yaml_t or "flip_idx: [0, 1, 2, 4, 3, 5, 6]" not in yaml_t:
            fails.append("dataset.yaml lacks the pose kpt_shape / flip_idx")
        checked = 0
        for r, e in zip(recs, expected):
            stem = f"synth_{run_name}_{r['img'].rsplit('.', 1)[0]}"
            lab = next((tmp / "yolo" / "labels").glob(f"*/{stem}.txt"))
            lines = [list(map(float, ln.split())) for ln in lab.read_text().split("\n") if ln.strip()]
            for ln, who in zip(lines, ("opp", "me")):
                d = e[who]
                x1, y1, x2, y2 = d["box"]
                want_l = [d["blade"], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
                for k in F.KP:
                    x, y, v = d["kp"][k]
                    want_l += [x / W, y / H, v] if v else [0, 0, 0]
                if len(ln) != 5 + 21 or not np.allclose(ln, want_l, atol=1e-5):
                    fails.append(f"{stem} {who}: label line differs")
                checked += 1
        print(f"checked {checked} YOLO label lines against the known labels")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        if synth.exists() and not any(synth.iterdir()):
            synth.rmdir()
    print("t22 synthetic pipeline: " + ("PASS" if not fails else "FAIL\n  " + "\n  ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
