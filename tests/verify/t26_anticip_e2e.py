"""Test 26: the anticipation pipeline end to end on small synthetic sessions (Prompt 6).

synth sessions -> labeller -> clip cache -> training (all four encoders, a few steps) -> metrics.json,
and the never-overwrite rule. NEEDS CUDA (.venv-lab); everything goes to a temp folder.
DINOv2 runs with random weights (no download). A few minutes on an RTX 4070 SUPER.
"""
import json
import pathlib
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

if not torch.cuda.is_available():
    print("t26 anticip e2e: SKIPPED (needs CUDA: run it with .venv-lab)")
    sys.exit(0)

from anticip import dataset as D  # noqa: E402
from anticip import train as T  # noqa: E402

tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_t26_"))
try:
    D.CACHE = T.CACHE = tmp / "cache"
    out = tmp / "models" / "anticip_test"
    args = ["--synth", "--synth-dir", str(tmp / "synth"), "--synth-swings", "25", "--compare",
            "--compare-steps", "30", "--steps", "40", "--batch", "8", "--out", str(out)]
    T.main(args)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert (out / "model.pt").exists()
    assert set(m["encoder_comparison"]["results"]) == {"cnn", "resnet18", "mobilenet", "dinov2"}
    h = m["heldout"]
    for k in ("zone_acc", "tti_median_err_ms", "miss_recall", "false_miss_rate", "pass",
              "zone_acc_by_ms_before_contact", "tell_ms_median", "path_vs_straight_line_150ms", "encoder_latency"):
        assert k in h, k
    assert set(h["pass"]) == set(T.CRITERIA)
    for kind in ("swings.json", "labels.npz"):
        assert (tmp / "synth" / "heldout_synth" / kind).exists()
    sw = json.loads((tmp / "synth" / "heldout_synth" / "swings.json").read_text())
    assert "deaths" in sw and sw["labeller"] >= 2
    # never overwrite a model
    try:
        T.main(args)
        raise AssertionError("a second run overwrote models/.../model.pt")
    except SystemExit as e:
        assert "never overwritten" in str(e), e
    print("t26 anticip e2e: PASS  (synthetic: zone", round(h["zone_acc"] or 0, 3), " TTI median",
          round(h["tti_median_err_ms"] or 0, 1), "ms after 40 steps; winner", m["encoder_comparison"]["winner"], ")")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
