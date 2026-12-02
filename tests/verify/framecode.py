"""Test 20 (barcode v2, Prompt 9): the label barcode that the Roblox Studio scene draws.
Runs studio/framecode.py's self-test: 2000 noisy/blurred frames must decode exactly or be rejected
(never silently wrong), v1 frames must be rejected, and the vectors that SynthCode.lua encoded inside
Roblox Studio (studio/luau_vectors.json) must match the Python encoder bit for bit.
The v1 test (design 13.3 format) is kept as framecode_v1.py.

    python tests/verify/framecode.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "studio"))
import framecode  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(framecode.main())
