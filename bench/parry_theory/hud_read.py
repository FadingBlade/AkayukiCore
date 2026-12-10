"""HUD rows + events for videos that have none yet -> <out>/<stem>.hud.npz / .hud_events.json (scratch)."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(r"C:\Users\korpf\Downloads\Akayuki AI")
sys.path.insert(0, str(ROOT / "tools"))
import hud as H  # noqa: E402

out_dir = pathlib.Path(sys.argv[1])
for v in sys.argv[2:]:
    v = pathlib.Path(v)
    dst = out_dir / (v.stem + ".hud.npz")
    if dst.exists():
        continue
    res = H.read_video(v, feed=True, save=False, post=lambda m: print(v.name, m, flush=True))
    np.savez_compressed(dst, rows=res["rows"])
    (out_dir / (v.stem + ".hud_events.json")).write_text(json.dumps(res["events"], default=str))
    print("done", v.name, len(res["rows"]), len(res["events"]), flush=True)
