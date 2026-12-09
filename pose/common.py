"""Shared definitions for the 'fighter' pose model (design 4.2, Prompt 3).

Keypoints, classes, folders, the held-out exclusions, and a few helpers used by
sample_frames.py, prelabel.py, build_dataset.py, train.py and export.py.
Runs on Python 3.13 (.venv-live) and 3.15 (.venv-lab).
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in (ROOT, ROOT / "tools"):   # tools/: the akayuki_*.py programs
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import akayuki_paths as P  # noqa: E402

# Ultralytics must never pip-install anything on its own (pinned envs) and must not send
# usage analytics. Both are set here, before any ultralytics import, and only for this process
# (your Ultralytics settings.json is left as it is).
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

POSE_DIR = ROOT / "pose"
DATA = P.DATA / "pose"                   # full set: frames/ + annotations, sample.json
WEIGHTS = ROOT / "weights"               # Ultralytics weights_dir (yolo26*-pose.pt downloads)
MODELS = P.MODELS

# 7 keypoints, design 4.2. "left" / "right" are the CHARACTER's own left and right hand
# (as for people in COCO), not the left / right side of the screen.
KPTS = ("head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip")
FLIP_IDX = (0, 1, 2, 4, 3, 5, 6)

# One box class per blade type, so the detector's class IS the 6-way blade-type classifier
# (design 0d / 0e). fighter_unknown = no blade visible / unarmed / can't tell.
# Every class 0-6 is a 'fighter'; run NMS class-agnostic so a fighter gets one box.
BLADE_TYPES = ("katana", "katana_dual", "katana_iai", "tachi", "tachi_onehand", "tanto")
CLASSES = tuple(f"fighter_{b}" for b in BLADE_TYPES) + ("fighter_unknown", "thrown_tanto", "landed_tanto")
FIGHTER_IDS = tuple(range(7))
TANTO_IDS = (7, 8)                       # boxes with only hilt + tip keypoints

# Held-out session (CLAUDE.md, gap report answer 6): never sample, pre-label or train on it.
HELDOUT_STAMPS = ("20261126_011156",)
HELDOUT_FRAME_PREFIXES = ("live_20261126_01", "self_session_20261126_011156")


def is_heldout(name):
    n = str(name)
    return any(s in n for s in HELDOUT_STAMPS) or any(pathlib.Path(n).name.startswith(p)
                                                     for p in HELDOUT_FRAME_PREFIXES)


def quiet_ultralytics():
    """No analytics events from this process; MLflow / Comet / ClearML logging off for this
    process only (settings.json is not rewritten). Call after importing ultralytics."""
    from ultralytics.utils import SETTINGS
    try:
        from ultralytics.utils import events
        events.events.enabled = False
    except Exception:
        pass
    for k in ("sync", "mlflow", "comet", "clearml", "dvc", "raytune", "wandb", "tensorboard"):
        if k in SETTINGS:
            dict.__setitem__(SETTINGS, k, False)     # in memory only, no save


def fp16_arg(on):
    """The FP16 switch for an Ultralytics predict/val/export call, as keyword arguments.
    Ultralytics 8.4.2xx replaced `half=True` with `quantize=16` (and warns on every call that
    passes `half`); older versions only know `half` and reject `quantize`. Same precision either
    way: on -> FP16, off -> FP32 (quantize=None)."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        new = "quantize" in DEFAULT_CFG_DICT
    except Exception:
        new = False
    if new:
        return {"quantize": 16 if on else None}
    return {"half": bool(on)}


def weight(name):
    p = WEIGHTS / name
    if not p.exists():
        sys.exit(f"{p} is missing. It comes from the Ultralytics v8.4.0 release assets "
                 f"(github.com/ultralytics/assets/releases/download/v8.4.0/{name}).")
    return p


def video_meta(video):
    """meta.json next to a raw clip (or {}); legacy session MP4s are game 1.4.2 (gap report 1)."""
    v = pathlib.Path(video)
    m = v.with_suffix(".meta.json")
    if m.exists():
        return json.loads(m.read_text(encoding="utf-8"))
    if v.name.startswith("session_"):
        # the 8 sessions in data/sessions are 1.4.2 (your answer, gap report 1); other legacy
        # videos are not known: add a <video>.meta.json with "game_version" to tag them
        if (P.SESSIONS / (v.stem + ".npz")).exists():
            return {"game_version": "1.4.2", "control_mode": "lock-on (1.4.2 default)",
                    "note": "legacy session video"}
        return {"game_version": "unknown", "note": "legacy session video, version not recorded"}
    return {}


def video_tags(meta):
    """Free tags used to balance the sample: meta['tags'] (add e.g. ["christmas", "day",
    "main arena"] to a clip's meta.json) plus the game version and control mode."""
    tags = list(meta.get("tags", []))
    if meta.get("game_version"):
        tags.append("v" + str(meta["game_version"]))
    if meta.get("control_mode"):
        tags.append("mode:" + str(meta["control_mode"]).split()[0])
    return tags


MENU_LOGO = P.TEMPLATES / "menu_logo.png"   # "AKAYUKI" logo of the M menu, 960-wide scale
MENU_NCC = 0.6
_menu_tmpl = None


def menu_open(rgb):
    """The game's menu (M) is open: its AKAYUKI logo is top-left. The bottom bar stays drawn
    behind the menu, so the bar check alone lets menu frames through (seen 1 Dec in the raw clip,
    with a desktop window over the menu). Template measured at 960 wide, text size 100%."""
    global _menu_tmpl
    import cv2
    if _menu_tmpl is None:
        _menu_tmpl = cv2.imread(str(MENU_LOGO), 0) if MENU_LOGO.exists() else False
    if _menu_tmpl is False:
        return False
    h, w = rgb.shape[:2]
    g = cv2.cvtColor(cv2.resize(rgb, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    H = g.shape[0]
    win = g[int(0.12 * H):int(0.36 * H), 0:int(0.42 * 960)]
    if win.shape[0] < _menu_tmpl.shape[0] or win.shape[1] < _menu_tmpl.shape[1]:
        return False
    return float(cv2.matchTemplate(win, _menu_tmpl, cv2.TM_CCOEFF_NORMED).max()) >= MENU_NCC


def is_gameplay(rgb):
    """Akayuki gameplay frame? The bottom 20-square bar (BladeNet's self-training check) is there,
    the menu isn't open, and the frame is neither a grey death screen nor a white flash."""
    import numpy as np
    from akayuki_bladenet import _hud_bar
    s = rgb[::8, ::8].astype(np.int16)
    grey = ((s.max(2) - s.min(2)) <= 12).mean()
    white = (s.min(2) >= 250).mean()
    return bool(_hud_bar(rgb) and grey < 0.85 and white < 0.5 and not menu_open(rgb))


def shapes_hash(shapes):
    import hashlib
    return hashlib.sha1(json.dumps(shapes, sort_keys=True).encode()).hexdigest()


def reviewed(json_path, state):
    """Has a labelling tool saved this .json since pre-labelling? (its time stamp or shapes
    changed, or it is marked checked: X-AnyLabeling's top-level "checked": true from
    Ctrl+Alt+K, or the image flag flags.checked). state = prelabel.json's entry for the frame
    (or None: not written by prelabel.py, so it's yours)."""
    if state is None:
        return True
    doc = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
    return (pathlib.Path(json_path).stat().st_mtime_ns != state.get("mtime_ns")
            or shapes_hash(doc.get("shapes", [])) != state.get("hash")
            or doc.get("checked") is True
            or bool((doc.get("flags") or {}).get("checked")))


def save_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)
