"""What the labeller needs from Prompt 3c (pose) and Prompt 4 (HUD), and the adapters that load it.

Everything is aligned to the rows of a recorder-v2 session's states.npz (one row per vision
reading, ~30/s, `t_ms` since the first reading). Two files per session folder, written by the
prompts that own them; until they exist the loaders raise WaitingFor with what is missing.

pose.npz  (Prompt 3c: run models/fighter_v1 on the session video at each states row)
    t_ms   int32  [N]        the states.npz row times (copied, used as a check)
    wh     int32  [2]        game-area width, height in pixels (meta.json capture.game_area)
    me     float32 [N, 7, 3] YOUR fighter: x, y in game-area pixels, confidence 0..1; NaN = not found
    opp    float32 [N, 7, 3] the opponent you are fighting (main enemy), same layout
           keypoint order: head, chest, hips, left_hand, right_hand, hilt, tip (pose/common.py KPTS;
           left/right = the character's own hands)

hud.npz   (Prompt 4: blood bar, poise bars, stagger flags, wound / death events)
    t_ms        int32   [N]   the states.npz row times
    blood       float32 [N]   your blood bar 0..1 (20 segments); NaN = not read
    own_poise   float32 [N]   0..1; NaN = not read
    opp_poise   float32 [N]   0..1; NaN = not read
    own_stagger uint8   [N]   1 = staggered
    opp_stagger uint8   [N]   1 = staggered
    ev_t_ms     int32   [E]   event times (ms, same clock)
    ev_kind     <U16    [E]   bleed_start | killed_outright | bled_out | clash (clash optional: when
                              hud.npz has none, the vision row's own `clash` column is used)

Recorder v2's own data (states.npz) gives the dashes (Shift key bit) and the clash fallback.
"""
import json
import pathlib

import numpy as np

from anticip.common import KPTS


class WaitingFor(RuntimeError):
    """An input another prompt produces is not there yet."""

    def __init__(self, prompt, what, how):
        self.prompt, self.what, self.how = prompt, what, how
        super().__init__(f"waiting for {prompt}: {what}. {how}")


# ----------------------------------------------------------------------------- states (recorder v2)
def load_states(session):
    """states.npz -> dict with t_ms, vis (float32), vis_cols, keys (bool [N, K]), key_names, meta"""
    session = pathlib.Path(session)
    z = np.load(session / "states.npz", allow_pickle=False)
    key_names = [str(k) for k in z["key_names"]]
    keys = np.unpackbits(z["keys"], axis=1)[:, :len(key_names)].astype(bool)
    vis_cols = [str(c) for c in z["vis_cols"]] if "vis_cols" in z.files else None
    meta_p = session / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return {"t_ms": z["t_ms"].astype(np.int64), "vis": z["vis"].astype(np.float32), "vis_cols": vis_cols,
            "keys": keys, "key_names": key_names, "meta": meta,
            "ev_t_ms": z["ev_t_ms"] if "ev_t_ms" in z.files else np.zeros(0, np.int32),
            "ev_kind": z["ev_kind"] if "ev_kind" in z.files else np.zeros(0, "<U16")}


def dashes_from_states(st):
    """bool [N]: Shift (dash) held at this reading"""
    if "shift" not in st["key_names"]:
        return np.zeros(len(st["t_ms"]), bool)
    return st["keys"][:, st["key_names"].index("shift")].copy()


def clashes_from_states(st):
    """event times (ms) of clashes from the vision row's `clash` column (rising edges)"""
    cols = st["vis_cols"] or []
    if "clash" not in cols:
        return np.zeros(0, np.int64)
    c = st["vis"][:, cols.index("clash")] > 0
    on = np.flatnonzero(c & ~np.r_[False, c[:-1]])
    return st["t_ms"][on]


# ----------------------------------------------------------------------------- pose (Prompt 3c)
def load_pose(session, n_rows=None):
    p = pathlib.Path(session) / "pose.npz"
    if not p.exists():
        raise WaitingFor("Prompt 3c", f"{p.name} in {pathlib.Path(session).name}",
                         "Train models/fighter_v1 (pose/train.py), then run pose_from_fighter_model() "
                         "over the session to write pose.npz.")
    z = np.load(p, allow_pickle=False)
    me, opp = z["me"].astype(np.float32), z["opp"].astype(np.float32)
    if me.shape[1:] != (len(KPTS), 3) or opp.shape != me.shape:
        raise ValueError(f"{p}: me/opp must be [N, {len(KPTS)}, 3], got {me.shape} / {opp.shape}")
    if n_rows is not None and len(me) != n_rows:
        raise ValueError(f"{p}: {len(me)} rows, states.npz has {n_rows}")
    return {"t_ms": z["t_ms"].astype(np.int64), "wh": z["wh"].astype(np.int64), "me": me, "opp": opp}


def pose_from_fighter_model(session, model_dir=None):
    """ADAPTER STUB (Prompt 3c). Writes <session>/pose.npz in the layout above.

    What it has to do once models/fighter_v1 exists:
      1. read states.npz t_ms + t0_pc and the session video's .times.npy (same perf_counter clock);
         for each states row pick the video frame nearest t0_pc + t_ms/1000
      2. run the fighter model (pose/export.py engine in .venv-live, or the .pt in .venv-lab)
      3. split the detections: YOUR fighter = the one the third-person camera centres on (lowest,
         nearest the screen's horizontal middle, stable from frame to frame); the opponent = the
         fighter nearest the vision row's main enemy blade (en_tip_x/en_tip_y) or its name tag
      4. keypoints below confidence 0.3 -> NaN; save me, opp, wh, t_ms
    """
    raise WaitingFor("Prompt 3c", "the fighter pose model (models/fighter_v1)",
                     "Finish the pose labels and run pose/train.py; then fill in this adapter.")


# ----------------------------------------------------------------------------- HUD (Prompt 4)
def load_hud(session, st=None):
    p = pathlib.Path(session) / "hud.npz"
    if not p.exists():
        raise WaitingFor("Prompt 4", f"{p.name} in {pathlib.Path(session).name}",
                         "Merge Prompt 4's HUD readers, then run hud_from_prompt4() over the session.")
    z = np.load(p, allow_pickle=False)
    hud = {k: z[k] for k in z.files}
    hud["ev_t_ms"] = hud["ev_t_ms"].astype(np.int64)
    hud["ev_kind"] = np.array([str(k) for k in hud["ev_kind"]])
    if st is not None and not (hud["ev_kind"] == "clash").any():   # clash fallback: the vision row
        ct = clashes_from_states(st)
        hud["ev_t_ms"] = np.r_[hud["ev_t_ms"], ct]
        hud["ev_kind"] = np.r_[hud["ev_kind"], np.full(len(ct), "clash")]
        o = np.argsort(hud["ev_t_ms"], kind="stable")
        hud["ev_t_ms"], hud["ev_kind"] = hud["ev_t_ms"][o], hud["ev_kind"][o]
    return hud


def hud_from_prompt4(session):
    """ADAPTER STUB (Prompt 4). Writes <session>/hud.npz in the layout above.

    What it has to do once Prompt 4's hud.py is merged:
      1. for each states row, read the blood bar, both poise bars and both stagger flags from the
         video frame at that time (same frame pick as pose_from_fighter_model)
      2. events: the blood reader's bleed_start (start of a drain; a faster drain = a second wound),
         and the death screen split into killed_outright (bar still high) / bled_out (bar empty)
      3. save the arrays + ev_t_ms / ev_kind; clash may be left out (states.npz has it)
    """
    raise WaitingFor("Prompt 4", "the HUD readers (hud.py: blood, poise, stagger, wound events)",
                     "Merge the Prompt 4 branch, then fill in this adapter with its reader calls.")


def save_npz(_file, **arrays):
    _file = pathlib.Path(_file)
    _file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_file, **arrays)
