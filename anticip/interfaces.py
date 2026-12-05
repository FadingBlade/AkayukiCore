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
def unpack_keys(packed, n_keys):
    """states.npz "keys" -> bool [N, n_keys]. The recorder packs with np.packbits' default (big-endian)
    bit order; reading it little-endian silently turns D into Shift (audit 2026-12-05, section 2).
    Uses akayuki_recorder.unpack_keys (one function for every reader) when that version is merged."""
    try:
        import akayuki_recorder as REC
        if hasattr(REC, "unpack_keys"):
            return REC.unpack_keys(packed, n_keys)
    except Exception:  # noqa: BLE001  (the recorder imports Windows-only bits lazily; never fail here)
        pass
    return np.unpackbits(np.asarray(packed, np.uint8), axis=1)[:, :n_keys].astype(bool)


def load_states(session):
    """states.npz -> dict with t_ms, vis (float32), vis_cols, keys (bool [N, K]), key_names, meta"""
    session = pathlib.Path(session)
    z = np.load(session / "states.npz", allow_pickle=False)
    key_names = [str(k) for k in z["key_names"]]
    keys = unpack_keys(z["keys"], len(key_names))
    vis_cols = [str(c) for c in z["vis_cols"]] if "vis_cols" in z.files else None
    meta_p = session / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return {"t_ms": z["t_ms"].astype(np.int64), "t0_pc": float(z["t0_pc"]) if "t0_pc" in z.files else None,
            "vis": z["vis"].astype(np.float32), "vis_cols": vis_cols,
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


def find_video(session, t0_pc, video_dir=None):
    """the coach's session video (.mp4 / .mkv) whose .times.npy (same perf_counter clock as states.npz t0_pc) covers t0_pc"""
    import akayuki_paths as P
    vdir = pathlib.Path(video_dir or P.VIDEO)
    best = None
    for tp in sorted(vdir.glob("*.times.npy")):
        t = np.load(tp, mmap_mode="r")
        if len(t) and float(t[0]) - 2 <= t0_pc <= float(t[-1]):
            stem = tp.name[:-len(".times.npy")]
            for ext in (".mp4", ".mkv"):
                vid = tp.with_name(stem + ext)
                if vid.exists() and (best is None or float(t[0]) > best[0]):
                    best = (float(t[0]), vid)
    return None if best is None else best[1]


def hud_from_prompt4(session, video=None, post=print, max_gap_s=0.1, save_next_to_video=True):
    """Prompt 4's HUD readers (tools/hud.py) over the session video -> <session>/hud.npz (layout above).

    Uses <video>.hud.npz / .hud_events.json when hud.py has already read the video (hud.py read <video>),
    else runs hud.read_video once (which saves them). Each states row takes the HUD row nearest in time
    (within max_gap_s, else NaN); events keep their own times (t_abs, the recorder's perf_counter clock)."""
    try:
        import hud as H                                  # tools/hud.py (Prompt 4)
    except ImportError:
        raise WaitingFor("Prompt 4", "tools/hud.py", "Merge the Prompt 4 branch (claude/prompt4-hud-63f669).") from None
    session = pathlib.Path(session)
    st = load_states(session)
    if st["t0_pc"] is None:
        raise ValueError(f"{session}: states.npz has no t0_pc, can't line it up with a video")
    video = pathlib.Path(video) if video else find_video(session, st["t0_pc"])
    if video is None:
        raise FileNotFoundError(f"{session}: no data/video/*.mp4 whose .times.npy covers this session "
                                f"(give it with --video)")
    rows_p = video.with_name(video.stem + ".hud.npz")
    ev_p = video.with_name(video.stem + ".hud_events.json")
    if rows_p.exists() and ev_p.exists():
        rows = np.load(rows_p)["rows"]
        events = json.loads(ev_p.read_text(encoding="utf-8"))["events"]
        post(f"  {session.name}: HUD read from {rows_p.name}")
    else:
        post(f"  {session.name}: reading the HUD of {video.name} (every frame, once)")
        res = H.read_video(video, post=post, save=save_next_to_video)
        rows, events = res["rows"], res["events"]
    if not len(rows):
        raise RuntimeError(f"{video.name}: hud.py returned no rows (mirrored or not game footage?)")
    times = H.video_times(video)
    hud_abs = float(times[0]) + rows["t"]                 # rows["t"] = s since the video's first frame
    st_abs = st["t0_pc"] + st["t_ms"] / 1000.0
    j = np.clip(np.searchsorted(hud_abs, st_abs), 1, len(hud_abs) - 1)
    j = np.where(np.abs(hud_abs[j - 1] - st_abs) <= np.abs(hud_abs[j] - st_abs), j - 1, j)
    ok = (np.abs(hud_abs[j] - st_abs) <= max_gap_s) & (rows["game"][j] > 0)
    r = rows[j]
    f = lambda v, bad: np.where(ok & (v != bad) & np.isfinite(v.astype(np.float64)), v, np.nan).astype(np.float32)
    blood = f(r["blood"].astype(np.float32), -1) / 20.0
    ev = [(int(round((e["t_abs"] - st["t0_pc"]) * 1000)), e["kind"]) for e in events
          if e.get("kind") in ("bleed_start", "killed_outright", "bled_out") and e.get("side", "taken") == "taken"
          and "t_abs" in e]
    n = len(st["t_ms"])
    ev = [e for e in ev if -1000 <= e[0] <= int(st["t_ms"][-1]) + 1000]
    save_npz(session / "hud.npz", t_ms=st["t_ms"].astype(np.int32), blood=blood,
             own_poise=f(r["poise"], np.nan), opp_poise=f(r["poise_opp"], np.nan),
             own_stagger=np.where(ok, r["staggered"], 0).astype(np.uint8),
             opp_stagger=np.where(ok, r["opp_staggered"], 0).astype(np.uint8),
             ev_t_ms=np.array([e[0] for e in ev], np.int32), ev_kind=np.array([e[1] for e in ev], "<U16"),
             video=np.array(video.name))
    post(f"  {session.name}: hud.npz, {int(ok.sum())}/{n} rows read, events "
         f"{ {k: sum(e[1] == k for e in ev) for k in ('bleed_start', 'killed_outright', 'bled_out')} }")
    return session / "hud.npz"


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="write the Prompt 4 HUD file (hud.npz) for recorder-v2 sessions")
    ap.add_argument("what", choices=["hud"])
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--video", help="the session video (default: found by its .times.npy)")
    ap.add_argument("--no-save", action="store_true", help="don't leave hud.py's .hud.npz / .hud_events.json next to the video")
    a = ap.parse_args(argv)
    for s in a.sessions:
        hud_from_prompt4(s, a.video, save_next_to_video=not a.no_save)


def save_npz(_file, **arrays):
    _file = pathlib.Path(_file)
    _file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_file, **arrays)


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
    main()
