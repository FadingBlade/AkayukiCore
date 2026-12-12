#!/usr/bin/env python3
"""
AKAYUKI frozen held-out set (always-on design, docs/always_on_design.md 4.1 and 3.6; milestone M0).

BladeNet's old split() recomputes its held-out frames from the current labels, so they move as labels
grow and scores from different days can't be compared. This freezes them once:

    data/heldout/frames_blade.json   the frozen BladeNet / RangeNet held-out frame names (suite 1 =
                                     split()'s val frames on the day of freezing), each with its
                                     session key and wall time, plus the session keys that were
                                     training at that time
    data/heldout/manifest.json       sha256 of every held-out file (session npz, mp4, times, .hud.npz,
                                     clash labels, frames_blade.json) and the held-out sessions'
                                     time windows

    python tools/akayuki_heldout.py freeze            write both (refuses if they exist: frozen ONCE)
    python tools/akayuki_heldout.py check             do the held-out files still match the manifest?
    python tools/akayuki_heldout.py status            suite version, frame counts, where new frames go
    python tools/akayuki_heldout.py record-new        hash held-out files that appeared after freezing
                                                      (e.g. clash labels made later); the frame list
                                                      and the suite version don't change

Hashes are sha256 because that is also Git LFS's object id: a clone without the video can still check
it against the LFS pointer.

Nothing here is used unless akayuki_bladenet.SPLIT_MODE = "frozen" (default "moving": old behaviour).
In frozen mode:
  - the held-out frames are exactly the frozen list (new labels never move them);
  - a NEW labelled frame goes to training or held-out by its SESSION, never by its position:
        session already training when frozen -> training
        new session -> 1 in HELDOUT_EVERY by a hash of its key -> "pending" (out of training; joins
        the scored set only when you grow the held-out set on purpose, which bumps suite_version)
  - frames from a held-out session (data/heldout/*) never train;
  - a training frame within NEAR_S seconds of a held-out or pending frame is left out (near copy);
  - evaluation refuses to run if a held-out file changed (require_intact()).
This module never imports torch.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

SUITE_VERSION = 1
HELDOUT_EVERY = 6          # 1 new session in 6 goes to the held-out side (split()'s share: 1 block in 6)
NEAR_S = 3.0               # training frames this close to a held-out frame are near copies: left out
VIDEO_EXT = (".mp4", ".mkv")


def manifest_path():
    return P.HELDOUT / "manifest.json"


def frames_path():
    return P.HELDOUT / "frames_blade.json"


def clash_dir():
    return P.DATA / "labels" / "clash"


class HeldoutChanged(RuntimeError):
    """a held-out file differs from data/heldout/manifest.json: scores wouldn't be comparable"""


# ----------------------------------------------------------------------------- hashes
def _lfs_oid(path):
    """the sha256 a Git LFS pointer names, or None if `path` is the real file"""
    if not P.is_lfs_pointer(path):
        return None
    m = re.search(r"oid sha256:([0-9a-f]{64})", path.read_text(encoding="utf-8", errors="replace"))
    return m.group(1) if m else None


TEXT_EXT = (".json", ".csv", ".txt", ".md")


def file_hash(path):
    """sha256 of the file's content (from its LFS pointer if the clone has only the pointer).
    Text files are hashed with CRLF read as LF: git on Windows (core.autocrlf=true) checks them out
    with CRLF, and the hash must be the same on every PC."""
    path = pathlib.Path(path)
    oid = _lfs_oid(path)
    if oid:
        return oid
    if path.suffix.lower() in TEXT_EXT:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path):
    return pathlib.Path(path).resolve().relative_to(P.ROOT.resolve()).as_posix()


# --------------------------------------------------------------------------- sessions
def heldout_stems():
    """session stems in data/heldout (session_20261126_011156, ...)"""
    if not P.HELDOUT.exists():
        return []
    return sorted({f.name.split(".")[0] for f in P.HELDOUT.iterdir()
                   if f.is_file() and f.name.startswith(("session_", "raw_"))})


def _stamp_wall(stamp):
    """YYYYmmdd_HHMMSS -> seconds on the PC's clock face. The stamps are local time; they are read
    as if UTC so the stored numbers are the same on every PC and time zone (only differences matter)."""
    try:
        return dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
    except ValueError:
        return None


def from_local_epoch(w):
    """a wall time from time.time() / strptime().timestamp() (local epoch) -> this module's clock"""
    return dt.datetime.fromtimestamp(w).replace(tzinfo=dt.timezone.utc).timestamp()


def _load_np(path):
    import numpy as np
    if not path.exists() or P.is_lfs_pointer(path):
        return None
    try:
        return np.load(path)
    except Exception:
        return None


def _session_clock(stamp, folder_npz, folder_times):
    """(wall at start, perf_counter at start, frame times) of a session, or None"""
    wall0 = _stamp_wall(stamp)
    npz = _load_np(folder_npz / f"session_{stamp}.npz")
    times = _load_np(folder_times / f"session_{stamp}.times.npy")
    if wall0 is None or npz is None or "tick_pc" not in npz.files:
        return None
    return wall0, float(npz["tick_pc"][0]), times


def session_window(stem):
    """(start, end) wall time of a held-out session, from its name and its tick clock"""
    stamp = stem.replace("session_", "").replace("raw_", "")[:15]
    wall0 = _stamp_wall(stamp)
    if wall0 is None:
        return None
    npz = _load_np(P.HELDOUT / f"{stem}.npz")
    times = _load_np(P.HELDOUT / f"{stem}.times.npy")
    span = None
    if npz is not None and "tick_pc" in npz.files and len(npz["tick_pc"]):
        span = float(npz["tick_pc"][-1] - npz["tick_pc"][0])
    elif times is not None and len(times):
        span = float(times[-1] - times[0])
    return (wall0, wall0 + span) if span is not None else None


_CLOCKS = {}


def frame_wall(name):
    """wall time (s) a labelled frame was taken, or None if its name doesn't say
    live_YYYYmmdd_HHMMSS_d.jpg               -> from the name
    self_session_YYYYmmdd_HHMMSS_<frame>.jpg -> session start + that video frame's time"""
    stem = pathlib.Path(name).stem
    m = re.fullmatch(r"live_(\d{8})_(\d{6})_(\d)", stem)
    if m:
        w = _stamp_wall(f"{m.group(1)}_{m.group(2)}")
        return None if w is None else w + int(m.group(3)) / 10
    m = re.fullmatch(r"self_session_(\d{8}_\d{6})_(\d+)", stem)
    if m:
        stamp, idx = m.group(1), int(m.group(2))
        if stamp not in _CLOCKS:
            clk = None
            for npz_dir, times_dir in ((P.HELDOUT, P.HELDOUT), (P.SESSIONS, P.VIDEO)):
                clk = _session_clock(stamp, npz_dir, times_dir)
                if clk is not None:
                    break
            _CLOCKS[stamp] = clk
        clk = _CLOCKS[stamp]
        if clk is None or clk[2] is None or idx >= len(clk[2]):
            return None
        wall0, pc0, times = clk
        return wall0 + float(times[idx]) - pc0
    return None


def session_key(name, windows=None):
    """which recording a labelled frame comes from. Frames of one key always land on the same
    side. live_ frames: by the hour (their name has no session id); frames inside a held-out
    session's time window: "heldout:<stem>"."""
    stem = pathlib.Path(name).stem
    windows = _windows() if windows is None else windows
    m = re.fullmatch(r"self_session_(\d{8}_\d{6})_\d+", stem)
    if m:
        s = f"session_{m.group(1)}"
        return f"heldout:{s}" if s in windows else s
    if stem.startswith("live_"):
        w = frame_wall(name)
        for s, win in windows.items():
            if w is not None and win and win[0] - 1 <= w <= win[1] + 1:
                return f"heldout:{s}"
        return stem[:16]                                  # live_YYYYmmdd_HH
    m = re.fullmatch(r"self_(ext_.+?)_\d+", stem)
    if m:
        return m.group(1)
    m = re.fullmatch(r"clip_(\d{8}_\d{6})_.*", stem)
    if m:
        return f"clip_{m.group(1)}"
    m = re.fullmatch(r"(rec\d+)_.*", stem)
    if m:
        return m.group(1)
    return re.sub(r"_\d+$", "", stem)


def is_own_footage(name):
    """False for frames from other people's videos (data/video/ext_*: design section 7)"""
    stem = pathlib.Path(name).stem
    return not (stem.startswith("ext_") or stem.startswith("self_ext_"))


def is_heldout_path(path):
    """True for anything inside data/heldout (resolved, so ../ tricks don't get past it)"""
    try:
        return pathlib.Path(path).resolve().is_relative_to(P.HELDOUT.resolve())
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------------ the files
def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest():
    return _read_json(manifest_path())


def load_frames():
    return _read_json(frames_path())


def _windows():
    """{held-out stem: (start, end)}: from the manifest when frozen, else from the files"""
    man = load_manifest()
    if man and "sessions" in man:
        return {s["stem"]: tuple(s["window"]) if s.get("window") else None for s in man["sessions"]}
    return {s: session_window(s) for s in heldout_stems()}


def tracked_files():
    """every file the manifest covers: all of data/heldout (but the manifest) + held-out clash labels"""
    out = []
    if P.HELDOUT.exists():
        out += [f for f in sorted(P.HELDOUT.iterdir())
                if f.is_file() and f.name != manifest_path().name and not f.name.endswith(".tmp")]
    for s in heldout_stems():
        f = clash_dir() / f"{s}.npz"
        if f.exists():
            out.append(f)
    return out


def _game_tags(stem):
    meta = _read_json(P.LEGACY_META) or {}
    m = meta.get("sessions", {}).get(stem, {})
    return m.get("game_version"), m.get("control_mode")


def freeze(force=False, post=print):
    """Freeze today's BladeNet held-out frames and hash every held-out file. Once only."""
    if (frames_path().exists() or manifest_path().exists()) and not force:
        raise SystemExit("The held-out set is already frozen (data/heldout/manifest.json). It is never "
                         "recomputed; growing it is a deliberate step that bumps suite_version.")
    import akayuki_bladenet as B                      # (imports torch: only needed to freeze)
    old_mode = B.SPLIT_MODE
    B.SPLIT_MODE = "moving"
    try:
        items = B.dataset()
        val, tr = B.split(items)
    finally:
        B.SPLIT_MODE = old_mode
    windows = {s: session_window(s) for s in heldout_stems()}
    frozen = []
    for p, *_ in val:
        frozen.append({"name": p.name, "key": session_key(p.name, windows), "wall": frame_wall(p.name),
                       "own": is_own_footage(p.name)})
    train_keys = sorted(k for k in {session_key(p.name, windows) for p, *_ in tr} if not k.startswith("heldout:"))
    _write_json(frames_path(), {
        "about": "Frozen BladeNet / RangeNet held-out frames (always-on design 4.1). Never recomputed. "
                 "own = from your own footage (False = other people's videos, ext_*). train_keys = "
                 "sessions that were training when frozen: their new frames go on training.",
        "suite_version": SUITE_VERSION,
        "frozen": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
        "from": "akayuki_bladenet.split(dataset()) val frames on that day (SPLIT_MODE moving)",
        "n_labelled_then": len(items),
        "frames": frozen,
        "train_keys": train_keys,
    })
    files = [{"path": _rel(f), "sha256": file_hash(f), "size": _real_size(f)} for f in tracked_files()]
    sessions = []
    for s, win in windows.items():
        gv, cm = _game_tags(s)
        sessions.append({"stem": s, "window": list(win) if win else None, "game_version": gv,
                         "control_mode": cm})
    _write_json(manifest_path(), {
        "about": "Held-out set manifest (always-on design 4.1): evaluation refuses to run if any of "
                 "these files changes. sha256 = Git LFS object id.",
        "suite_version": SUITE_VERSION,
        "created": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
        "sessions": sessions,
        "files": files,
        "history": [{"time": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "what": "frozen",
                     "frames": len(frozen)}],
    })
    post(f"Frozen {len(frozen)} held-out frames ({sum(f['own'] for f in frozen)} from your own footage), "
         f"{len(files)} files hashed, suite version {SUITE_VERSION}.")
    return frozen


def _real_size(f):
    if P.is_lfs_pointer(f):
        m = re.search(r"size (\d+)", f.read_text(encoding="utf-8", errors="replace"))
        return int(m.group(1)) if m else None
    return f.stat().st_size


def verify():
    """-> list of problems (empty = the held-out set is as frozen)"""
    man = load_manifest()
    if man is None:
        return ["no data/heldout/manifest.json: run  python tools/akayuki_heldout.py freeze"]
    probs = []
    listed = set()
    for e in man.get("files", []):
        f = P.ROOT / e["path"]
        listed.add(f.resolve())
        if not f.exists():
            probs.append(f"missing: {e['path']}")
        elif file_hash(f) != e["sha256"]:
            probs.append(f"changed: {e['path']}")
    for f in tracked_files():
        if f.resolve() not in listed:
            probs.append(f"new, not in the manifest: {_rel(f)} (python tools/akayuki_heldout.py record-new)")
    if load_frames() is None:
        probs.append("no data/heldout/frames_blade.json")
    return probs


def require_intact():
    """raise HeldoutChanged unless every held-out file matches the manifest"""
    probs = verify()
    if probs:
        raise HeldoutChanged("Held-out set changed, so scores wouldn't compare with earlier ones. "
                             "Evaluation refused:\n  " + "\n  ".join(probs))


def record_new(post=print):
    """hash held-out files that appeared after freezing (frame list and suite version unchanged)"""
    man = load_manifest()
    if man is None:
        raise SystemExit("not frozen yet")
    listed = {(P.ROOT / e["path"]).resolve() for e in man["files"]}
    new = [f for f in tracked_files() if f.resolve() not in listed]
    for f in new:
        man["files"].append({"path": _rel(f), "sha256": file_hash(f), "size": _real_size(f)})
    if new:
        man["history"].append({"time": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "what": "recorded new files",
                               "files": [_rel(f) for f in new]})
        _write_json(manifest_path(), man)
    post(f"{len(new)} new held-out file(s) recorded" + (": " + ", ".join(f.name for f in new) if new else ""))


# -------------------------------------------------------------------- frozen split
def frozen_names():
    fr = load_frames()
    return {f["name"] for f in fr["frames"]} if fr else set()


def side(name, fr=None, windows=None):
    """where a labelled frame belongs in frozen mode:
    "heldout" (frozen list), "train", "pending" (new held-out-side session, not scored yet) or
    "heldout_session" (taken during a held-out session: never trained on)"""
    fr = load_frames() if fr is None else fr
    if fr is None:
        raise HeldoutChanged("SPLIT_MODE is 'frozen' but data/heldout/frames_blade.json doesn't exist: "
                             "run  python tools/akayuki_heldout.py freeze")
    if name in fr.get("_names", ()) or name in {f["name"] for f in fr["frames"]}:
        return "heldout"
    key = session_key(name, windows)
    if key.startswith("heldout:"):
        return "heldout_session"
    if pathlib.Path(name).stem.startswith("clip_") or key in fr.get("_train_keys", fr["train_keys"]):
        return "train"                    # clip frames always train (split()'s rule)
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
    return "pending" if h % HELDOUT_EVERY == 0 else "train"


class Frozen:
    """the frozen list loaded once, for checking many names"""

    def __init__(self):
        fr = load_frames()
        if fr is None:
            side("", None)                # raises with the how-to
        fr["_names"] = {f["name"] for f in fr["frames"]}
        fr["_train_keys"] = set(fr["train_keys"])
        self.fr, self.windows = fr, _windows()
        self.walls = [f["wall"] for f in fr["frames"] if f.get("wall") is not None]

    def side(self, name):
        return side(name, self.fr, self.windows)

    def near_heldout(self, name, extra_walls=()):
        w = frame_wall(name)
        return w is not None and any(abs(w - v) < NEAR_S for v in (*self.walls, *extra_walls))

    def train_ok(self, name, extra_walls=()):
        return self.side(name) == "train" and not self.near_heldout(name, extra_walls)


def split_frozen(items):
    """split() for SPLIT_MODE = "frozen": -> (val, train), same item tuples, sorted by name"""
    F = Frozen()
    items = sorted(items, key=lambda it: it[0].name)
    val = [it for it in items if F.side(it[0].name) == "heldout"]
    pending = [frame_wall(it[0].name) for it in items if F.side(it[0].name) == "pending"]
    pending = [w for w in pending if w is not None]
    tr = [it for it in items if F.train_ok(it[0].name, pending)]
    return val, tr


def status(post=print):
    fr, man = load_frames(), load_manifest()
    if fr is None or man is None:
        post("Not frozen yet: python tools/akayuki_heldout.py freeze")
        return
    post(f"Suite version {man['suite_version']}, frozen {fr['frozen']}: {len(fr['frames'])} frames "
         f"({sum(f['own'] for f in fr['frames'])} own footage), {len(man['files'])} files hashed.")
    for s in man["sessions"]:
        post(f"  held-out session {s['stem']}: game {s['game_version']}, window "
             f"{s['window'] and dt.datetime.fromtimestamp(s['window'][0], dt.timezone.utc):%Y-%m-%d %H:%M} "
             f"+{s['window'] and round(s['window'][1] - s['window'][0])} s")
    probs = verify()
    post("Files: as frozen." if not probs else "Files CHANGED:\n  " + "\n  ".join(probs))
    try:
        import akayuki_bladenet as B
    except SystemExit:
        return
    F = Frozen()
    from collections import Counter
    c = Counter(F.side(p.name) for p, *_ in B.dataset())
    near = sum(1 for p, *_ in B.dataset() if F.side(p.name) == "train" and F.near_heldout(p.name))
    post(f"Your labelled frames now: {dict(c)}; {near} training frames left out as near copies "
         f"(within {NEAR_S:g} s of a held-out frame).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["freeze", "check", "status", "record-new"])
    ap.add_argument("--force", action="store_true", help="freeze again over an existing frozen set "
                    "(don't: scores before and after won't compare)")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(force=a.force)
    elif a.cmd == "check":
        probs = verify()
        print("Held-out set: as frozen." if not probs else "Held-out set CHANGED:\n  " + "\n  ".join(probs))
        sys.exit(1 if probs else 0)
    elif a.cmd == "record-new":
        record_new()
    else:
        status()


if __name__ == "__main__":
    main()
