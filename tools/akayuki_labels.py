#!/usr/bin/env python3
"""
AKAYUKI label store (always-on design 3.1, 3.6 and 7.2; milestone M1): the one write path for blade labels.

Two files in data/blade_frames:
    labels.json          YOUR labels (the labeller writes it). Self-labelling never writes it again.
    labels_pseudo.json   labels the models made themselves ("pseudo"), with who made them and when,
                         plus a "stale" list: pseudo labels kept in the files but no longer trained on.

Rules:
  - write_pseudo() refuses a frame that you confirmed ("done"), that has a hand source (you,
    claude, ...), that comes from footage you didn't record (ext_* pro videos: design section 7),
    or that comes from / sits within 3 s of the held-out set (design 3.6). It never touches labels.json.
  - Every save takes data/blade_frames/labels.lock, so the labeller, self-labelling and the
    auto-labeller can't lose each other's work. Saves are atomic (temp file + rename).
  - save_hand() (labeller, auto-labeller) re-reads labels.json under the lock and keeps entries
    someone else added in the meantime.

    python tools/akayuki_labels.py status        counts per source, what's stale and why
    python tools/akayuki_labels.py mark-stale    mark old pseudo labels that break the rules as stale
                                                 (other people's videos, held-out session, near copies).
                                                 Nothing is deleted; labels.json is not changed.
This module never imports torch.
"""
import argparse
import contextlib
import datetime as dt
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402
import akayuki_heldout as H  # noqa: E402

MACHINE_SOURCES = ("pseudo", "auto", "consensus")   # everything else (you, claude, ...) is a hand source
LOCK_WAIT_S = 30.0         # wait this long for another save to finish
LOCK_STALE_S = 120.0       # a lock older than this was left by a crashed program (saves take ms)
OWN_FRAME_PREFIXES = ("live_", "self_session_", "self_raw_")   # frames from footage you recorded
OWN_VIDEO_PREFIXES = ("session_", "raw_")


def _dir(folder):
    return pathlib.Path(folder) if folder is not None else P.FRAMES


def hand_path(folder=None):
    return _dir(folder) / "labels.json"


def pseudo_path(folder=None):
    return _dir(folder) / "labels_pseudo.json"


def lock_path(folder=None):
    return _dir(folder) / "labels.lock"


class LockTimeout(RuntimeError):
    pass


@contextlib.contextmanager
def lock(folder=None, wait=LOCK_WAIT_S):
    """exclusive lock on the label files in `folder` (a lock file made with O_EXCL)"""
    f = lock_path(folder)
    f.parent.mkdir(parents=True, exist_ok=True)
    t_end = time.monotonic() + wait
    while True:
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as h:
                h.write(json.dumps({"pid": os.getpid(), "time": time.time()}))
            break
        except FileExistsError:
            try:
                if time.time() - f.stat().st_mtime > LOCK_STALE_S:
                    f.unlink()                    # left by a crash
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > t_end:
                raise LockTimeout(f"{f} is held by another program (labeller or self-labelling still saving?)")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            f.unlink()
        except FileNotFoundError:
            pass


def _read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except ValueError as e:
        raise RuntimeError(f"{path} is not valid JSON ({e}); fix or restore it before labelling more") from e


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _plain(v):
    """numpy numbers -> plain Python ones for JSON"""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        return v.item()
    return v


# ------------------------------------------------------------------------------ read
def read_hand(folder=None):
    """labels.json frames (yours, plus old pseudo / auto entries made before the store existed)"""
    return _read(hand_path(folder), {}).get("frames", {})


def read_pseudo(folder=None):
    """-> {"frames": {name: entry}, "stale": {name: reason}}"""
    d = _read(pseudo_path(folder), {})
    return {"frames": d.get("frames", {}), "stale": d.get("stale", {})}


def is_hand(entry):
    return bool(entry) and (bool(entry.get("done")) or "claude" in entry
                            or entry.get("source") not in (*MACHINE_SOURCES, None))


def read_all(folder=None):
    """every label, merged: labels.json, plus labels_pseudo.json for frames labels.json doesn't hold
    as yours. Pseudo entries listed as stale carry "stale": <reason>."""
    hand, ps = read_hand(folder), read_pseudo(folder)
    out = {k: dict(v) for k, v in hand.items()}
    for name, e in ps["frames"].items():
        cur = out.get(name)
        if cur is None or not is_hand(cur):     # a newer machine label: replaces an old pseudo / auto one
            out[name] = dict(e)
    for name, why in ps["stale"].items():
        if name in out and out[name].get("source") in ("pseudo", "consensus"):
            out[name]["stale"] = why
    return out


# --------------------------------------------------------------------------- rules
def footage_refusal(name):
    """None if a frame / video is from footage you recorded, else why not (design 7.2)"""
    p = pathlib.PurePath(str(name))
    stem = p.name
    if stem.startswith(OWN_FRAME_PREFIXES):
        return None
    if p.suffix.lower() in (".mp4", ".mkv") and stem.startswith(OWN_VIDEO_PREFIXES):
        return None
    if stem.startswith(("ext_", "self_ext_")):
        return "not your footage (other people's video)"
    return "not from your own recordings (allowlist: session_*, raw_*, live_* frames)"


class _Held:
    """held-out checks, loaded once: frozen list if there is one, else the held-out sessions"""

    def __init__(self):
        self.F = None
        try:
            self.F = H.Frozen()
        except H.HeldoutChanged:
            pass
        self.windows = self.F.windows if self.F else H._windows()
        self.stems = set(H.heldout_stems())

    def refusal(self, name):
        p = pathlib.PurePath(str(name))
        if H.is_heldout_path(name) if p.is_absolute() else False:
            return "held-out file"
        stem = p.name.split(".")[0]
        if any(s in stem for s in self.stems):
            return "from a held-out session's video"
        if H.session_key(p.name, self.windows).startswith("heldout:"):
            return "taken during a held-out session"
        if self.F is not None:
            if p.name in self.F.fr["_names"]:
                return "a frozen held-out frame"
            if self.F.near_heldout(p.name):
                return f"within {H.NEAR_S:g} s of a held-out frame (near copy)"
        return None


def refusal(name, hand=None, held=None, folder=None):
    """None if write_pseudo may write `name`, else the reason"""
    hand = read_hand(folder) if hand is None else hand
    if is_hand(hand.get(pathlib.PurePath(str(name)).name)):
        return "yours (confirmed or hand-labelled): never overwritten"
    why = footage_refusal(name)
    if why:
        return why
    return (held or _Held()).refusal(name)


# ----------------------------------------------------------------------------- write
def write_pseudo(entries, made_by=None, post=None, folder=None):
    """Add / replace self-made labels in labels_pseudo.json.
    entries: {frame name: {"suggest": [...], "suggest_own": ..., "video": stem, "t": s, ...}}
    -> (number written, {name: reason refused})"""
    refused = {}
    now = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    held = _Held()
    with lock(folder):
        hand = read_hand(folder)
        d = _read(pseudo_path(folder), {})
        frames, stale = d.setdefault("frames", {}), d.setdefault("stale", {})
        n = 0
        for name, e in entries.items():
            why = refusal(name, hand, held)
            if why:
                refused[name] = why
                continue
            frames[name] = _plain({"blades": [], "own": None, "done": False, "source": "pseudo",
                                   **e, "made_by": made_by, "made_at": now})
            stale.pop(name, None)                 # made again by the current model: fresh
            n += 1
        d["about"] = ("labels the models made themselves (pseudo labels; always-on design 3.1). "
                      "stale = kept but not trained on, with the reason. Your labels are in labels.json.")
        _write(pseudo_path(folder), d)
    if post and refused:
        post(f"  label store refused {len(refused)} frames (e.g. {next(iter(refused.values()))})")
    return n, refused


HAND_ABOUT = "enemy blades: [hilt_x, hilt_y, tip_x, tip_y] as fractions of the image; done = checked by you"


def save_hand(frames, path=None):
    """labels.json (or `path`), under the lock. Entries another program added since you read it are
    kept, and an entry that is yours on disk (confirmed or hand-labelled) is never replaced by one
    that isn't: a program holding an older copy (the auto-labeller runs for minutes) can't undo a
    label you confirmed meanwhile. -> the frames as saved"""
    path = pathlib.Path(path) if path is not None else hand_path()
    with lock(path.parent):
        on_disk = _read(path, {}).get("frames", {})
        merged = dict(frames)
        for k, v in on_disk.items():
            if k not in merged or (is_hand(v) and not is_hand(merged[k])):
                merged[k] = v
        _write(path, {"about": HAND_ABOUT, "frames": _plain(merged)})
        return merged


def update_hand(fn, folder=None):
    """read labels.json, fn(frames) changes it in place, write it back: all under the lock"""
    with lock(folder):
        frames = read_hand(folder)
        fn(frames)
        _write(hand_path(folder), {"about": HAND_ABOUT, "frames": _plain(frames)})
        return frames


def mark_stale(reasons, folder=None):
    """{name: reason}: these pseudo labels stay in their file but aren't trained on"""
    with lock(folder):
        d = _read(pseudo_path(folder), {})
        d.setdefault("frames", {})
        st = d.setdefault("stale", {})
        st.update(reasons)
        _write(pseudo_path(folder), d)


def stale_candidates(folder=None):
    """pseudo labels (either file) that break today's rules -> {name: reason}"""
    held = _Held()
    out = {}
    for name, e in read_all(folder).items():
        if e.get("source") not in ("pseudo", "consensus") or e.get("done"):
            continue
        why = footage_refusal(name) or held.refusal(name)
        if why:
            out[name] = why
    return out


def usable_pseudo(folder=None):
    """pseudo labels that may train: {name: entry}, stale ones and rule-breakers left out"""
    held = _Held()
    return {n: e for n, e in read_all(folder).items()
            if e.get("source") == "pseudo" and not e.get("done") and "stale" not in e
            and not footage_refusal(n) and not held.refusal(n)}


def status(post=print):
    from collections import Counter
    allf = read_all()
    c = Counter(("hand (yours or Claude's pre-labels)" if is_hand(e) else e.get("source") or "no source") for e in allf.values())
    ps = read_pseudo()
    post(f"labels.json: {len(read_hand())} entries; labels_pseudo.json: {len(ps['frames'])} pseudo, "
         f"{len(ps['stale'])} stale")
    post(f"By source: {dict(c)}")
    if ps["stale"]:
        post("Stale (kept, not trained on): " + ", ".join(f"{n} {r}" for r, n in Counter(ps["stale"].values()).most_common()))
    todo = {k: v for k, v in stale_candidates().items() if k not in ps["stale"]}
    if todo:
        post(f"{len(todo)} pseudo labels break the rules but aren't marked stale yet: "
             "python tools/akayuki_labels.py mark-stale")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "mark-stale"])
    a = ap.parse_args()
    if a.cmd == "mark-stale":
        cand = stale_candidates()
        mark_stale(cand)
        from collections import Counter
        print(f"Marked {len(cand)} pseudo labels stale (kept in their files, not trained on):")
        for r, n in Counter(cand.values()).most_common():
            print(f"  {n:4d}  {r}")
    else:
        status()


if __name__ == "__main__":
    main()
