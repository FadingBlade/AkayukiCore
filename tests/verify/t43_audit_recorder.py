#!/usr/bin/env python3
"""Test 43 (code audit 11 Dec 2026, reports/code_audit_20261211.md): recorder, labels and session data.

R1  autolabel never overwrites self-training ("pseudo") entries, Claude's pre-labels or anything else that
    isn't its own earlier guess.
R2  meta.json keeps the measured reading rate and the game-area size when the coach adds capture info.
R3  states.npz and meta.json are written through a temporary file: a crash mid-write leaves no half file.
R4  clips (and hard frames) the writer dropped are not counted as written.
R5  the recorder profile records chat bubbles (CLAUDE.md fixed setting) and reccheck flags a missing one.
R7  a model pack whose manifest points outside its folder is refused.
R8  reread: ticks after the last frame keep their live readings even when the video looks complete.
R9  reread's temporary file can't be taken for a session (session_*.npz).
R10 reccheck reports a broken hard-frame .json instead of crashing.
T1  every session gets a game-version / control-mode tag (legacy_meta.json), not only recorder-v2 ones.
Temporary folders only; no GPU, no game.
"""
import json
import os
import pathlib
import sys
import tempfile
import fnmatch

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import akayuki_recorder as R  # noqa: E402
import akayuki_vision as V  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def section(name, fn):
    global fails
    try:
        fn()
    except Exception as e:  # noqa: BLE001  (a crash in one section is that section's failure)
        fails += 1
        print(f"FAIL {name} crashed: {type(e).__name__}: {e}")


def short_recording(folder, n=40, extra=None):
    meta = R.session_meta(control_mode="free", game_version="test")
    rec = R.Recorder(folder, meta, keys=False, mouse=False, hard=False)
    vi = V.VI
    rng = np.random.default_rng(3)
    for k in range(n):
        arr = rng.integers(0, 60, (720, 1280, 4), dtype=np.uint8)
        row = np.zeros(len(V.VIS_COLS), np.float32)
        row[vi["en_seen"]] = 1
        if 5 <= k < 15:
            row[vi["en_turn_peak"]] = 8.0
        x = 500 + 10 * k
        en = {"id": 1, "hilt": (x / 1280, 300 / 720), "tip": (x / 1280, 380 / 720)}
        rec.on_reading(k / 30, arr, None, row, {"enemy": en, "enemies": [en], "names": [], "dead": False})
    return rec, rec.close(extra)


def r2():
    with tempfile.TemporaryDirectory() as td:
        rec, _ = short_recording(pathlib.Path(td) / "s",
                                 extra={"capture": {"vision_hz_target": 30, "backend": "dxcam", "grab_fps": 60.0}})
        cap = json.loads((pathlib.Path(td) / "s" / "meta.json").read_text())["capture"]
        check("R2 meta capture keeps the measured reading rate", cap.get("vision_hz_measured") is not None, str(cap))
        check("R2 meta capture keeps the game-area size", "game_area" in cap, str(cap))
        check("R2 meta capture also has the coach's backend / grab fps", cap.get("backend") == "dxcam"
              and cap.get("grab_fps") == 60.0, str(cap))


def r3():
    with tempfile.TemporaryDirectory() as td:
        folder = pathlib.Path(td) / "s"
        real = R.np.savez_compressed

        def broken(f, **k):
            (open(f, "wb") if isinstance(f, (str, os.PathLike)) else f).write(b"PK\x03\x04half")
            raise OSError("disk full")
        R.np.savez_compressed = broken
        try:
            try:
                short_recording(folder)
            except OSError:
                pass
        finally:
            R.np.savez_compressed = real
        check("R3 a failed states.npz write leaves no half states.npz", not (folder / "states.npz").exists(),
              str(sorted(p.name for p in folder.iterdir())) if folder.exists() else "")
    src = (ROOT / "tools" / "akayuki_recorder.py").read_text(encoding="utf-8")
    close = src.split("    def close(self, extra=None):", 1)[1].split("\ndef ", 1)[0]
    check("R3 meta.json is written through a temporary file", 'write_text(json.dumps(m' not in close)


def r4():
    w = R._Writer()                                   # not started: the queue only fills
    ok = [w.put(lambda: None) for _ in range(70)]
    check("R4 put() says whether the job was queued", ok[:65] == [True] * 65 and ok[65:] == [False] * 5, str(ok[60:]))
    cm = R.ClipMaker("/nonexistent", w, V.VI)
    cm.cur = {"frames": [(0, None, (0, 0, 10, 10), 0.0)], "start": 0.0}
    cm._finish("test")
    check("R4 a dropped clip isn't counted", cm.n_clips == 0 and cm.n_frames == 0, f"n_clips {cm.n_clips}")
    hf = R.HardFrames("/nonexistent", w)
    hf.feed(0, 1.0, np.zeros((4, 4, 4), np.uint8), {"enemies": [{"hilt": (0, 0), "tip": (1, 1),
                                                                   "conf": float(np.mean(R.HARD_BAND))}]})
    check("R4 a dropped hard frame isn't counted", hf.n == 0, f"n {hf.n}")


def r5():
    pr = R.load_profile()
    check("R5 the recorder profile records chat bubbles", "chat_bubbles" in pr.get("settings", {}), str(pr.get("settings")))
    import akayuki_reccheck as RC
    check("R5 reccheck knows the required settings", {"text_size", "aim_dot", "tanto_outline", "chat_bubbles",
                                                       "invert_look", "invert_swing"} <= set(getattr(RC, "REQUIRED_SETTINGS", ())))


def r7():
    import akayuki_models as M
    with tempfile.TemporaryDirectory() as td:
        pk = pathlib.Path(td) / "evil"
        pk.mkdir()
        (pathlib.Path(td) / "model.pt").write_bytes(b"x" * 2000)
        (pk / "model.json").write_text(json.dumps({"id": "evil", "name": "Evil", "version": "1",
                                                   "files": {"coach": "../model.pt"}}))
        p = M.load_pack(pk / "model.json")
        check("R7 a manifest pointing outside its pack is refused", not p.usable and any("outside" in x for x in p.problems),
              str(p.problems))


def r8():
    import akayuki_reread as RR

    class Cap:
        def __init__(self, n):
            self.n, self.i = n, 0

        def read(self):
            self.i += 1
            return (self.i <= self.n), np.zeros((8, 8, 3), np.uint8)

    class Reader:
        def read(self, *_a, **_k):
            return {}

    class Tr:
        def feed(self, *_):
            pass

        def snapshot(self):
            return np.ones(V.VIS_DIM, np.float32)
    old = (RR.VR.open_video, RR.VR.safe_frames, RR.V.FrameReader, RR.V.Tracker)
    RR.VR.open_video = lambda v, post=None: Cap(5)
    RR.VR.safe_frames = lambda v: None                # the index says "complete"
    RR.V.FrameReader, RR.V.Tracker = Reader, Tr
    try:
        times = np.arange(8) * 0.1                    # 8 times but the file only holds 5 frames
        ticks = np.arange(1, 9) * 0.1                 # ticks after the 5th frame (t = 0.4)
        _, covered = RR.reread_rows("x.mp4", times, ticks, post=lambda *a: None)
    finally:
        RR.VR.open_video, RR.VR.safe_frames, RR.V.FrameReader, RR.V.Tracker = old
    check("R8 ticks after the last frame are not covered by the re-read", covered == 4, f"covered {covered} of 8")


def r9():
    src = (ROOT / "tools" / "akayuki_reread.py").read_text(encoding="utf-8")
    tmp = src.split("tmp = ", 1)[1].split("\n", 1)[0]
    name = tmp.replace('npz.with_name(f"', "").split('"')[0].replace("{npz.name}", "session_20261209_180429.npz") \
        .replace("{npz.stem}", "session_20261209_180429")
    if "with_suffix" in tmp:
        name = "session_20261209_180429.tmp.npz"
    check("R9 the re-read's temporary file doesn't match session_*.npz", not fnmatch.fnmatch(name, "session_*.npz"), name)


def r10():
    import akayuki_reccheck as RC
    with tempfile.TemporaryDirectory() as td:
        rec, _ = short_recording(pathlib.Path(td) / "s")
        h = pathlib.Path(td) / "s" / "hard_frames"
        h.mkdir(exist_ok=True)
        import cv2
        cv2.imwrite(str(h / "hard_0000001.jpg"), np.zeros((10, 10, 3), np.uint8))
        (h / "hard_0000001.json").write_text('{"size": [10, ')
        try:
            res = RC.check(pathlib.Path(td) / "s", verbose=False)
            check("R10 a broken hard-frame .json is a FAIL line, not a crash", any("hard_0000001" in f for f in res["fail"]),
                  str(res["fail"]))
        except Exception as e:
            check("R10 a broken hard-frame .json is a FAIL line, not a crash", False, f"{type(e).__name__}: {e}")


def r1():
    import akayuki_autolabel as AL
    with tempfile.TemporaryDirectory() as td:
        fr = pathlib.Path(td)
        from PIL import Image
        for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"):
            Image.new("RGB", (64, 36)).save(fr / n)
        labels = {"a.jpg": {"blades": [[0, 0, 1, 1]], "done": False, "source": "pseudo", "own": None,
                            "suggest": [[0, 0, 1, 1]], "suggest_own": None},
                  "b.jpg": {"blades": [], "done": False, "own": None, "claude": {"blades": [[0.1, 0.1, 0.2, 0.2]]}},
                  "c.jpg": {"blades": [[0.5, 0.5, 0.6, 0.6]], "done": True, "source": "you", "own": None},
                  "d.jpg": {"blades": [], "done": False, "source": "auto", "own": None, "claude": {"blades": []}}}
        before = json.loads(json.dumps(labels))
        saved = {}
        old = (AL.B.load_labels, AL.B.save_labels, AL.B.FRAMES, AL.V.FrameReader, AL.label_frame)

        class Reader:
            def read(self, rgb):
                return {"death": 0.0}
        AL.B.load_labels = lambda: labels
        AL.B.save_labels = lambda L: saved.update(L)
        AL.B.FRAMES = fr
        AL.V.FrameReader = Reader
        AL.label_frame = lambda rgb, reader, res: ([[0.9, 0.9, 0.95, 0.95]], None, None)
        try:
            AL.run()
        finally:
            AL.B.load_labels, AL.B.save_labels, AL.B.FRAMES, AL.V.FrameReader, AL.label_frame = old
        check("R1 self-training (pseudo) entry kept", saved["a.jpg"] == before["a.jpg"], str(saved["a.jpg"]))
        check("R1 Claude's pre-label kept", saved["b.jpg"] == before["b.jpg"], str(saved["b.jpg"]))
        check("R1 your own label kept", saved["c.jpg"] == before["c.jpg"])
        check("R1 its own old guess is refreshed (other keys kept)", saved["d.jpg"]["blades"] == [[0.9, 0.9, 0.95, 0.95]]
              and "claude" in saved["d.jpg"], str(saved["d.jpg"]))
        check("R1 a new frame gets a guess", saved.get("e.jpg", {}).get("source") == "auto")


def t1():
    with tempfile.TemporaryDirectory() as td:
        meta = pathlib.Path(td) / "legacy_meta.json"
        meta.write_text(json.dumps({"about": "x", "sessions": {"session_old": {"game_version": "1.4.2"}}}))
        R.tag_legacy_session("session_20261211_200000", control_mode="free", game_version=None, path=meta,
                             source="coach")
        d = json.loads(meta.read_text())
        e = d["sessions"].get("session_20261211_200000", {})
        check("T1 a coach session is tagged with game version and control mode",
              e.get("game_version") == R.load_profile().get("game_version") and e.get("control_mode") == "free", str(e))
        check("T1 the tag records the fixed settings", "settings" in e and "text_size" in (e["settings"] or {}))
        check("T1 earlier tags are kept", d["sessions"]["session_old"] == {"game_version": "1.4.2"})
        R.tag_legacy_session("session_20261211_210000", control_mode=None, game_version=None, path=meta, source="coach")
        e2 = json.loads(meta.read_text())["sessions"]["session_20261211_210000"]
        check("T1 an unknown control mode is written as unknown, not guessed", e2.get("control_mode") in (None, "unknown")
              and "control_mode_note" in e2, str(e2))
    a = (ROOT / "akayuki.py").read_text(encoding="utf-8")
    check("T1 the launcher's coach card has a control-mode choice", '"--control-mode"' in a)
    agent = (ROOT / "tools" / "akayuki_agent.py").read_text(encoding="utf-8")
    check("T1 the bot tags its sessions too", "tag_legacy_session" in agent)
    coach = (ROOT / "tools" / "akayuki_coach.py").read_text(encoding="utf-8")
    check("T1 the coach tags sessions recorded without --rec-v2", "tag_legacy_session" in coach)


for name, fn in (("R1", r1), ("R2", r2), ("R3", r3), ("R4", r4), ("R5", r5), ("R7", r7), ("R8", r8), ("R9", r9),
                 ("R10", r10), ("T1", t1)):
    section(name, fn)

print(f"\nt43 recorder and data: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
