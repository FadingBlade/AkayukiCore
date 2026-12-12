"""Test 49: the label store (tools/akayuki_labels.py; always-on design 3.1, 3.6, 7.2; milestone M1).

    .venv-live\\Scripts\\python tests\\verify\\t49_label_store.py
    .venv-lab\\Scripts\\python  tests\\verify\\t49_label_store.py

No game, no GPU, nothing written in the real data/ folder: labels.json is COPIED into a temporary
folder (if this clone has it) and every write goes there. Needs numpy, torch, Pillow, OpenCV
(akayuki_bladenet imports them). Checks:
  1. a self-labelling run (BladeNet, video reader and vision stubbed) writes only labels_pseudo.json:
     labels.json stays byte-identical, so every one of your entries does too;
  2. write_pseudo refuses your frames, Claude's pre-labels, other people's videos (ext_*), held-out
     files and sessions, frozen held-out frames and near copies; self-labelling skips ext_* videos;
  3. a labeller save while self-labelling writes loses nothing (lock + merge); a crashed program's
     lock is taken over; the auto-labeller doesn't touch frames self-labelling made;
  4. pseudo_dataset() reads both files and skips stale labels;
  5. on the real labels: the self_ext_* pseudo labels (pro videos) and held-out near copies are
     marked stale, your entries never, and dataset() is unchanged.
"""
import json
import pathlib
import shutil
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import akayuki_paths as P  # noqa: E402
import akayuki_bladenet as B  # noqa: E402
import akayuki_heldout as H  # noqa: E402
import akayuki_labels as L  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


REAL_LABELS = ROOT / "data" / "blade_frames" / "labels.json"
REAL = REAL_LABELS.exists() and not P.is_lfs_pointer(REAL_LABELS)
SAVED = {k: getattr(P, k) for k in ("ROOT", "DATA", "HELDOUT", "SESSIONS", "VIDEO", "FRAMES", "LEGACY_META")}
SAVED_B = (B.FRAMES, B.LABELS)


def use_frames(folder):
    P.FRAMES = B.FRAMES = folder
    B.LABELS = folder / "labels.json"


def restore():
    for k, v in SAVED.items():
        setattr(P, k, v)
    B.FRAMES, B.LABELS = SAVED_B
    H._CLOCKS.clear()


def colour_frame():
    """a colourful frame (the in-game check skips grey death / impact screens)"""
    a = np.zeros((52, 96, 3), np.uint8)
    a[..., 0], a[..., 1], a[..., 2] = 200, np.arange(96, dtype=np.uint8)[None, :] * 2, 30
    return a


def jpg(path):
    Image.fromarray(colour_frame()).save(path)


with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    P.ROOT, P.DATA = td, td / "data"
    P.HELDOUT, P.SESSIONS, P.VIDEO = P.DATA / "heldout", P.DATA / "sessions", P.DATA / "video"
    P.LEGACY_META = P.SESSIONS / "legacy_meta.json"
    fr = P.DATA / "blade_frames"
    for d in (P.HELDOUT, P.SESSIONS, P.VIDEO, fr):
        d.mkdir(parents=True)
    use_frames(fr)
    H._CLOCKS.clear()
    HS = "20300102_100000"                                  # a held-out session, 600 s
    np.savez(P.HELDOUT / f"session_{HS}.npz", tick_pc=np.arange(100.0, 700.25, 0.25))
    np.save(P.HELDOUT / f"session_{HS}.times.npy", np.arange(100.0, 700.0, 0.04))
    HT = H._stamp_wall(HS)
    FROZEN = "live_20300101_200000_0.jpg"
    (P.HELDOUT / "frames_blade.json").write_text(json.dumps({
        "suite_version": 1, "frozen": "test", "train_keys": [],
        "frames": [{"name": FROZEN, "key": "live_20300101_20", "wall": H.frame_wall(FROZEN), "own": True}]}))

    base = json.loads(REAL_LABELS.read_text(encoding="utf-8"))["frames"] if REAL else {}
    base = dict(base)
    base.update({
        "live_20300101_210000_0.jpg": {"blades": [[0.1, 0.1, 0.2, 0.2]], "done": True, "source": "you"},
        "live_20300101_210010_0.jpg": {"blades": [], "done": False, "claude": {"blades": []}},
    })
    B.save_labels(base)
    hand_bytes = B.LABELS.read_bytes()
    n_you = sum(1 for e in base.values() if L.is_hand(e))

    # 1. self-labelling run, stubbed
    class Det:
        net, thr = None, 0.5
    blade = {"hilt": (0.40, 0.50), "tip": (0.50, 0.52), "conf": 0.95}

    class Reader:
        def read(self, a):
            return {"death": 0.0}

    class Cap:
        def __init__(self, n=40):
            self.n, self.i = n, 0

        def get(self, prop):
            return 10.0

        def read(self):
            if self.i >= self.n:
                return False, None
            self.i += 1
            return True, colour_frame()
    import akayuki_vision as V
    old = (B.load_detector, B.predict_all, B._hud_bar, B.VR.open_video, V.FrameReader, B.NET_PATH)
    opened = []
    B.load_detector = lambda require_good=True: Det()
    B.predict_all = lambda net, x, thr: [([dict(blade)], None)]
    B._hud_bar = lambda a: True
    B.VR.open_video = lambda vp, post=None: (opened.append(pathlib.Path(vp).name), Cap())[1]
    V.FrameReader = Reader
    B.NET_PATH = td / "no_model.pt"
    for n in ("live_20300101_210000_0.jpg", "live_20300101_210010_0.jpg", "live_20300101_220000_0.jpg",
              "live_20300102_100100_0.jpg", "live_20300101_200001_0.jpg"):
        jpg(fr / n)
    vids = [P.VIDEO / "session_20300103_120000.mp4", P.VIDEO / "ext_pro_yt9_360p.mp4"]
    try:
        added = B.selftrain(videos=vids, post=lambda *a: None)
    finally:
        B.load_detector, B.predict_all, B._hud_bar, B.VR.open_video, V.FrameReader, B.NET_PATH = old
    check(B.LABELS.read_bytes() == hand_bytes,
          f"self-labelling leaves labels.json byte-identical ({n_you} entries of yours"
          + (", from the real labels.json)" if REAL else "; real labels.json not in this clone)"))
    ps = L.read_pseudo(fr)["frames"]
    check(opened == ["session_20300103_120000.mp4"], f"self-labelling skips other people's videos (opened {opened})")
    check(added == len(ps) and any(n.startswith("self_session_20300103") for n in ps)
          and "live_20300101_220000_0.jpg" in ps, f"its labels go to labels_pseudo.json ({len(ps)})")
    check(not {"live_20300101_210000_0.jpg", "live_20300101_210010_0.jpg", "live_20300102_100100_0.jpg",
               "live_20300101_200001_0.jpg"} & set(ps),
          "...but not your frame, Claude's pre-label, a held-out-session frame or a near copy")
    e = next(v for k, v in ps.items() if k.startswith("self_session"))
    check(e["source"] == "pseudo" and e.get("made_at") and e.get("video") == "session_20300103_120000"
          and "t" in e and "made_by" in e, "pseudo entries record made_by, made_at, video and t")

    # 2. refusals
    n, ref = L.write_pseudo({
        "live_20300101_210000_0.jpg": {"suggest": []},              # yours
        "live_20300101_210010_0.jpg": {"suggest": []},              # Claude's pre-label
        "self_ext_pro_yt9_360p_000100.jpg": {"suggest": []},        # pro video
        "ext_frame.jpg": {"suggest": []},
        f"self_session_{HS}_000100.jpg": {"suggest": []},           # held-out session video
        "live_20300102_100100_0.jpg": {"suggest": []},              # during the held-out session
        FROZEN: {"suggest": []},                                    # frozen held-out frame
        "live_20300101_200002_0.jpg": {"suggest": []},              # 2 s from it
        str(P.HELDOUT / "x.jpg"): {"suggest": []},                  # a held-out path
        "random_name.jpg": {"suggest": []},                         # not on the allowlist
        "live_20300101_230000_0.jpg": {"suggest": [[0.1, 0.1, 0.3, 0.3]]},   # fine
    }, folder=fr)
    check(n == 1 and len(ref) == 10, f"write_pseudo refuses 10 of 11 and writes the one allowed ({n}, {len(ref)})")
    print("     reasons:", sorted(set(ref.values())))
    check(B.LABELS.read_bytes() == hand_bytes, "write_pseudo never touches labels.json")

    # 3. concurrency: labeller saves while self-labelling writes
    stop = []

    def writer():
        k = 0
        while not stop:
            L.write_pseudo({f"live_20300104_{k // 60:02d}{k % 60:02d}00_0.jpg": {"suggest": []}}, folder=fr)
            k += 1
        stop.append(k)
    t = threading.Thread(target=writer)
    t.start()
    mine = B.load_labels()
    k = 0
    while k < 40 or len(L.read_pseudo(fr)["frames"]) < 25:   # interleave: both sides write many times
        mine[f"live_20300105_12{k // 60:02d}{k % 60:02d}_0.jpg"] = {"blades": [], "done": True, "source": "you"}
        B.save_labels(mine)
        k += 1
    n_mine = k
    stop.append(True)
    t.join()
    n_w = stop[-1]
    hand_now, ps_now = L.read_hand(fr), L.read_pseudo(fr)["frames"]
    check(all(f"live_20300105_12{k // 60:02d}{k % 60:02d}_0.jpg" in hand_now for k in range(n_mine))
          and sum(1 for k in ps_now if k.startswith("live_20300104")) == n_w,
          f"labeller saves during write_pseudo lose nothing ({n_mine} saves of yours, {n_w} pseudo writes)")
    a = B.load_labels()                      # program A reads ...
    b = B.load_labels()
    b["live_20300106_120000_0.jpg"] = {"blades": [], "done": True, "source": "you"}
    B.save_labels(b)                         # ... B adds a frame and saves ...
    a["live_20300106_130000_0.jpg"] = {"blades": [], "done": True, "source": "you"}
    B.save_labels(a)                         # ... A saves its older copy: B's frame is kept
    h = L.read_hand(fr)
    check("live_20300106_120000_0.jpg" in h and "live_20300106_130000_0.jpg" in h,
          "a save from an older copy keeps frames another program added")
    # the auto-labeller holds an old copy for minutes; you confirm a frame meanwhile; its save
    # must not undo your label (PR 12 review)
    Y = "live_20300106_140000_0.jpg"
    B.save_labels({**B.load_labels(), Y: {"blades": [[0.2, 0.2, 0.3, 0.3]], "done": False, "source": "auto"}})
    auto_copy = B.load_labels()                                         # 1. auto-labeller reads
    lab = B.load_labels()
    lab[Y] = {"blades": [[0.4, 0.4, 0.5, 0.5]], "done": True, "source": "you"}
    B.save_labels(lab)                                                  # 2. you confirm Y
    auto_copy[Y] = {"blades": [[0.25, 0.2, 0.3, 0.3]], "done": False, "source": "auto"}
    B.save_labels(auto_copy)                                            # 3. its old copy is saved
    y = L.read_hand(fr)[Y]
    check(y.get("done") and y.get("source") == "you" and y["blades"] == [[0.4, 0.4, 0.5, 0.5]],
          "an older copy saved later can't undo a label you confirmed meanwhile")
    lab = B.load_labels()
    lab[Y] = {**lab[Y], "blades": [[0.41, 0.4, 0.5, 0.5]]}
    B.save_labels(lab)
    check(L.read_hand(fr)[Y]["blades"] == [[0.41, 0.4, 0.5, 0.5]], "...while your own edits to it still save")
    lk = L.lock_path(fr)
    lk.write_text("{}")
    t0 = time.monotonic()
    try:
        with L.lock(fr, wait=0.3):
            pass
        check(False, "a held lock makes the next save wait")
    except L.LockTimeout:
        check(time.monotonic() - t0 >= 0.25, "a held lock makes the next save wait (and then says so)")
    import os
    os.utime(lk, (time.time() - L.LOCK_STALE_S - 5,) * 2)
    with L.lock(fr, wait=0.3):
        pass
    check(not lk.exists(), "a crashed program's old lock is taken over")

    import akayuki_autolabel as AL
    saved_al = (AL.V.FrameReader, AL.label_frame)
    AL.V.FrameReader = Reader
    AL.label_frame = lambda rgb, reader, res: ([[0.9, 0.9, 0.95, 0.95]], None, None)
    jpg(fr / "live_20300101_230000_0.jpg")
    try:
        AL.run()
    finally:
        AL.V.FrameReader, AL.label_frame = saved_al
    h = L.read_hand(fr)
    check("live_20300101_230000_0.jpg" not in h and h["live_20300101_220000_0.jpg"].get("source") != "auto"
          if "live_20300101_220000_0.jpg" in h else "live_20300101_230000_0.jpg" not in h,
          "the auto-labeller leaves frames self-labelling made alone")
    check(all(L.is_hand(h[k]) == L.is_hand(v) and (not L.is_hand(v) or h[k] == v) for k, v in base.items() if k in h),
          "the auto-labeller keeps every entry of yours as it was")

    # 4. pseudo_dataset reads both files, skips stale
    pd = {it[0].name for it in B.pseudo_dataset(limit=10 ** 6)}
    check("live_20300101_230000_0.jpg" in pd, "pseudo_dataset() includes labels_pseudo.json entries")
    L.mark_stale({"live_20300101_230000_0.jpg": "test"}, folder=fr)
    pd = {it[0].name for it in B.pseudo_dataset(limit=10 ** 6)}
    check("live_20300101_230000_0.jpg" not in pd, "...and leaves out stale ones")
    check(L.read_pseudo(fr)["frames"].get("live_20300101_230000_0.jpg"), "a stale label stays in its file")
    L.write_pseudo({"live_20300101_230000_0.jpg": {"suggest": [[0.1, 0.1, 0.3, 0.3]]}}, folder=fr)
    check("live_20300101_230000_0.jpg" not in L.read_pseudo(fr)["stale"], "a label made again is fresh")
restore()

# 5. the real labels: stale marks (into a temp copy; the real held-out set and session clocks are used)
if not REAL:
    print("SKIP real-labels checks: data/blade_frames/labels.json isn't in this clone")
else:
    with tempfile.TemporaryDirectory() as td:
        fr = pathlib.Path(td)
        shutil.copy(REAL_LABELS, fr / "labels.json")
        before_ds = [(it[0].name, it[1], it[2]) for it in B.dataset()]
        hand = L.read_hand(fr)
        # what the old pseudo_dataset() took: source pseudo, not done, with a suggestion
        old_pd = {k for k, v in hand.items() if v.get("source") == "pseudo" and not v.get("done")
                  and (v.get("suggest") or v.get("suggest_own"))}
        cand = L.stale_candidates(fr)
        L.mark_stale(cand, folder=fr)
        st = L.read_pseudo(fr)["stale"]
        ext = {k for k, v in hand.items() if k.startswith("self_ext_") and v.get("source") == "pseudo" and not v.get("done")}
        check(ext and ext <= set(st), f"all {len(ext)} pseudo labels from pro videos (self_ext_*) are marked stale")
        check(not any(hand[k].get("done") or hand[k].get("source") == "you" for k in st if k in hand),
              "none of your confirmed labels is marked stale")
        from collections import Counter
        print("     stale by reason:", dict(Counter(st.values())))
        check((fr / "labels.json").read_bytes() == REAL_LABELS.read_bytes(), "marking stale doesn't change labels.json")
        check([(it[0].name, it[1], it[2]) for it in B.dataset()] == before_ds, "dataset() unchanged")
        new_pd = {k for k, v in L.usable_pseudo(fr).items() if v.get("suggest") or v.get("suggest_own")}
        check(new_pd == old_pd - set(st),
              f"pseudo labels that may train = the old ones minus the stale ones ({len(old_pd)} -> {len(new_pd)})")

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
