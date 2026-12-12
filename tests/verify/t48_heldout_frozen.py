"""Test 48: the frozen held-out set (tools/akayuki_heldout.py; always-on design 4.1 / 3.6, milestone M0).

    .venv-live\\Scripts\\python tests\\verify\\t48_heldout_frozen.py
    .venv-lab\\Scripts\\python  tests\\verify\\t48_heldout_frozen.py

No game, no GPU, nothing written in the real data/ folder: everything runs on fake frames in a
temporary folder. Needs numpy, torch and Pillow (akayuki_bladenet imports them).
Checks:
  1. freezing gives exactly split()'s val frames; SPLIT_MODE "moving" is unchanged (same split as a
     copy of the old code);
  2. adding 200 fake labelled frames moves no frozen frame into training (and does move frames in
     "moving" mode, so the check means something); a new frame's side never changes as labels grow;
  3. a changed, missing or new held-out file makes evaluation refuse (record-new fixes a new file);
  4. no training path reaches data/heldout: frames taken during a held-out session never train,
     no data folder that training globs contains data/heldout, and no tool globs data/ or the
     project folder recursively;
  5. the 3 s near-copy rule, for labelled frames, pseudo frames and RangeNet's video samples;
  6. akayuki_heldout never imports torch; stored times don't depend on the PC's time zone.
"""
import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np  # noqa: E402
import akayuki_paths as P  # noqa: E402
import akayuki_bladenet as B  # noqa: E402
import akayuki_heldout as H  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def old_split(items, block=6, every=6):
    """akayuki_bladenet.split as it was before M0 (moving mode must match it exactly)"""
    items = sorted(items, key=lambda it: it[0].name)
    clip = [it for it in items if it[0].name.startswith("clip_")]
    items = [it for it in items if not it[0].name.startswith("clip_")]
    val, tr = [], list(clip)
    for k, it in enumerate(items):
        (val if (k // block) % every == every // 2 else tr).append(it)
    return val, tr


def names(items):
    return [it[0].name for it in items]


def stamp(t):
    """clock seconds (UTC-read) -> live frame name"""
    d = dt.datetime.fromtimestamp(t, dt.timezone.utc)
    return f"live_{d:%Y%m%d_%H%M%S}_{int(round((t % 1) * 10)) % 10}.jpg"


with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    P.ROOT, P.DATA = td, td / "data"
    P.HELDOUT, P.SESSIONS, P.VIDEO, P.FRAMES = (P.DATA / "heldout", P.DATA / "sessions",
                                                P.DATA / "video", P.DATA / "blade_frames")
    P.LEGACY_META = P.SESSIONS / "legacy_meta.json"
    B.FRAMES, B.LABELS = P.FRAMES, P.FRAMES / "labels.json"
    for d in (P.HELDOUT, P.SESSIONS, P.VIDEO, P.FRAMES):
        d.mkdir(parents=True)
    H._CLOCKS.clear()

    # a held-out session 2030-01-02 10:00:00, 600 s long (npz with its tick clock, times, video)
    HS = "20300102_100000"
    pc0 = 5000.0
    np.savez(P.HELDOUT / f"session_{HS}.npz", tick_pc=np.arange(pc0, pc0 + 600.25, 0.25))
    np.save(P.HELDOUT / f"session_{HS}.times.npy", np.arange(pc0, pc0 + 600, 0.04))
    (P.HELDOUT / f"session_{HS}.mp4").write_bytes(b"fake video " * 100)
    (P.HELDOUT / f"session_{HS}.hud.npz").write_bytes(b"fake hud")

    labels = {}

    def add(name, done=True, source="you", blades=((0.4, 0.5, 0.5, 0.5),), pseudo=False):
        (P.FRAMES / name).write_bytes(b"\xff\xd8 fake jpg")
        if pseudo:
            labels[name] = {"blades": [], "done": False, "source": "pseudo", "suggest": [list(b) for b in blades]}
        else:
            labels[name] = {"blades": [list(b) for b in blades], "done": done, "source": source}

    def save():
        B.save_labels(labels)

    T0 = H._stamp_wall("20300101_200000")
    for i in range(180):                                      # one evening's live frames, 2 s apart
        add(stamp(T0 + 2 * i))
    for i in range(30):
        add(f"rec0101_w{i:05d}.jpg")
    for i in range(12):
        add(f"clip_20300101_200500_{i:05d}_000.jpg")
    for i in range(8):
        add(f"self_ext_pro_yt9_360p_{i * 50:06d}.jpg")
    HT = H._stamp_wall(HS)
    in_hs = [stamp(HT + 30 + 5 * i) for i in range(10)]       # taken DURING the held-out session
    for n in in_hs:
        add(n)
    for i in range(5):
        add(f"self_session_{HS}_{100 * i:06d}.jpg")
    save()

    items0 = B.dataset()
    val0, tr0 = B.split(items0)

    # 1. freeze == today's val; moving == the old code
    check(names(B.split(items0)[0]) == names(old_split(items0)[0])
          and names(B.split(items0)[1]) == names(old_split(items0)[1]),
          "SPLIT_MODE moving: split() returns exactly what the old split() did")
    H.freeze(post=lambda *a: None)
    check(sorted(H.frozen_names()) == sorted(names(val0)), f"frozen list = today's val frames ({len(val0)})")
    man = H.load_manifest()
    check(man["suite_version"] == 1 and all(len(e["sha256"]) == 64 for e in man["files"])
          and {pathlib.Path(e["path"]).name for e in man["files"]} >= {
              f"session_{HS}.npz", f"session_{HS}.mp4", f"session_{HS}.times.npy", f"session_{HS}.hud.npz",
              "frames_blade.json"},
          "manifest lists every held-out file (npz, mp4, times, hud, frame list) with a sha256")
    check(H.verify() == [], "a fresh freeze verifies clean")
    try:
        H.freeze(post=lambda *a: None)
        check(False, "a second freeze is refused")
    except SystemExit:
        check(True, "a second freeze is refused (frozen once)")
    w = man["sessions"][0]["window"]
    check(abs(w[0] - HT) < 1e-6 and abs(w[1] - w[0] - 600) < 0.01, "held-out session window from its tick clock")

    B.SPLIT_MODE = "frozen"
    valf, trf = B.split(B.dataset())
    check(names(valf) == names(val0), "frozen mode on unchanged labels: same val frames")
    tr_names = set(names(trf))
    check(not (set(in_hs) | {f"self_session_{HS}_{100 * i:06d}.jpg" for i in range(5)}) & tr_names,
          "frames taken during a held-out session never train (frozen mode)")
    sides_before = {n: H.side(n) for n in labels}

    # 2. 200 more labelled frames, interleaved with the old ones by name
    for i in range(120):
        add(stamp(T0 + 2 * i + 1))                            # between the old frames
    for i in range(50):
        add(stamp(H._stamp_wall("20300105_180000") + 10 * i))  # a new evening
    for i in range(30):
        add(f"rec0109_w{i:05d}.jpg")
    save()
    B.SPLIT_MODE = "moving"
    valm, _ = B.split(B.dataset())
    check(set(names(valm)) != set(names(val0)), "moving mode: 200 new labels DO move the val frames")
    B.SPLIT_MODE = "frozen"
    valf, trf = B.split(B.dataset())
    check(set(names(valf)) == set(names(val0)) and not set(names(val0)) & set(names(trf)),
          "frozen mode: 200 new labels move no frozen frame into training")
    check(all(H.side(n) == s for n, s in sides_before.items()), "old frames keep their side after 200 new labels")
    sides_mid = {n: H.side(n) for n in labels}
    for i in range(40):
        add(f"rec0110_w{i:05d}.jpg")
    save()
    check(all(H.side(n) == s for n, s in sides_mid.items()), "new frames keep their side as labels keep growing")
    new_keys = {H.session_key(stamp(H._stamp_wall("20300105_180000"))), "rec0109", "rec0110"}
    check(all(H.side(n) == ("pending" if int(__import__("hashlib").sha1(H.session_key(n).encode()).hexdigest()[:8], 16)
                            % H.HELDOUT_EVERY == 0 else "train") for n in labels if H.session_key(n) in new_keys),
          "a new session's frames go to one side by a hash of the session")
    bad_side = [n for n in labels if H.session_key(n) in set(H.load_frames()["train_keys"])
                and n not in H.frozen_names() and H.side(n) != "train"]
    check(not bad_side, "new frames of a session that trained when frozen go to training" + (f" {bad_side[:3]}" if bad_side else ""))

    # 5. the 3 s near-copy rule
    fz = sorted(n for n in H.frozen_names() if n.startswith("live_"))[0]
    fw = H.frame_wall(fz)
    near, far = stamp(fw - 2.0), stamp(fw - 4.2)      # fz opens a run of held-out frames: go back
    for n in (near, far):
        add(n)
    add(stamp(fw - 1.5), pseudo=True)
    add(stamp(fw + 30.5), pseudo=True)
    save()
    trn = set(names(B.split(B.dataset())[1]))
    check(near not in trn and (far in trn or H.side(far) != "train"),
          "a frame 2 s from a held-out frame doesn't train; one 4.2 s away does")
    ps = set(names(B.pseudo_dataset()))
    check(stamp(fw - 1.5) not in ps and (stamp(fw + 30.5) in ps or H.side(stamp(fw + 30.5)) != "train"),
          "pseudo labels: none within 3 s of a held-out frame (frozen mode)")
    B.SPLIT_MODE = "moving"
    check(stamp(fw - 1.5) not in set(names(B.pseudo_dataset())),
          "moving mode too: the label store (M1) leaves out pseudo labels near a frozen held-out frame")
    B.SPLIT_MODE = "frozen"

    import akayuki_range as R
    vs_path = td / "video_samples.json"
    R.VIDEO_SAMPLES = vs_path

    def local_epoch(clock):          # how akayuki_range stores wall times (local strptime().timestamp())
        return dt.datetime.fromtimestamp(clock, dt.timezone.utc).replace(tzinfo=None).timestamp()
    vs_path.write_text(json.dumps({"a.jpg": {"wall": local_epoch(fw + 1.5)}, "b.jpg": {"wall": local_epoch(fw - 9)},
                                   "c.jpg": {"wall": local_epoch(HT + 100)}}))
    samples = [(None, [0] * 4, 0.5, n) for n in ("video/a.jpg", "video/b.jpg", "video/c.jpg", "helper/x", fz, near)]
    tr_r, val_r = R._split(samples)
    trn_r = {s[3] for s in tr_r}
    check({s[3] for s in val_r} == {fz} and trn_r == {"video/b.jpg", "helper/x"},
          "RangeNet frozen split: held-out sword in val; video samples near a held-out frame or inside the "
          "held-out session, and near-copy frames, are left out")

    # 3. a changed / missing / new held-out file -> evaluation refuses
    def refuses():
        try:
            B.evaluate_like_coach()
        except H.HeldoutChanged:
            return True
        except Exception as e:                          # got past the check (would load the vision)
            print("   (got past the held-out check, as expected in moving mode:", type(e).__name__, ")")
            return False
        return False
    mp4 = P.HELDOUT / f"session_{HS}.mp4"
    keep = mp4.read_bytes()
    mp4.write_bytes(keep + b"!")
    check(refuses(), "a changed held-out video makes evaluation refuse")
    mp4.write_bytes(keep)
    check(H.verify() == [], "...and the original file verifies clean again")
    fb = H.frames_path()
    keep_fb = fb.read_text(encoding="utf-8")
    fb.write_text(keep_fb.replace(fz, "live_19990101_000000_0.jpg"), encoding="utf-8")
    check(refuses(), "an edited frozen frame list makes evaluation refuse")
    fb.write_text(keep_fb, encoding="utf-8")
    (P.HELDOUT / f"session_{HS}.hud.npz").unlink()
    check(refuses(), "a missing held-out file makes evaluation refuse")
    (P.HELDOUT / f"session_{HS}.hud.npz").write_bytes(b"fake hud")
    H.clash_dir().mkdir(parents=True)
    (H.clash_dir() / f"session_{HS}.npz").write_bytes(b"clash labels")
    check(refuses(), "a new held-out file (clash labels) makes evaluation refuse until recorded")
    H.record_new(post=lambda *a: None)
    check(H.verify() == [] and H.load_manifest()["suite_version"] == 1, "record-new hashes it; suite unchanged")
    (H.clash_dir() / f"session_{HS}.npz").write_bytes(b"clash labels v2")
    check(refuses(), "...and then a change to it refuses too")
    (H.clash_dir() / f"session_{HS}.npz").write_bytes(b"clash labels")
    B.SPLIT_MODE = "moving"
    mp4.write_bytes(keep + b"!")
    try:
        import akayuki_vision  # noqa: F401
        has_vision = True
    except BaseException:
        has_vision = False
    if not has_vision:
        print("SKIP moving mode doesn't check the manifest (akayuki_vision can't load here)")
    else:
        check(not refuses(), "moving mode doesn't check the manifest (as before)")
    mp4.write_bytes(keep)
    B.SPLIT_MODE = "frozen"

    # Windows checkout with core.autocrlf=true: text files arrive with CRLF and must still verify
    (P.HELDOUT / f"session_{HS}.hud_events.json").write_text('{"events": []}\n', encoding="utf-8", newline="\n")
    H.record_new(post=lambda *a: None)
    keep_fb_bytes = fb.read_bytes()
    for f in (fb, P.HELDOUT / f"session_{HS}.hud_events.json"):
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    check(H.verify() == [], "CRLF copies of the held-out JSON files (git autocrlf on Windows) still verify")
    (P.HELDOUT / f"session_{HS}.hud_events.json").write_bytes(b'{"events": [1]}\r\n')
    check(not H.verify() == [], "...but a real change to one still refuses")
    (P.HELDOUT / f"session_{HS}.hud_events.json").write_bytes(b'{"events": []}\n')
    fb.write_bytes(keep_fb_bytes)
    check(H.verify() == [], "...and the LF originals verify again")

    # LFS pointer: a clone without the video still checks by the pointer's oid
    import hashlib
    real = hashlib.sha256(keep).hexdigest()
    mp4.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{real}\nsize {len(keep)}\n")
    check(H.verify() == [], "an LFS pointer with the right oid verifies (clone without the video)")
    mp4.write_bytes(keep)

    # 4. nothing that trains reaches data/heldout
    check(not any(H.is_heldout_path(it[0]) for it in B.dataset() + B.pseudo_dataset()),
          "no training item is under data/heldout")
    check(H.is_heldout_path(P.HELDOUT / ".." / "heldout" / "x.npz") and not H.is_heldout_path(P.SESSIONS / "x.npz"),
          "is_heldout_path resolves ../ tricks")
B.SPLIT_MODE = "moving"

# 4b. static: the folders training globs don't contain data/heldout, and no tool globs data/ recursively
import importlib  # noqa: E402
importlib.reload(P)
for name in ("SESSIONS", "VIDEO", "FRAMES", "RANGE_DATA"):
    d = getattr(P, name).resolve()
    check(not P.HELDOUT.resolve().is_relative_to(d), f"data/heldout is not inside P.{name} (training globs it)")
bad = []
for f in sorted((ROOT / "tools").glob("*.py")):
    for i, line in enumerate(f.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        if re.search(r"\b(DATA|ROOT)\)?\s*\.rglob\(|\b(DATA|ROOT)\s*\.glob\(\s*[\"']\*\*|os\.walk\(\s*(P\.)?(DATA|ROOT)\b", line):
            bad.append(f"{f.name}:{i}")
check(not bad, "no tool globs data/ or the project folder recursively" + (f" ({bad})" if bad else ""))

# 6. no torch in akayuki_heldout; times don't depend on the time zone
r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, r'%s'); import akayuki_heldout; "
                    "print('torch' in sys.modules)" % (ROOT / "tools")], capture_output=True, text=True)
check(r.stdout.strip() == "False", "akayuki_heldout imports no torch")
check(H._stamp_wall("20300101_000000") == 1893456000.0, "stamps read the same in every time zone")
check(abs(H.from_local_epoch(dt.datetime(2030, 1, 1, 12).timestamp()) - (1893456000.0 + 12 * 3600)) < 1e-6,
      "local wall times (RangeNet's video samples) convert to the same clock")

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
