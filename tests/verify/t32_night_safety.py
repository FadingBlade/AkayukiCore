"""Test 32: night school crash safety (tools/akayuki_night.py), CPU only, no GPU, no training.
Runs in a temp folder with fake steps and fake model files (zip files like torch.save writes):
atomic install + bounded backups, damaged-model repair, GPU error stops later steps, low disk
skips steps, a crashed run is reported by the next one, --schedule uses .venv-lab."""
import json
import pathlib
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_night as N  # noqa: E402
P = N.P


def fake_model(path, payload=b"x" * 5000):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", payload)


with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    P.ROOT, P.BACKUPS, P.DEBUG, P.REPORTS_NIGHT = td, td / "backups", td / "debug", td / "reports" / "night"
    N._model_files = lambda: []                   # never look at the real models
    models = td / "models"
    models.mkdir()
    target = models / "blade_net.pt"
    fake_model(target, b"old")

    # 1. install: atomic, old one backed up, candidate gone, backups bounded
    N.P.DEBUG.mkdir()
    for i in range(N.KEEP_BACKUPS + 3):
        (P.BACKUPS / "models").mkdir(parents=True, exist_ok=True)
        fake_model(P.BACKUPS / "models" / f"blade_net_2026010{i % 10}_000{i % 10}.pt")
    cand = P.DEBUG / "blade_net_candidate.pt"
    fake_model(cand, b"new")
    N._install(cand, target)
    assert zipfile.ZipFile(target).read("archive/data.pkl") == b"new"
    assert not cand.exists() and not list(models.glob("*.installing"))
    kept = [p for p in (P.BACKUPS / "models").iterdir() if N._backup_pattern(target).match(p.name)]
    assert len(kept) == N.KEEP_BACKUPS, kept

    # 2. a model cut off by a reboot is detected, kept aside, newest good backup restored
    assert N.file_ok(target)
    data = target.read_bytes()
    target.write_bytes(data[: len(data) // 2])
    assert not N.file_ok(target)
    msg = N.repair(target)
    assert "restored" in msg and N.file_ok(target), msg
    assert list((P.BACKUPS / "models").glob("blade_net_damaged_*.pt"))
    assert N.repair(target) == ""                  # a good file is left alone

    # 3. GPU error stops the later steps; the report is written; the marker is removed
    ran = []

    def ok():
        ran.append("ok")
        return "fine"

    def gpu():
        raise RuntimeError("CUDA error: unspecified launch failure")

    def boom():
        raise ValueError("ordinary bug")

    rep = N.run(min_free_gb=0, steps=[("A", ok, True), ("B", boom, True), ("C", ok, True),
                                      ("D", gpu, True), ("E", ok, True), ("F", ok, False)])
    text = rep.read_text(encoding="utf-8")
    assert ran == ["ok", "ok"], ran               # A and C ran; E and F were skipped after the GPU error
    assert "**B**" in text and "ordinary bug" in text
    assert "**E**" in text and "skipped (GPU error" in text
    assert not (P.REPORTS_NIGHT / "running.json").exists()

    # 4. low disk: steps that need space are skipped, the footage step (frees space) still runs
    ran.clear()
    N.run(min_free_gb=1e9, steps=[("A", ok, True), ("F", ok, False)])
    assert ran == ["ok"], ran

    # 5. a run that died (marker left behind) is reported by the next run
    (P.REPORTS_NIGHT / "running.json").write_text(json.dumps(
        {"started": "2026-12-07 03:30", "step": "BladeNet retraining", "report": "night_20261207_0330.md"}))
    rep = N.run(min_free_gb=0, steps=[("A", ok, True)])
    assert 'stopped during "BladeNet retraining"' in rep.read_text(encoding="utf-8")

    # 5b. a step whose inputs didn't change since its last good run is skipped; --force runs it
    src = td / "input.txt"
    src.write_text("a")
    ins = {"A": lambda: N.fingerprint(src)}
    ran.clear()
    N.run(min_free_gb=0, steps=[("A", ok, True)], inputs=ins)          # first time: runs
    rep = N.run(min_free_gb=0, steps=[("A", ok, True)], inputs=ins)    # nothing new: skipped
    assert ran == ["ok"] and "[skipped] **A**" in rep.read_text(encoding="utf-8")
    N.run(min_free_gb=0, steps=[("A", ok, True)], inputs=ins, force=True)
    src.write_text("bb")
    N.run(min_free_gb=0, steps=[("A", ok, True)], inputs=ins)          # new input: runs
    assert ran == ["ok", "ok", "ok"], ran
    ran.clear()
    N.run(min_free_gb=0, steps=[("B", boom, True)], inputs={"B": lambda: N.fingerprint(src)})
    rep = N.run(min_free_gb=0, steps=[("B", boom, True)], inputs={"B": lambda: N.fingerprint(src)})
    assert "[FAILED] **B**" in rep.read_text(encoding="utf-8")             # a failed step is retried
    assert "Status: 1 FAILED" in rep.read_text(encoding="utf-8")

    # 5c. fair held-out frames: only names held out for BOTH models
    m = models / "range_net.pt"
    fake_model(m)
    names, how = N.fair_names({"a", "b", "c"}, m)
    assert names == {"a", "b", "c"} and "BIASED" in how                    # no list yet
    names, how = N.fair_names({"a", "b", "c"}, m, guess=lambda: True)
    assert "same split" in how
    N.write_heldout(m, {"b", "c", "d"}, "test")
    names, how = N.fair_names({"a", "b", "c"}, m)
    assert names == {"b", "c"} and "both" in how, (names, how)

    # 5d. report statuses
    assert N._status("installed: F1 new 0.5") == "installed"
    assert N._status("kept the old one: x") == "kept old"
    assert N._status("coach: kept the old model (x)") == "kept old"
    assert N._status("skipped: nothing new") == "skipped"

    # 6. --schedule points at .venv-lab when it exists
    lab = td / ".venv-lab" / "Scripts"
    lab.mkdir(parents=True)
    (lab / "python.exe").write_bytes(b"")
    assert ".venv-lab" in N.schedule_command()

print("night school safety test passed: atomic install, bounded backups, damaged-model repair, "
      "GPU-error stop, low-disk skip, crashed-run report, .venv-lab schedule")
