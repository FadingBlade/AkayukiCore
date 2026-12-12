"""Test 50: the always-on supervisor (tools/akayuki_always.py; design 1.1-1.4 and 7.1; milestone M2).

    .venv-live\\Scripts\\python tests\\verify\\t50_supervisor.py
    .venv-lab\\Scripts\\python  tests\\verify\\t50_supervisor.py

No game, no GPU, no training, nothing written in the real reports/ or data/: everything runs in a
temporary project folder with fake sessions and fake jobs (tiny Python one-liners). Checks:
  1. a closed session queues its pipeline in order (tag check, HUD read, then night's steps, each
     waiting for the one before); a second trigger coalesces instead of queuing twice;
  2. an unfinished session doesn't queue: recorder v2 folder with a .tmp file, a session file or
     video changed less than 10 min ago, a legacy session while a coach is running;
  3. killing the supervisor mid-job and starting again: the job is interrupted, its orphan process
     ended, and it is queued once more; a second interruption marks it failed; a reboot is noted;
  4. unchanged inputs skip work: night --step exits 2 the second time and the job counts as done;
     HUD reading is skipped when its output is newer than the video; exit 4 is a GPU error;
  5. changed labels queue a retrain only after 30 min of quiet;
  6. no-input guard: the supervisor's import graph has no input modules and no torch; the jobs'
     entry points (night school, HUD reader) import nothing that sends input;
  7. one supervisor at a time; a lock left by a dead one is taken over.
"""
import ast
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import akayuki_paths as P  # noqa: E402
import akayuki_always as A  # noqa: E402
import akayuki_night as N  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


PATH_NAMES = ("ROOT", "DATA", "SESSIONS", "VIDEO", "FRAMES", "LEGACY_META", "REPORTS", "ALWAYS", "ALWAYS_JOBS",
              "ALWAYS_LOGS", "DEBUG", "ALWAYS_STAGE", "REPORTS_NIGHT", "HELDOUT")
SAVED = {k: getattr(P, k) for k in PATH_NAMES}


def point_paths(td):
    P.ROOT, P.DATA = td, td / "data"
    P.SESSIONS, P.VIDEO, P.FRAMES, P.HELDOUT = (P.DATA / "sessions", P.DATA / "video", P.DATA / "blade_frames",
                                                P.DATA / "heldout")
    P.LEGACY_META = P.SESSIONS / "legacy_meta.json"
    P.REPORTS, P.DEBUG = td / "reports", td / "debug"
    P.ALWAYS, P.ALWAYS_STAGE, P.REPORTS_NIGHT = P.REPORTS / "always", P.DEBUG / "always", P.REPORTS / "night"
    P.ALWAYS_JOBS, P.ALWAYS_LOGS = P.ALWAYS / "jobs", P.ALWAYS / "logs"
    for d in (P.SESSIONS, P.VIDEO, P.FRAMES):
        d.mkdir(parents=True, exist_ok=True)


def old(path, age=3600):
    t = time.time() - age
    os.utime(path, (t, t))


def touch(path, data=b"x", age=3600):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    old(path, age)
    return path


PY = sys.executable
BOOTSTRAP = ("import sys, pathlib; sys.path.insert(0, {tools!r}); sys.path.insert(0, {test!r}); "
             "import t50_supervisor_paths as T; T.point(pathlib.Path({td!r})); import akayuki_always as A; "
             "sys.exit(A.main({argv!r}))")

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    point_paths(td)
    # a helper module the supervisor subprocess imports to use the same temporary folder
    helper_dir = td / "helper"
    helper_dir.mkdir()
    (helper_dir / "t50_supervisor_paths.py").write_text(
        "import akayuki_paths as P\n"
        "def point(td):\n"
        "    P.ROOT, P.DATA = td, td / 'data'\n"
        "    P.SESSIONS, P.VIDEO, P.FRAMES = P.DATA / 'sessions', P.DATA / 'video', P.DATA / 'blade_frames'\n"
        "    P.LEGACY_META = P.SESSIONS / 'legacy_meta.json'\n"
        "    P.REPORTS, P.DEBUG = td / 'reports', td / 'debug'\n"
        "    P.ALWAYS, P.ALWAYS_STAGE = P.REPORTS / 'always', P.DEBUG / 'always'\n"
        "    P.ALWAYS_JOBS, P.ALWAYS_LOGS = P.ALWAYS / 'jobs', P.ALWAYS / 'logs'\n")

    # 1. a closed session queues its pipeline in order
    touch(P.SESSIONS / "session_20300101_200000.npz")
    touch(P.VIDEO / "session_20300101_200000.mp4")
    touch(P.VIDEO / "session_20300101_200000.times.npy")
    q = A.scan(coach=False)
    jobs = A.load_jobs()
    titles = [j["title"] for j in jobs]
    check(titles == ["Tag check", "HUD read"] + [t for t, _ in A.NIGHT_CHAIN],
          "a closed session queues tag check, HUD read, then night's steps in night's order")
    chain = jobs[2:]
    check(all(chain[i]["deps"] == [chain[i - 1]["id"]] for i in range(1, len(chain))) and chain[0]["deps"] == [],
          "each night step waits for the one before")
    check([j["kind"] for j in chain] == [k for _, k in A.NIGHT_CHAIN] and jobs[0]["kind"] == jobs[1]["kind"] == "cpu",
          "slots: HUD read / tag check / laptop bundle on CPU, the rest on the GPU")
    check(all(j["cmd"][1].endswith("akayuki_night.py") and j["cmd"][2:4] == ["--step", j["title"]] for j in chain),
          "night's steps run as  akayuki_night.py --step <title>")
    check(A.scan(coach=False) == [] and len(A.load_jobs()) == len(jobs), "the same session never queues twice")
    touch(P.VIDEO / "session_20300102_200000.mp4")
    touch(P.VIDEO / "session_20300102_200000.times.npy")
    A.scan(coach=False)
    jobs2 = A.load_jobs()
    check(len(jobs2) == len(jobs) + 2 and sum(1 for j in jobs2 if j["title"] == "Coach + sword model") == 1
          and any(j.get("dirty") for j in jobs2 if j["title"] == "Coach + sword model"),
          "a second session while night's steps are still queued: its own 2 jobs, the chain is coalesced")

    # 2. unfinished sessions don't queue
    v2 = P.SESSIONS / "20300103_1"
    touch(v2 / "meta.json", b"{}")
    touch(v2 / "states.npz")
    touch(v2 / "clip_000.tar.tmp")
    touch(P.SESSIONS / "session_20300103_210000.npz", age=60)           # written a minute ago
    touch(P.VIDEO / "session_20300103_220000.mp4", age=60)
    touch(P.VIDEO / "session_20300103_220000.times.npy", age=60)
    touch(P.SESSIONS / "session_20300103_230000.npz")                   # old, but a coach is running
    cs = A.closed_sessions(coach=True)
    check("20300103_1" not in cs, "recorder v2 folder with a .tmp file left: not closed")
    check("session_20300103_210000" not in cs and "session_20300103_220000" not in cs,
          "session file / video changed less than 10 min ago: not closed")
    check("session_20300103_230000" not in cs, "legacy session while a coach is running: not closed")
    (v2 / "clip_000.tar.tmp").rename(v2 / "clip_000.tar")
    cs = A.closed_sessions(coach=False)
    check("20300103_1" in cs and "session_20300103_230000" in cs, "...and closed once they are finished")
    future = time.time() + A.SETTLE_S
    check("session_20300103_220000" in A.closed_sessions(now=future, coach=False),
          f"a video becomes 'closed' {A.SETTLE_S // 60} min after its last write (latency <= that + one "
          f"{A.POLL_S} s sweep)")

    # 4. exit codes and skips (fresh queue)
    for f in P.ALWAYS_JOBS.glob("*.json"):
        f.unlink()

    def job(code_py, title="fake", kind="cpu"):
        return A.enqueue(title, kind, [PY, "-c", code_py], key=f"fake:{time.time()}")
    j = A.run_job(job("import sys; sys.exit(2)"))
    check(j["state"] == "done" and "skipped" in j["result"], "exit 2 (nothing new) counts as done: skipped")
    j = A.run_job(job("import sys; sys.exit(4)", kind="gpu"))
    check(j["state"] == "failed" and j.get("gpu_error"), "exit 4 is a failed job with a GPU error flag")
    j = A.run_job(job("print('hello')"))
    log = (P.ALWAYS_LOGS / f"{j['id']}.log").read_text(encoding="utf-8")
    check(j["state"] == "done" and "hello" in log, "a job's output goes to reports/always/logs/<job>.log")
    a1 = job("import sys; sys.exit(1)")
    a2 = A.enqueue("after", "cpu", [PY, "-c", "pass"], key="after", deps=[a1["id"]])
    A.run_queue(post=lambda *a: None)
    a2 = json.loads((P.ALWAYS_JOBS / f"{a2['id']}.json").read_text())
    check(a2["state"] == "failed" and "waits for failed" in a2["result"], "a job whose dependency failed doesn't run")
    g = job("pass", kind="gpu")
    A.run_queue(post=lambda *a: None)
    check(json.loads((P.ALWAYS_JOBS / f"{g['id']}.json").read_text())["state"] == "queued",
          "without --gpu, GPU jobs stay queued")
    (P.ALWAYS_JOBS / f"{g['id']}.json").unlink()
    vid = touch(P.VIDEO / "session_20300104_200000.mp4")
    touch(vid.with_suffix(".hud.npz"), age=10)
    hj = A.enqueue("HUD read", "cpu", A.hud_cmd(vid), key="hud:x")
    hj = A.run_job(hj)
    check(hj["state"] == "done" and "up to date" in hj["result"] and not (P.ALWAYS_LOGS / f"{hj['id']}.log").exists(),
          "HUD reading is skipped (not even started) when its output is newer than the video")

    ptr = P.VIDEO / "session_20300104_210000.mp4"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    pj = A.run_job(A.enqueue("HUD read", "cpu", A.hud_cmd(ptr), key="hud:ptr"))
    check(pj["state"] == "failed" and "LFS" in pj["result"] and not ptr.with_suffix(".hud.npz").exists(),
          "a video that is only a Git LFS pointer fails its HUD read without writing an empty output")
    # tag check reads recorder v2 meta, raw recordings' .meta.json and legacy_meta.json
    (P.VIDEO / "raw_20300105_100000.meta.json").write_text(json.dumps({"game_version": "1.4.6", "control_mode": "lock-on"}))
    P.LEGACY_META.write_text(json.dumps({"sessions": {"session_20300105_110000": {"game_version": "1.4.6"}}}))
    import io
    import contextlib
    for sid, want in (("raw_20300105_100000", False), ("session_20300105_110000", True)):
        os.environ["AKAYUKI_JOB"] = f"tagtest_{sid}"
        with contextlib.redirect_stdout(io.StringIO()):
            A.task_tag_check(sid)
        r = json.loads((P.ALWAYS_STAGE / f"tagtest_{sid}" / "result.json").read_text())
        check(r["untagged"] == want, f"tag check: {sid} -> {'untagged' if want else 'tagged'} ({r['msg']})")
    os.environ.pop("AKAYUKI_JOB", None)

    # the time limit ends the job AND its children (DataLoader workers ...)
    kid = td / "kid.pid"
    lim = dict(A.JOB_LIMIT_S)
    A.JOB_LIMIT_S["cpu"] = 2
    tj = A.run_job(job("import subprocess, sys, time, pathlib; "
                       "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                       f"pathlib.Path({str(kid)!r}).write_text(str(c.pid)); time.sleep(60)"))
    A.JOB_LIMIT_S.update(lim)
    time.sleep(0.5)
    kpid = int(kid.read_text())
    check(tj["state"] == "failed" and "2 s limit" in tj["result"] and not A.pid_alive(kpid),
          f"a job over its time limit is killed with its child processes ({tj['result']})")

    # night --step: fingerprint skip, result.json, exit codes
    calls = []
    steps = [("Fake step", lambda: calls.append(1) or "installed: fake", True),
             ("Fake GPU", lambda: (_ for _ in ()).throw(RuntimeError("CUDA error: unspecified launch failure")), True),
             ("Fake bug", lambda: (_ for _ in ()).throw(ValueError("bug")), True)]
    inputs = {"Fake step": lambda: "fp1"}
    res = td / "res.json"
    c1 = N.run_step("Fake step", steps=steps, inputs=inputs, result=res, min_free_gb=0)
    r1 = json.loads(res.read_text())
    c2 = N.run_step("Fake step", steps=steps, inputs=inputs, result=res, min_free_gb=0)
    c3 = N.run_step("Fake step", steps=steps, inputs=inputs, force=True, min_free_gb=0)
    check((c1, c2, c3) == (0, 2, 0) and len(calls) == 2 and r1["status"] == "installed",
          "night --step: runs, then skips with exit 2 while inputs are unchanged, --force runs it again")
    inputs2 = {"Fake step": lambda: "fp2"}
    check(N.run_step("Fake step", steps=steps, inputs=inputs2, min_free_gb=0) == 0 and len(calls) == 3,
          "changed inputs run the step again")
    check(N.run_step("Fake GPU", steps=steps, inputs={}, min_free_gb=0) == 4, "night --step: a CUDA error exits 4")
    check(N.run_step("Fake bug", steps=steps, inputs={}, min_free_gb=0) == 1, "night --step: another error exits 1")
    check(N.run_step("Fake step", steps=steps, inputs={}, min_free_gb=10 ** 9) == 2,
          "night --step: too little disk exits 2 (skipped)")

    # 3. crash-resume
    for f in P.ALWAYS_JOBS.glob("*.json"):
        f.unlink()
    (P.ALWAYS / "sessions.json").unlink(missing_ok=True)
    for f in list(P.SESSIONS.glob("*")) + list(P.VIDEO.glob("*")):
        if f.is_file():
            f.unlink()
    marker = td / "child_started"
    slow = A.enqueue("slow", "cpu", [PY, "-c", f"import pathlib, time; pathlib.Path({str(marker)!r}).touch(); "
                                               "time.sleep(60)"], key="slow")
    cmd = [PY, "-c", BOOTSTRAP.format(tools=str(TOOLS), test=str(helper_dir), td=str(td), argv=["--once"])]
    sup = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(200):
        if marker.exists():
            break
        time.sleep(0.05)
    js = json.loads((P.ALWAYS_JOBS / f"{slow['id']}.json").read_text())
    check(js["state"] == "running" and js["pid"], "the supervisor marks the job running with its pid")
    child = js["pid"]
    sup.kill()
    sup.wait()
    check(A.pid_alive(child), "(killing the supervisor leaves the job's process orphaned)")
    notes = A.recover()
    js = json.loads((P.ALWAYS_JOBS / f"{slow['id']}.json").read_text())
    check(js["state"] == "queued" and js["interruptions"] == 1 and not A.pid_alive(child),
          "restart: the job is interrupted, its orphan ended, and it is queued once more")
    # a job whose pid now belongs to another program (Windows reuses pids): never killed
    foreign = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])
    time.sleep(0.3)
    fj = A.enqueue("reused pid", "cpu", [PY, "-c", "pass"], key="reused")
    fj.update(state="running", pid=foreign.pid, pid_start=time.time() - 3600, boot=A.boot_time())
    A.save_job(fj)
    A.recover()
    fj = json.loads((P.ALWAYS_JOBS / f"{fj['id']}.json").read_text())
    check(foreign.poll() is None and fj["state"] == "queued",
          "a job whose pid now belongs to another program: that program is left alone, the job re-queued")
    foreign.kill()
    foreign.wait()
    (P.ALWAYS_JOBS / f"{fj['id']}.json").unlink()
    js.update(state="running", pid=999999999, boot=A.boot_time())
    A.save_job(js)
    A.recover()
    js = json.loads((P.ALWAYS_JOBS / f"{slow['id']}.json").read_text())
    check(js["state"] == "failed" and "not retried" in js["result"], "a second interruption marks it failed (no loop)")
    js2 = A.enqueue("gpu job", "gpu", [PY, "-c", "pass"], key="g2")
    js2.update(state="running", pid=os.getpid(), boot=A.boot_time() - 86400)
    A.save_job(js2)
    notes = A.recover()
    js2 = json.loads((P.ALWAYS_JOBS / f"{js2['id']}.json").read_text())
    check(js2["state"] == "queued" and any("reboot during GPU job" in n for n in notes),
          "a job from before a reboot is noted as 'reboot during GPU job' and queued once more")
    (P.ALWAYS_JOBS / f"{js2['id']}.json").unlink()

    # 7. one supervisor at a time
    with A.SupervisorLock():
        r = subprocess.run([PY, "-c", BOOTSTRAP.format(tools=str(TOOLS), test=str(helper_dir), td=str(td),
                                                        argv=["--once"])], capture_output=True, text=True)
        check(r.returncode == 3 and "another supervisor" in r.stdout, "a second supervisor exits")
    (P.ALWAYS / "supervisor.lock").write_text(json.dumps({"pid": 999999999, "boot": A.boot_time()}))
    with A.SupervisorLock():
        pass
    check(not (P.ALWAYS / "supervisor.lock").exists(), "a lock left by a dead supervisor is taken over")

    # 5. labels changed: retrain after 30 min of quiet
    for f in P.ALWAYS_JOBS.glob("*.json"):
        f.unlink()
    lab = touch(P.FRAMES / "labels.json", b'{"frames": {}}')
    A.scan(coach=False)                                   # first look: remembers the labels
    lab.write_bytes(b'{"frames": {"a": {}}}')               # you label (just now)
    check(not A.scan(coach=False), "labels changed a moment ago: nothing queued yet (debounce)")
    check(A.scan(coach=False, now=time.time() + A.LABELS_DEBOUNCE_S + 1)
          and [j["title"] for j in A.load_jobs()] == [t for t, _ in A.LABELS_CHAIN],
          "labels unchanged for 30 min: retrain BladeNet, then RangeNet")
point = None
for k, v in SAVED.items():
    setattr(P, k, v)

# 6. no-input guard
INPUT_MODULES = {"pynput", "pyautogui", "pydirectinput", "keyboard", "mouse", "akayuki_agent", "win32api",
                 "interception"}       # (akayuki_mouse_raw only reads raw mouse counts: the send-word scan covers it)
SEND_WORDS = ("SendInput", "keybd_event", "mouse_event", "pynput.keyboard.Controller", "pynput.mouse.Controller")


def local_graph(start, top_level=False):
    """local tools/*.py modules reachable from `start` and all module names imported along the way.
    top_level: only imports that run when the module is imported (not ones inside functions)"""
    seen, names, todo = set(), set(), [start]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        f = TOOLS / f"{m}.py"
        tree = ast.parse(f.read_text(encoding="utf-8-sig"))
        nodes = ast.walk(tree)
        if top_level:                      # module body, incl. try / if blocks, not function bodies
            nodes, stack = [], list(tree.body)
            while stack:
                n = stack.pop()
                nodes.append(n)
                if isinstance(n, (ast.Try, ast.If, ast.With)):
                    stack += n.body + getattr(n, "orelse", []) + getattr(n, "finalbody", []) + \
                        [x for h in getattr(n, "handlers", []) for x in h.body]
        for node in nodes:
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for x in mods:
                names.add(x)
                if (TOOLS / f"{x}.py").exists():
                    todo.append(x)
    return seen, names


mods, names = local_graph("akayuki_always", top_level=True)
check(mods == {"akayuki_always", "akayuki_paths"}, f"the supervisor imports only akayuki_paths of the project ({sorted(mods)})")
fn_imports = {n.module if isinstance(n, ast.ImportFrom) else a.name
              for n in ast.walk(ast.parse((TOOLS / "akayuki_always.py").read_text(encoding="utf-8")))
              if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
check(not {m for m in fn_imports if m and m.split(".")[0].startswith("akayuki") and m != "akayuki_paths"},
      "...not even inside a function")
check(not names & (INPUT_MODULES | {"torch"}), "the supervisor's import graph has no input modules and no torch")
r = subprocess.run([PY, "-c", f"import sys; sys.path.insert(0, {str(TOOLS)!r}); import akayuki_always; "
                    "print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in "
                    "('torch', 'numpy', 'pynput', 'cv2', 'PIL'))))"], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.strip() == "", f"importing the supervisor loads no torch / numpy / pynput "
      f"({r.stdout.strip() or 'none'})")
for entry in ("akayuki_night", "hud"):
    m2, n2 = local_graph(entry)
    sends = [f"{m}: {w}" for m in sorted(m2) for w in SEND_WORDS
             if w in (TOOLS / f"{m}.py").read_text(encoding="utf-8-sig")]
    bad = sorted(n2 & (INPUT_MODULES - {"pynput"}))
    check(not bad and not sends, f"job entry point {entry}.py imports nothing that sends input "
          f"({len(m2)} project modules checked)" + (f": {bad} {sends}" if bad or sends else ""))
    if "pynput" in n2:
        print(f"     note: {entry}.py can reach pynput (akayuki_coach reads F7-F10 with a "
              "listener; it never sends input)")

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
