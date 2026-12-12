"""Test 51: GPU lease, game detection, preemption and the GPU-error hold (tools/akayuki_always.py;
always-on design 1.5; milestone M3).

    .venv-live\\Scripts\\python tests\\verify\\t51_gpu_lease.py
    .venv-lab\\Scripts\\python  tests\\verify\\t51_gpu_lease.py

No game, no GPU (CUDA_VISIBLE_DEVICES=-1 for every fake job), nothing written in the real reports/:
fake GPU jobs are tiny Python processes in a temporary project folder; "Roblox is open" is stubbed.
Checks:
  1. two GPU jobs never overlap, and the lease is held only while one runs;
  2. "Roblox open" keeps GPU jobs from starting (CPU jobs still run) and kills a running GPU job,
     with its children, which is queued again as yielded;
  3. a job exiting 4, or a crashed GPU job whose last line is a CUDA error, writes gpu_error.json;
     after that no GPU job starts in this run, CPU jobs continue, and a fresh run clears the hold;
     a traceback that only passes through torch/cuda files is not a GPU error;
  4. a lease from a dead process or an earlier boot is taken over; a live one is respected;
  5. a GPU job over its time limit is killed;
  6. play detection: windows titled Roblox / AKAYUKI Coach / AKAYUKI HUD (stubbed), RobloxPlayerBeta.exe,
     the coach / bot / duel command lines and a whole night-school run; the supervisor's own command line
     and its --step jobs don't count;
  7. a whole night-school run takes the same GPU lease, and skips (exit 2) while the loop holds it.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_paths as P  # noqa: E402
import akayuki_always as A  # noqa: E402

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


PY = sys.executable
NAMES = ("ROOT", "REPORTS", "ALWAYS", "ALWAYS_JOBS", "ALWAYS_LOGS", "DEBUG", "ALWAYS_STAGE")
SAVED = {k: getattr(P, k) for k in NAMES}
SAVED_PLAYING, SAVED_LIMIT, SAVED_CHECK = A.playing, dict(A.JOB_LIMIT_S), A.PLAY_CHECK_S
QUIET = lambda *a: None  # noqa: E731


def job(title, kind, code_py):
    return A.enqueue(title, kind, [PY, "-c", code_py], key=f"{title}:{time.time()}")


def state(j):
    return json.loads((P.ALWAYS_JOBS / f"{j['id']}.json").read_text())


def clear():
    for f in P.ALWAYS_JOBS.glob("*.json"):
        f.unlink()


with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    P.ROOT, P.REPORTS, P.DEBUG = td, td / "reports", td / "debug"
    P.ALWAYS, P.ALWAYS_STAGE = P.REPORTS / "always", P.DEBUG / "always"
    P.ALWAYS_JOBS, P.ALWAYS_LOGS = P.ALWAYS / "jobs", P.ALWAYS / "logs"
    P.ALWAYS_JOBS.mkdir(parents=True)
    A.PLAY_CHECK_S = 0.2
    play = {"why": None}
    A.playing = lambda cmdlines=True: play["why"]
    A.new_run()

    # 1. no overlap; lease only while running
    spans = td / "spans.txt"
    rec = ("import time, pathlib, os; f = pathlib.Path({p!r}); t0 = time.time(); "
           "held = pathlib.Path({lease!r}).exists(); time.sleep(0.6); "
           "f.open('a').write(f'{{t0}} {{time.time()}} {{held}}\\n')")
    for k in range(3):
        job(f"gpu{k}", "gpu", rec.format(p=str(spans), lease=str(A.lease_path())))
    A.run_queue(allow_gpu=True, post=QUIET)
    rows = [ln.split() for ln in spans.read_text().splitlines()]
    sp = sorted((float(a), float(b)) for a, b, _ in rows)
    check(len(sp) == 3 and all(sp[i][1] <= sp[i + 1][0] for i in range(2)), "three GPU jobs ran one after another, never overlapping")
    check(all(h == "True" for *_, h in rows) and not A.lease_path().exists(),
          "the GPU lease is held while a GPU job runs and released after")
    check(all("gpu_reading" in state(j) for j in A.load_jobs()), "each GPU job logs one nvidia-smi reading (None without a GPU)")

    # 2. playing
    clear()
    play["why"] = "Roblox is open"
    g = job("gpu", "gpu", "pass")
    c = job("cpu", "cpu", "pass")
    msgs = []
    A.run_queue(allow_gpu=True, post=msgs.append)
    check(state(g)["state"] == "queued" and state(c)["state"] == "done" and any("Roblox is open" in m for m in msgs),
          "Roblox open: GPU jobs don't start (and say why), CPU jobs still run")
    check(not A.lease_path().exists(), "...and the lease isn't taken")
    clear()
    play["why"] = None
    kid = td / "kid.pid"
    started = td / "started"
    long_job = job("long gpu", "gpu",
                   "import subprocess, sys, time, pathlib; "
                   "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                   f"pathlib.Path({str(kid)!r}).write_text(str(c.pid)); pathlib.Path({str(started)!r}).touch(); "
                   "time.sleep(60)")

    def start_game_soon():
        for _ in range(200):
            if started.exists():
                break
            time.sleep(0.05)
        play["why"] = "Roblox is open"
    import threading
    th = threading.Thread(target=start_game_soon)
    th.start()
    t0 = time.time()
    A.run_queue(allow_gpu=True, post=QUIET, limit=1)
    th.join()
    took = time.time() - t0
    st = state(long_job)
    time.sleep(0.3)
    check(st["state"] == "queued" and st.get("yielded") == 1 and "Roblox is open" in st["result"]
          and not A.pid_alive(int(kid.read_text())) and took < 10,
          f"a running GPU job is killed with its children within seconds when Roblox opens, and queued again "
          f"as yielded ({took:.1f} s)")
    check(not A.lease_path().exists(), "...and the lease is released")
    play["why"] = None

    # 3. GPU-error hold
    clear()
    e1 = job("gpu error", "gpu", "import sys; print('CUDA error: unspecified launch failure'); sys.exit(4)")
    e2 = job("next gpu", "gpu", "pass")
    e3 = job("a cpu job", "cpu", "pass")
    msgs = []
    A.run_queue(allow_gpu=True, post=msgs.append)
    ge = json.loads(A.gpu_error_path().read_text()) if A.gpu_error_path().exists() else {}
    check(state(e1)["state"] == "failed" and ge.get("job") == e1["id"], "exit 4 writes reports/always/gpu_error.json")
    check(state(e2)["state"] == "queued" and state(e3)["state"] == "done",
          "after a GPU error no GPU job starts in this run; CPU jobs carry on")
    check(any("held" in m for m in msgs), "...and the run says GPU jobs are held")
    A.new_run()
    check(not A.gpu_error_path().exists() and (P.ALWAYS / "gpu_error_history.jsonl").exists(),
          "a fresh run clears the hold (the error is kept in gpu_error_history.jsonl)")
    A.run_queue(allow_gpu=True, post=QUIET)
    check(state(e2)["state"] == "done", "...and the held GPU job runs")
    clear()
    e4 = job("crash gpu", "gpu", "raise RuntimeError('CUDA error: an illegal memory access was encountered')")
    A.run_queue(allow_gpu=True, post=QUIET)
    check(A.HOLD["gpu_error"] and A.HOLD["gpu_error"]["job"] == e4["id"],
          "a crashed GPU job whose last line is a CUDA error counts too")
    A.new_run()
    clear()
    e5 = job("plain bug", "gpu", "import sys; sys.stderr.write('  File \"torch/cuda/__init__.py\", line 1\\n'); "
                                 "raise ValueError('a plain bug')")
    A.run_queue(allow_gpu=True, post=QUIET)
    check(state(e5)["state"] == "failed" and not A.HOLD["gpu_error"],
          "a plain bug whose traceback passes through torch/cuda files is not a GPU error")

    # 4. stale / live lease
    clear()
    A.lease_path().write_text(json.dumps({"pid": 999999999, "pid_start": 1.0, "boot": A.boot_time(), "job": "x"}))
    check(A.take_lease("me") and json.loads(A.lease_path().read_text())["job"] == "me",
          "a lease whose holder is gone is taken over")
    A.release_lease()
    A.lease_path().write_text(json.dumps({"pid": os.getpid(), "pid_start": A.proc_start(os.getpid()),
                                          "boot": A.boot_time() - 86400, "job": "x"}))
    check(A.take_lease("me"), "a lease from before a reboot is taken over")
    A.release_lease()
    holder = subprocess.Popen([PY, "-c", "import time; time.sleep(30)"])
    time.sleep(0.3)
    A.lease_path().write_text(json.dumps({"pid": holder.pid, "pid_start": A.proc_start(holder.pid),
                                          "boot": A.boot_time(), "job": "other"}))
    g = job("gpu", "gpu", "pass")
    msgs = []
    A.run_queue(allow_gpu=True, post=msgs.append)
    check(state(g)["state"] == "queued" and any("lease" in m for m in msgs),
          "a lease held by a live program: GPU jobs wait")
    holder.kill()
    holder.wait()
    A.lease_path().unlink()

    # 5. time limit
    clear()
    A.JOB_LIMIT_S["gpu"] = 1
    t = job("slow gpu", "gpu", "import time; time.sleep(30)")
    A.run_queue(allow_gpu=True, post=QUIET)
    A.JOB_LIMIT_S.update(SAVED_LIMIT)
    check(state(t)["state"] == "failed" and "limit" in state(t)["result"], "a GPU job over its time limit is killed")

    # 6. play detection rules
    A.playing = SAVED_PLAYING
    saved = (A.window_titles, A.process_names, A.process_cmdlines)
    A.window_titles, A.process_names = (lambda: {"Program Manager", "Roblox Studio"}), (lambda: {"explorer.exe"})
    A.process_cmdlines = lambda: ["python tools/akayuki_always.py --watch",
                                  "C:/x/python.exe tools/akayuki_night.py --step \"BladeNet retraining\"",
                                  "C:/x/python.exe tools/akayuki_night.py --schedule"]
    A._CMDLINE_CACHE["t"] = -1e9
    check(A.playing() is None, "nothing open: the GPU is free (the supervisor's and its own night steps don't count)")
    for title, why in (("Roblox", "Roblox is open"), ("AKAYUKI Coach", "the coach is open"),
                       ("AKAYUKI HUD", "the coach is open")):
        A.window_titles = lambda t=title: {"Program Manager", t}
        check(A.playing() == why, f"a window titled {title}: {why} (no 15 s command-line wait)")
    A.window_titles = lambda: set()
    A.process_names = lambda: {"robloxplayerbeta.exe"}
    check(A.playing() == "Roblox is running", "RobloxPlayerBeta.exe running: playing")
    A.process_names = lambda: set()
    for script in ("akayuki_coach", "akayuki_agent", "akayuki_duel"):
        A.process_cmdlines = lambda s=script: [f"C:/p/.venv-live/Scripts/python.exe tools/{s}.py"]
        A._CMDLINE_CACHE["t"] = -1e9
        check(A.playing() is not None, f"{script}.py running: playing ({A.playing()})")
    A.process_cmdlines = lambda: ["C:/p/.venv-lab/Scripts/python.exe tools/akayuki_night.py --quick"]
    A._CMDLINE_CACHE["t"] = -1e9
    check(A.playing() == "night school is running", "a whole night-school run (started by hand or its task): GPU busy")
    A.window_titles, A.process_names, A.process_cmdlines = saved

    # 7. a whole night-school run takes the same lease (and skips while the loop holds it)
    import akayuki_night as N
    saved_run, saved_argv = N.run, sys.argv
    seen = []
    N.run = lambda *a, **k: seen.append(A.lease_path().exists() and json.loads(A.lease_path().read_text())["job"])
    sys.argv = ["akayuki_night.py"]
    os.environ.pop("AKAYUKI_JOB", None)
    N.main()
    check(seen == ["night school"] and not A.lease_path().exists(),
          "night school holds the GPU lease while it runs and releases it after")
    holder = subprocess.Popen([PY, "-c", "import time; time.sleep(30)"])
    time.sleep(0.3)
    A.lease_path().write_text(json.dumps({"pid": holder.pid, "pid_start": A.proc_start(holder.pid),
                                          "boot": A.boot_time(), "job": "loop job"}))
    seen.clear()
    try:
        N.main()
        code = None
    except SystemExit as e:
        code = e.code
    check(code == N.EXIT_SKIPPED and not seen, "night school skips (exit 2) while the loop holds the lease")
    os.environ["AKAYUKI_JOB"] = "j1"
    N.main()
    check(seen == ["loop job"], "a night run inside a loop job (AKAYUKI_JOB set) runs under the job's lease")
    os.environ.pop("AKAYUKI_JOB")
    holder.kill()
    holder.wait()
    A.lease_path().unlink()
    N.run, sys.argv = saved_run, saved_argv

for k, v in SAVED.items():
    setattr(P, k, v)
A.playing, A.PLAY_CHECK_S = SAVED_PLAYING, SAVED_CHECK

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
