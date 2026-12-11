#!/usr/bin/env python3
"""Test 45 (code audit 11 Dec 2026, reports/code_audit_20261211.md): launcher job handling.

L2 closing the launcher waits for stopped tools to finish (the coach saves, trains and writes its report after
   Ctrl+C), asks before force-stopping, and never kills after a fixed 20 s.
L3 a file picked outside the project folder (e.g. "Akayuki AI old") doesn't leave a job stuck in "starting".
L4 double-clicking a running tool's row in "All tools" doesn't stop it.
L6 Stop pressed while a job is still starting reaches the tool once it has started.
Runs a tiny child Python; no GUI is opened.
"""
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import akayuki as A  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def section(name, fn):
    global fails
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        fails += 1
        print(f"FAIL {name} crashed: {type(e).__name__}: {e}")


def drain(r, job, timeout=20):
    msgs, t0 = [], time.time()
    while time.time() - t0 < timeout:
        try:
            m = r.q.get(timeout=0.2)
        except Exception:
            continue
        msgs.append(m)
        if m[1] == "done":
            break
    return msgs


card = next(c for c in A.ALL_CARDS if c.key == "coach")


def l3():
    outside = str(ROOT) + " old\\clip.mp4"
    job = A.Job(card, [("live", [sys.executable, "-c", "print('hi')", outside])])
    r = A.Runner()
    r.start(job)
    msgs = drain(r, job)
    check("L3 a path outside the project still starts and finishes the job", any(m[1] == "done" for m in msgs),
          str([m[1] for m in msgs]))


def l6():
    # the launcher's sitecustomize turns the stop file into KeyboardInterrupt (like Ctrl+C)
    code = "import time\ntry:\n    for _ in range(80): time.sleep(0.1)\nexcept KeyboardInterrupt:\n    print('GOT' + ' STOP')\n"
    job = A.Job(card, [("live", [sys.executable, "-c", code])])
    r = A.Runner()
    real_popen = A.subprocess.Popen

    def slow_popen(*a, **k):                 # Stop arrives between the "stopping?" check and the start
        A.Runner.stop(job)
        return real_popen(*a, **k)
    A.subprocess.Popen = slow_popen
    try:
        r.start(job)
        msgs = drain(r, job)
    finally:
        A.subprocess.Popen = real_popen
    text = "".join(m[2] for m in msgs if m[1] == "text" and m[3] != "cmd")
    rc = next((m[2] for m in msgs if m[1] == "done"), None)
    # it gets the stop either inside its try (prints GOT STOP) or still starting up (KeyboardInterrupt, rc 1);
    # without the fix it sleeps the full 8 s and exits 0
    check("L6 a Stop during start reaches the tool", "GOT STOP" in text or ("KeyboardInterrupt" in text and rc != 0),
          f"rc {rc}: {text[-80:]!r}")


def l2():
    check("L2 shared close helper exists", hasattr(A, "finish_jobs"))
    code = "import time\ntry:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    pass\n"
    # short sleeps: the launcher's simulated Ctrl+C lands between bytecodes, not inside one long sleep
    finishing = "import time\ntry:\n    for _ in range(300): time.sleep(0.1)\nexcept KeyboardInterrupt:\n    time.sleep(2.5)\n"
    job = A.Job(card, [("live", [sys.executable, "-c", finishing])])   # Ctrl+C, then 2.5 s of "saving"
    r = A.Runner()
    r.start(job)
    t0 = time.time()
    while job.proc is None and time.time() - t0 < 10:
        time.sleep(0.05)
    time.sleep(1.5)                          # inside its try: (a stop during start-up ends it at once)
    asked = []
    A.CLOSE_WAIT_S = 1
    A.finish_jobs([job], pump=lambda: None, ask_more=lambda: asked.append(1) or True)
    check("L2 a tool still finishing is waited for (asked, not killed)", job.proc.poll() == 0 and asked,
          f"rc {job.proc.poll()}, asked {len(asked)}")
    del code
    job2 = A.Job(card, [("live", [sys.executable, "-c", "import time; time.sleep(30)"])])
    r.start(job2)
    t0 = time.time()
    while job2.proc is None and time.time() - t0 < 10:
        time.sleep(0.05)
    A.finish_jobs([job2], pump=lambda: None, ask_more=lambda: False)
    job2.proc.wait(10)
    check("L2 answering 'no' force-stops it", job2.proc.poll() is not None)
    src = (ROOT / "akayuki_qt.py").read_text(encoding="utf-8")
    check("L2 the Qt launcher uses the same helper (no fixed 20 s deadline)", "finish_jobs(" in src
          and "time.time() + 20" not in src)
    check("L2 the Tk launcher too", "time.time() + 20" not in (ROOT / "akayuki.py").read_text(encoding="utf-8"))


def l4():
    src = (ROOT / "akayuki_qt.py").read_text(encoding="utf-8")
    body = src.split("def item_double(self, it):", 1)[1].split("\n        def ", 1)[0]
    check("L4 double-click checks for a running job before running / stopping", "running_job(" in body, body.strip()[:200])


for name, fn in (("L2", l2), ("L3", l3), ("L4", l4), ("L6", l6)):
    section(name, fn)
print(f"\nt45 launcher: {'PASS' if not fails else 'FAIL'} ({fails} failed)")
sys.exit(1 if fails else 0)
