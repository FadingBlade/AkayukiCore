#!/usr/bin/env python3
"""
AKAYUKI always-on learning loop: the supervisor (docs/always_on_design.md section 1; milestone M2).

Watches for sessions you finish recording, queues the work they need (HUD reading, tag check, then
night school's steps one at a time) and runs every job as its own process, so a crash or a broken
GPU state dies with that process. Night school (akayuki_night.py) stays as it is: the jobs call its
steps with --step.

    python tools/akayuki_always.py --once          one sweep: queue what's new, run it, exit
    python tools/akayuki_always.py --once --force  ... night's steps run even if their inputs haven't changed
    python tools/akayuki_always.py --once --no-gpu CPU jobs only
    python tools/akayuki_always.py --watch         keep sweeping every 60 s until Ctrl+C or reports/always/STOP
    python tools/akayuki_always.py --status        the queue, what ran, untagged sessions

GPU jobs (M3): one at a time under reports/always/gpu.lease. None starts, and a running one is killed
and queued again, while Roblox is open or running, the coach's window is open (checked every 5 s), or
a coach / bot / duel process or a whole night-school run of this project runs (command lines, every
15 s). A whole night run takes the same lease itself. The first CUDA error (exit 4, or CUDA words in a crashed GPU job's log) writes
reports/always/gpu_error.json and holds all GPU jobs for the rest of this run; CPU jobs carry on; the
next start of the supervisor clears it. No launcher button yet (M5).

Safety: this file imports only the standard library and akayuki_paths. It never imports torch and
never sends input (t50 checks both). The supervisor is the only writer of reports/always/jobs/*.json;
a job reports through its exit code (0 done, 2 skipped: nothing new, 4 GPU error, other = failed)
and, if it writes one, debug/always/<job>/result.json.
Crash-resume: a job left "running" by a crash or reboot is marked interrupted and queued once more;
a second interruption marks it failed, so a crash never loops.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

POLL_S = 60                  # sweep interval in --watch
SETTLE_S = 600               # a legacy session file / video unchanged this long (and no coach running) is closed
LABELS_DEBOUNCE_S = 1800     # labels.json unchanged this long before a retrain (you may be mid-labelling)
MAX_INTERRUPTIONS = 1        # re-queued this many times after a crash / reboot, then failed
JOB_LIMIT_S = {"cpu": 3 * 3600, "gpu": 3 * 3600}   # killed and failed past this (a setting). The design's 30 min
                                                   # GPU limit needs resumable training chunks: not there yet
PLAY_CHECK_S = 5             # while a GPU job runs: look for Roblox / coach / bot this often (window, process names)
CMDLINE_CHECK_S = 15         # ... and for this project's coach / bot / duel processes this often (slower to read)
GPU_READING_AT_S = 60        # read nvidia-smi once per GPU job, this far into it (or at its end if shorter)
EXIT_DONE, EXIT_FAILED, EXIT_SKIPPED, EXIT_GPU = 0, 1, 2, 4
GPU_ERROR_WORDS = ("cuda", "cudnn", "cublas", "out of memory", "device-side", "nvml", "acceleratorerror")  # = night's
PLAY_PROCESSES = ("robloxplayerbeta.exe",)
PLAY_SCRIPTS = ("akayuki_coach", "akayuki_agent", "akayuki_duel")
PLAY_WINDOWS = {"Roblox": "Roblox is open", "AKAYUKI Coach": "the coach is open", "AKAYUKI HUD": "the coach is open"}
# Seen within PLAY_CHECK_S: Roblox, RobloxPlayerBeta.exe and the coach's windows. Seen within
# CMDLINE_CHECK_S: the bot, the duel tool, a windowless coach (--train-only from the launcher) and a
# night school run started by hand or by its 03:30 task (it takes the GPU lease itself too).

# night school's steps, in its order (akayuki_night.plan); kind = which slot runs it
NIGHT_CHAIN = [("Re-read sessions", "gpu"), ("BladeNet self-labelling", "gpu"), ("RangeNet (enemy distance)", "gpu"),
               ("BladeNet retraining", "gpu"), ("Re-read with the new BladeNet", "gpu"),
               ("Coach + sword model", "gpu"), ("Laptop bundle", "cpu")]
LABELS_CHAIN = [("BladeNet retraining", "gpu"), ("RangeNet (enemy distance)", "gpu")]
FORCE = False                # --force: night steps run even if their inputs haven't changed


def _now():
    return time.time()


def _stamp(t=None):
    return dt.datetime.fromtimestamp(_now() if t is None else t).strftime("%Y-%m-%d %H:%M:%S")


def _read(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ------------------------------------------------------------------------ the machine
def boot_time():
    """when this PC last started (s since epoch, to 10 s): a job started before it ran before a reboot"""
    if sys.platform == "win32":
        import ctypes
        up = ctypes.windll.kernel32.GetTickCount64() / 1000.0
        return round((_now() - up) / 10) * 10
    try:
        for line in open("/proc/stat", encoding="ascii"):
            if line.startswith("btime"):
                return float(line.split()[1])
    except OSError:
        pass
    return 0.0


def pid_alive(pid):
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259               # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                                    # a zombie (exited, not yet reaped) is gone
        st = pathlib.Path(f"/proc/{int(pid)}/stat").read_text()
        return st.rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def proc_start(pid):
    """when process `pid` started (s since epoch), or None if it can't be read. With the pid this
    names one process: Windows reuses pids quickly, so a pid alone may be another program now."""
    if not pid:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return None
        c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
        ok = k.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut))
        k.CloseHandle(h)
        if not ok:
            return None
        ticks = (c.dwHighDateTime << 32) | c.dwLowDateTime          # 100 ns since 1601
        return ticks / 1e7 - 11644473600.0
    try:
        st = pathlib.Path(f"/proc/{int(pid)}/stat").read_text()
        ticks = int(st.rsplit(")", 1)[1].split()[19])
        return boot_time() + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def same_process(pid, started):
    """pid is still the process that started at `started` (within 2 s)"""
    t = proc_start(pid)
    return pid_alive(pid) and t is not None and started is not None and abs(t - started) <= 2.0


def process_cmdlines():
    """command lines of running processes (best effort; [] if they can't be read)"""
    if sys.platform == "win32":
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"],
                               capture_output=True, text=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return [ln for ln in r.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            return []
    out = []
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            out.append((d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
        except OSError:
            pass
    return out


def coach_running():
    """a coach (it is still writing its session file) is running"""
    return any("akayuki_coach" in c for c in process_cmdlines())


def window_titles():
    """titles of visible top-level windows (Windows; empty elsewhere)"""
    if sys.platform != "win32":
        return set()
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        found = set()

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(h, _):
            if u.IsWindowVisible(h):
                b = ctypes.create_unicode_buffer(64)
                u.GetWindowTextW(h, b, 64)
                if b.value:
                    found.add(b.value)
            return True
        u.EnumWindows(cb, 0)
        return found
    except Exception:
        return set()


def roblox_window():
    """a window titled exactly "Roblox" exists (akayuki_vision.roblox_rect's rule, minimised included)"""
    return "Roblox" in window_titles()


def process_names():
    """lower-case executable names of running processes (fast; no command lines)"""
    if sys.platform == "win32":
        try:
            r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return {ln.split('","')[0].strip('"').lower() for ln in r.stdout.splitlines() if ln.startswith('"')}
        except (OSError, subprocess.SubprocessError):
            return set()
    out = set()
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            out.add((d / "comm").read_text().strip().lower())
        except OSError:
            pass
    return out


_CMDLINE_CACHE = {"t": -1e9, "hit": None}


def playing(cmdlines=True):
    """-> why the GPU must be left alone right now (Roblox, the coach, the bot ...), or None (design 1.5)"""
    titles = window_titles()
    for t, why in PLAY_WINDOWS.items():
        if t in titles:
            return why
    if PLAY_PROCESSES[0] in process_names():
        return "Roblox is running"
    if cmdlines:
        now = time.monotonic()
        if now - _CMDLINE_CACHE["t"] >= CMDLINE_CHECK_S:
            hit = None
            for c in process_cmdlines():
                if "akayuki_always" in c:
                    continue
                for s in PLAY_SCRIPTS:
                    if s in c:
                        hit = s
                if "akayuki_night" in c and "--step" not in c and "--schedule" not in c:
                    hit = "night school"         # a whole night run (its own lease), not one of our steps
            _CMDLINE_CACHE.update(t=now, hit=hit)
        if _CMDLINE_CACHE["hit"]:
            h = _CMDLINE_CACHE["hit"]
            return "night school is running" if h == "night school" else f"{h.replace('akayuki_', 'the ')} is running"
    return None


def gpu_reading():
    """temperature (C) and power (W) from nvidia-smi, read by a plain process with no CUDA context"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t, w = (x.strip() for x in r.stdout.strip().splitlines()[0].split(","))
        return {"temp_c": float(t), "power_w": float(w), "time": _stamp()}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


# ------------------------------------------------------------------- GPU lease / hold
def lease_path():
    return P.ALWAYS / "gpu.lease"


def take_lease(job_id):
    """exclusive GPU lease (O_EXCL) for this process; a stale one (holder gone, or from before a reboot)
    is taken over. -> True if held"""
    f = lease_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as h:
                h.write(json.dumps({"pid": os.getpid(), "pid_start": proc_start(os.getpid()), "job": job_id,
                                    "boot": boot_time(), "since": _stamp()}))
            return True
        except FileExistsError:
            old = _read(f, {}) or {}
            fresh = abs((old.get("boot") or 0) - boot_time()) <= 30
            if fresh and same_process(old.get("pid"), old.get("pid_start")):
                return False                      # really held by a live program
            f.unlink(missing_ok=True)             # stale: taken over
    return False


def release_lease():
    old = _read(lease_path(), {}) or {}
    if old.get("pid") == os.getpid():
        lease_path().unlink(missing_ok=True)


HOLD = {"gpu_error": None}       # this run's GPU-error hold (a fresh run = a new supervisor start clears it)


def gpu_error_path():
    return P.ALWAYS / "gpu_error.json"


def new_run():
    """a fresh run: the GPU-error hold of the last run is cleared (kept in gpu_error_history.jsonl)"""
    HOLD["gpu_error"] = None
    old = _read(gpu_error_path())
    if old:
        with open(P.ALWAYS / "gpu_error_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**old, "cleared": _stamp()}) + "\n")
        gpu_error_path().unlink(missing_ok=True)


def set_gpu_error(job, text):
    HOLD["gpu_error"] = {"time": _stamp(), "job": job["id"], "title": job["title"], "error": text[-2000:]}
    _write(gpu_error_path(), HOLD["gpu_error"])


def lab_python():
    """training runs on .venv-lab (CLAUDE.md); its python if it exists, else the one running this"""
    for p in (P.ROOT / ".venv-lab" / "Scripts" / "python.exe", P.ROOT / ".venv-lab" / "bin" / "python"):
        if p.exists():
            return str(p)
    return sys.executable


# ----------------------------------------------------------------------------- jobs
def jobs_dir():
    return P.ALWAYS_JOBS


def load_jobs():
    """-> [job dict] in queue order"""
    if not jobs_dir().exists():
        return []
    jobs = [_read(f) for f in sorted(jobs_dir().glob("*.json"))]
    return [j for j in jobs if j]


def save_job(job):
    _write(jobs_dir() / f"{job['id']}.json", job)


def _next_id(title):
    n = 1 + max([int(f.name[:6]) for f in jobs_dir().glob("*.json") if f.name[:6].isdigit()] or [0])
    slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:40]
    return f"{n:06d}_{slug}"


def enqueue(title, kind, cmd, key, deps=(), session=None, why=""):
    """queue a job; if one with the same key is still queued, mark it dirty instead (coalesce)"""
    for j in load_jobs():
        if j["key"] == key and j["state"] == "queued":
            j["dirty"] = True
            j.setdefault("why", []).append(why)
            save_job(j)
            return j
    jobs_dir().mkdir(parents=True, exist_ok=True)
    j = {"id": _next_id(title), "title": title, "kind": kind, "key": key, "cmd": list(cmd),
         "deps": list(deps), "session": session, "why": [why], "state": "queued", "queued": _stamp(),
         "attempt": 0, "interruptions": 0, "pid": None, "started": None, "boot": None, "history": []}
    save_job(j)
    return j


NIGHT_GATE = "v1"     # "v2": BladeNet / RangeNet steps use the promotion rule (akayuki_promote.py, M4)


def night_cmd(title, job_id):
    cmd = [lab_python(), str(HERE / "akayuki_night.py"), "--step", title,
           "--result", str(P.ALWAYS_STAGE / job_id / "result.json")]
    return cmd + (["--force"] if FORCE else []) + (["--gate", NIGHT_GATE] if NIGHT_GATE != "v1" else [])


def queue_chain(chain, why):
    """night steps one after another (each waits for the one before)"""
    prev = None
    out = []
    for title, kind in chain:
        jid = _next_id(title)
        j = enqueue(title, kind, night_cmd(title, jid), key=f"night:{title}",
                    deps=[prev] if prev else [], why=why)
        if j["id"] != jid:                     # coalesced into a queued one: its deps stay
            if prev and prev not in j["deps"]:
                j["deps"].append(prev)
                save_job(j)
        prev = j["id"]
        out.append(j)
    return out


# ------------------------------------------------------------------------- watcher
def sessions_file():
    return P.ALWAYS / "sessions.json"


def _settled(paths, now):
    try:
        return all(now - pathlib.Path(p).stat().st_mtime >= SETTLE_S for p in paths)
    except OSError:
        return False


def closed_sessions(now=None, coach=None):
    """-> {session id: {"kind": ..., "video": path or None, "files": [...]}} for sessions whose
    recording has ended (design 1.2). `coach`: whether a coach is running (None = look)."""
    now = _now() if now is None else now
    out = {}
    if P.SESSIONS.exists():
        for d in sorted(p for p in P.SESSIONS.iterdir() if p.is_dir()):        # recorder v2
            meta, states = d / "meta.json", d / "states.npz"
            busy = any(f.suffix in (".saving", ".tmp") or f.name.endswith((".saving", ".tmp")) for f in d.rglob("*"))
            if meta.exists() and states.exists() and not busy:
                out[d.name] = {"kind": "recorder_v2", "video": None, "files": [str(meta), str(states)]}
        legacy = sorted(P.SESSIONS.glob("session_*.npz"))
        if legacy:
            if coach is None:
                coach = coach_running()
            for f in legacy:
                if not coach and _settled([f], now):
                    out[f.stem] = {"kind": "legacy", "video": None, "files": [str(f)]}
    if P.VIDEO.exists():
        for pat, kind in (("session_*.mp4", "video"), ("raw_*.mkv", "raw")):
            for v in sorted(P.VIDEO.glob(pat)):
                t = v.with_suffix(".times.npy")
                if t.exists() and _settled([v, t], now):
                    e = out.setdefault(v.stem, {"kind": kind, "video": None, "files": []})
                    e["video"] = str(v)
                    e["files"] += [str(v), str(t)]
    return out


def _labels_fp():
    h = hashlib.sha1()
    newest = 0.0
    for f in (P.FRAMES / "labels.json", P.FRAMES / "labels_pseudo.json"):
        try:
            st = f.stat()
        except OSError:
            continue
        h.update(f"{f.name}|{st.st_size}|{st.st_mtime_ns}".encode())
        newest = max(newest, st.st_mtime)
    return h.hexdigest(), newest


def hud_cmd(video):
    return [lab_python(), str(HERE / "hud.py"), "read", str(video)]


def task_cmd(task, *args):
    return [sys.executable, str(pathlib.Path(__file__).resolve()), "--task", task, *map(str, args)]


def scan(catchup=False, now=None, coach=None):
    """one watcher pass: queue the pipeline for each newly closed session, a retrain for changed
    labels, and (catchup) night's whole chain. -> list of what was queued (text)"""
    now = _now() if now is None else now
    st = _read(sessions_file(), {}) or {}
    seen = st.setdefault("sessions", {})
    queued = []
    new = {k: v for k, v in closed_sessions(now, coach).items() if k not in seen}
    for sid, info in new.items():
        jobs = [enqueue("Tag check", "cpu", task_cmd("tag_check", sid), key=f"tag:{sid}", session=sid,
                        why=f"new session {sid}")]
        if info["video"]:
            jobs.append(enqueue("HUD read", "cpu", hud_cmd(info["video"]), key=f"hud:{sid}", session=sid,
                                why=f"new session {sid}"))
        seen[sid] = {"kind": info["kind"], "found": _stamp(now), "jobs": [j["id"] for j in jobs]}
        queued.append(f"session {sid} ({info['kind']})")
    if new or catchup:
        why = "new session(s): " + ", ".join(new) if new else "switched on: catch-up sweep"
        chain = queue_chain(NIGHT_CHAIN, why)
        for sid in new:
            seen[sid]["jobs"] += [j["id"] for j in chain]
        queued.append("night chain (" + why + ")")
    fp, newest = _labels_fp()
    if fp != st.get("labels_fp") and newest and now - newest >= LABELS_DEBOUNCE_S:
        if st.get("labels_fp") is not None and not (new or catchup):
            queue_chain(LABELS_CHAIN, "labels changed")
            queued.append("retrain BladeNet, then RangeNet (labels changed)")
        st["labels_fp"] = fp
    _write(sessions_file(), st)
    return queued


# -------------------------------------------------------------------------- recovery
def kill_tree(pid):
    """end a job's process and its children (DataLoader workers ...). Jobs start in their own process
    group (POSIX) / are ended with taskkill /T (Windows). Only call it for a process you know is the
    job's (same_process), never for a bare pid that may have been reused."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        import signal
        try:
            os.killpg(int(pid), signal.SIGKILL)         # the job's own group (start_new_session)
        except OSError:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
    for _ in range(50):
        if not pid_alive(pid):
            break
        time.sleep(0.1)


def recover(boot=None):
    """At supervisor start (it holds the lock, so no other supervisor watches any job): every job
    still marked running was left by a crash or a reboot. Its process, if still alive, is an orphan
    and is ended (outputs are staged, so that's safe). The job is queued once more; a second
    interruption marks it failed. -> list of notes"""
    boot = boot_time() if boot is None else boot
    notes = []
    for j in load_jobs():
        if j["state"] != "running":
            continue
        rebooted = j.get("boot") is not None and abs(j["boot"] - boot) > 30
        if not rebooted and same_process(j.get("pid"), j.get("pid_start")):
            kill_tree(j["pid"])               # still the job's own process (not a reused pid): end it
        j["interruptions"] = j.get("interruptions", 0) + 1
        what = "reboot during " + ("GPU job" if j["kind"] == "gpu" else "job") if rebooted else "supervisor or job crashed"
        j["history"].append({"time": _stamp(), "event": "interrupted", "why": what})
        if j["interruptions"] > MAX_INTERRUPTIONS:
            j["state"], j["result"] = "failed", f"interrupted {j['interruptions']} times ({what}): not retried"
        else:
            j["state"] = "queued"
        j["pid"] = None
        save_job(j)
        notes.append(f"{j['id']}: {what} -> {j['state']}")
    return notes


# --------------------------------------------------------------------------- running
def _runnable(jobs, allow_gpu, gpu_block=None):
    """next job that may start. gpu_block: why GPU jobs can't start now (playing, GPU error) or None"""
    by_id = {j["id"]: j for j in jobs}
    for j in jobs:
        if j["state"] != "queued" or (j["kind"] == "gpu" and (not allow_gpu or gpu_block)):
            continue
        deps = [by_id.get(d) for d in j["deps"]]
        if any(d is not None and d["state"] == "failed" for d in deps):
            j["state"], j["result"] = "failed", "a job it waits for failed"
            save_job(j)
            continue
        if all(d is None or d["state"] == "done" for d in deps):
            return j
    return None


def _skip_by_inputs(j):
    """CPU jobs whose output is already newer than their input are done without running"""
    if j["title"] == "HUD read":
        v = pathlib.Path(j["cmd"][-1])
        out = v.with_suffix(".hud.npz")
        try:
            return out.exists() and out.stat().st_mtime >= v.stat().st_mtime
        except OSError:
            return False
    return False


def run_job(j, boot=None):
    """run one job to its end as a subprocess; the supervisor records the state"""
    boot = boot_time() if boot is None else boot
    stage = P.ALWAYS_STAGE / j["id"]
    stage.mkdir(parents=True, exist_ok=True)
    if _skip_by_inputs(j):
        j.update(state="done", result="skipped: output already up to date", ended=_stamp())
        save_job(j)
        return j
    if j["title"] == "HUD read" and P.is_lfs_pointer(pathlib.Path(j["cmd"][-1])):
        j.update(state="failed", result="video not downloaded (Git LFS pointer): git lfs pull it first",
                 ended=_stamp())
        save_job(j)
        return j
    P.ALWAYS_LOGS.mkdir(parents=True, exist_ok=True)
    log = P.ALWAYS_LOGS / f"{j['id']}.log"
    env = dict(os.environ, AKAYUKI_JOB=j["id"], PYTHONIOENCODING="utf-8")
    t0 = _now()
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"== {_stamp()} {' '.join(j['cmd'])}\n")
        lf.flush()
        proc = subprocess.Popen(j["cmd"], stdout=lf, stderr=subprocess.STDOUT, cwd=str(P.ROOT), env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                start_new_session=(sys.platform != "win32"))
        j.update(state="running", pid=proc.pid, pid_start=proc_start(proc.pid), started=_stamp(t0), boot=boot,
                 attempt=j.get("attempt", 0) + 1)
        save_job(j)
        gpu = j["kind"] == "gpu"
        timed_out, yielded, read_at = False, None, t0 + GPU_READING_AT_S
        while True:
            try:
                code = proc.wait(timeout=PLAY_CHECK_S if gpu else 1.0)
                break
            except subprocess.TimeoutExpired:
                pass
            if _now() - t0 > JOB_LIMIT_S[j["kind"]]:
                timed_out = True
            elif gpu:
                yielded = playing()
                if not yielded and _now() >= read_at and "gpu_reading" not in j:
                    j["gpu_reading"] = gpu_reading()
            if timed_out or yielded or (P.ALWAYS / "STOP").exists():
                kill_tree(proc.pid)               # the job and its children (outputs are staged: safe)
                code = proc.wait()
                break
        if gpu and "gpu_reading" not in j:
            j["gpu_reading"] = gpu_reading()
    res = _read(stage / "result.json") or {}
    minutes = round((_now() - t0) / 60, 2)
    if yielded or (not timed_out and (P.ALWAYS / "STOP").exists() and code not in (EXIT_DONE, EXIT_SKIPPED)):
        why = yielded or "stopped"
        j.update(state="queued", result=f"yielded: {why} (killed after {minutes:.1f} min, queued again)",
                 pid=None, code=None, yielded=j.get("yielded", 0) + 1)
        j["history"].append({"time": _stamp(), "event": "yielded", "why": why})
        save_job(j)
        return j
    if timed_out:
        lim = JOB_LIMIT_S[j["kind"]]
        state, msg = "failed", "killed: over its " + (f"{lim / 60:.0f} min" if lim >= 60 else f"{lim:g} s") + " limit"
    elif code == EXIT_DONE:
        state, msg = "done", res.get("msg", "done")
    elif code == EXIT_SKIPPED:
        state, msg = "done", res.get("msg", "skipped: nothing new")
    else:
        state, msg = "failed", res.get("msg") or f"exit code {code} (see {log.relative_to(P.ROOT).as_posix()})"
        try:          # the error line a crash ends with (not the whole traceback: its file paths say "cuda" too)
            lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            last = lines[-1] if lines else ""
        except OSError:
            last = ""
        if code == EXIT_GPU or (gpu and any(w in last.lower() for w in GPU_ERROR_WORDS)):
            j["gpu_error"] = True
            set_gpu_error(j, res.get("msg") or last)
    j.update(state=state, result=msg, code=code, minutes=minutes, pid=None, ended=_stamp())
    j["history"].append({"time": _stamp(), "event": state, "code": code})
    save_job(j)
    return j


def run_queue(allow_gpu=False, post=print, limit=None):
    """run runnable jobs one at a time until none is left (or `limit` ran)"""
    n = 0
    boot = boot_time()
    told = set()
    while limit is None or n < limit:
        if (P.ALWAYS / "STOP").exists():
            post("STOP file found: stopping")
            break
        block = None
        if HOLD["gpu_error"]:
            block = f"GPU error in {HOLD['gpu_error']['title']}: GPU jobs held until the loop is switched off and on"
        elif allow_gpu:
            block = playing()
        j = _runnable(load_jobs(), allow_gpu, block)
        if j is None:
            if block and block not in told and any(q["state"] == "queued" and q["kind"] == "gpu" for q in load_jobs()):
                post(f"GPU jobs waiting: {block}")
                told.add(block)
            break
        lease = j["kind"] == "gpu"
        if lease and not take_lease(j["id"]):
            post("GPU jobs waiting: another program holds the GPU lease")
            break
        try:
            post(f"== {j['id']} ({j['kind']}): {j['title']}")
            j = run_job(j, boot)
            post(f"   -> {j['state']}: {j['result']}")
        finally:
            if lease:
                release_lease()
        n += 1
    return n


# ---------------------------------------------------------------------------- tasks
def task_tag_check(sid):
    """is the session tagged with game version and control mode (CLAUDE.md)? writes result.json"""
    meta = {}
    for f in (P.SESSIONS / sid / "meta.json", P.VIDEO / f"{sid}.meta.json"):    # recorder v2, raw recording
        if f.exists():
            meta = _read(f, {}) or {}
            break
    else:
        meta = ((_read(P.LEGACY_META, {}) or {}).get("sessions", {}) or {}).get(sid, {}) or {}
    missing = [k for k in ("game_version", "control_mode") if not meta.get(k)]
    msg = ("tagged: game " + str(meta.get("game_version")) + ", " + str(meta.get("control_mode"))
           if not missing else "UNTAGGED (missing " + ", ".join(missing) + "): tag it; from M7 untagged "
           "sessions are held out of training (not enforced yet)")
    job = os.environ.get("AKAYUKI_JOB")
    if job:
        _write(P.ALWAYS_STAGE / job / "result.json", {"title": "Tag check", "msg": msg, "untagged": bool(missing)})
    print(msg)
    return EXIT_DONE


# --------------------------------------------------------------------------- the lock
class AlreadyRunning(RuntimeError):
    pass


class SupervisorLock:
    """one supervisor at a time: reports/always/supervisor.lock with pid + boot time"""

    def __init__(self):
        self.f = P.ALWAYS / "supervisor.lock"

    def __enter__(self):
        P.ALWAYS.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w") as h:
                    h.write(json.dumps({"pid": os.getpid(), "boot": boot_time(), "since": _stamp()}))
                return self
            except FileExistsError:
                old = _read(self.f, {}) or {}
                if pid_alive(old.get("pid")) and abs((old.get("boot") or 0) - boot_time()) <= 30:
                    raise AlreadyRunning(f"another supervisor is running (pid {old.get('pid')})")
                self.f.unlink(missing_ok=True)       # left by a crash or a previous boot
        raise AlreadyRunning("couldn't take reports/always/supervisor.lock")

    def __exit__(self, *a):
        self.f.unlink(missing_ok=True)


# --------------------------------------------------------------------------- status
def status(post=print):
    jobs = load_jobs()
    from collections import Counter
    c = Counter(j["state"] for j in jobs)
    post(f"Jobs: {dict(c) or 'none'}")
    for j in jobs[-15:]:
        post(f"  {j['id']}  [{j['state']}] {j['title']}" + (f" ({j['session']})" if j.get("session") else "")
             + (f": {j.get('result')}" if j.get("result") else ""))
    unt = []
    for j in jobs:
        if j["title"] == "Tag check" and j["state"] == "done":
            r = _read(P.ALWAYS_STAGE / j["id"] / "result.json", {}) or {}
            if r.get("untagged"):
                unt.append(j["session"])
    if unt:
        post("Untagged sessions (please tag; holding them out of training comes in M7): " + ", ".join(unt))


def main(argv=None):
    global FORCE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true", help="one sweep, run what's runnable, exit")
    g.add_argument("--watch", action="store_true", help="sweep every 60 s until Ctrl+C or reports/always/STOP")
    g.add_argument("--status", action="store_true")
    g.add_argument("--task", nargs="+", metavar="ARG", help=argparse.SUPPRESS)
    ap.add_argument("--no-gpu", action="store_true", help="CPU jobs only (GPU jobs stay queued)")
    ap.add_argument("--gpu", action="store_true", help=argparse.SUPPRESS)       # (M2's opt-in; now the default)
    ap.add_argument("--force", action="store_true", help="night steps run even if their inputs haven't changed")
    a = ap.parse_args(argv)
    FORCE = a.force
    if a.task:
        if a.task[0] == "tag_check":
            return task_tag_check(a.task[1])
        raise SystemExit(f"unknown task {a.task[0]}")
    if a.status:
        status()
        return 0
    try:
        with SupervisorLock():
            new_run()
            for n in recover():
                print("recovered:", n)
            first = True
            while True:
                for q in scan(catchup=first):
                    print("queued:", q)
                first = False
                run_queue(allow_gpu=not a.no_gpu)
                if a.once or (P.ALWAYS / "STOP").exists():
                    break
                time.sleep(POLL_S)
    except AlreadyRunning as e:
        print(e)
        return 3
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
