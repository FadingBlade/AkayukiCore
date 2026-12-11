#!/usr/bin/env python3
"""
AKAYUKI launcher: one window for every tool in tools/, bench/ and the reports.

    py akayuki.py                the launcher: the PySide6 one (akayuki_qt.py), or this classic Tk
                                 one when PySide6 can't be found (double-click it; pyw: no console)
    py akayuki.py --classic      this classic Tk launcher
    py akayuki.py --list         print every card and the command it runs
    py akayuki.py --smoke        start every card's tool with --help (no game, no GPU work)
    py akayuki.py --shot F.png   open the classic window, save a picture of it to F.png, close

This file holds the cards (both launchers use them) and the classic window.

Each card runs its tool in the right Python (CLAUDE.md): the live coach in .venv-live
(Python 3.13), training and labelling in .venv-lab (Python 3.15); the health check,
calibration and replay bench let you pick either or both. Output shows in the console on
the right. Stop works like Ctrl+C (the coach then trains and writes its report); press it
again to force-stop. Where a venv is missing (e.g. on the laptop) the launcher's own Python
is used. The launcher itself sends no input to the game; it only starts the tools.
"""
import codecs
import os
import pathlib
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
SITE = TOOLS / "launcher_site"           # sitecustomize.py: the graceful Stop
REPORTS = ROOT / "reports"
WIN = sys.platform == "win32"

# ------------------------------------------------------------------ envs
ENVS = {"live": (".venv-live", "3.13", "live coach + bot"),
        "lab": (".venv-lab", "3.15", "training")}


def env_python(env):
    """(python path, found?) for 'live' / 'lab'. Without .venv-lab (no Python 3.15 on this PC) training
    runs in .venv-live, which has everything the main training tools need; without either venv, this Python."""
    for e in (env, "live"):
        py = ROOT / ENVS[e][0] / ("Scripts/python.exe" if WIN else "bin/python")
        if py.exists():
            return str(py), e == env
    return sys.executable, False


# ------------------------------------------------------------------ options on a card
class Opt:
    label = ""

    def args(self):
        return []

    def smoke_args(self):
        return self.args()


class Flag(Opt):
    """on/off switch that adds args when on"""

    def __init__(self, label, args, default=False, warn=False):
        self.label, self._args, self.default, self.warn = label, list(args), default, warn
        self.var = None

    def args(self):
        return self._args if (self.var.get() if self.var else self.default) else []


class Choice(Opt):
    """segmented choice; each option is (text, args)"""

    def __init__(self, label, options, default=0):
        self.label, self.options, self.default = label, options, default
        self.var = None

    def args(self):
        i = self.var.get() if self.var else self.default
        return list(self.options[i][1])


class Number(Opt):
    """small entry; adds [flag, value] when filled in"""

    def __init__(self, label, flag, default="", width=6, unit=""):
        self.label, self.flag, self.default, self.width, self.unit = label, flag, default, width, unit
        self.var = None

    def args(self):
        v = (self.var.get() if self.var else self.default).strip()
        return [self.flag, v] if v else []


class File(Opt):
    """file picker; the path goes in as a positional arg (or after flag)"""

    def __init__(self, label, types=(("All files", "*.*"),), initial=None, flag=None):
        self.label, self.types, self.initial, self.flag = label, types, initial, flag
        self.var = None

    def value(self):
        return self.var.get().strip() if self.var else ""

    def args(self):
        v = self.value()
        return ([self.flag] if self.flag else []) + [v] if v else []

    def smoke_args(self):
        return ([self.flag] if self.flag else []) + ["X"]


class Card:
    def __init__(self, key, title, desc, script=None, args=(), env="live", needs=(), opts=(),
                 action=None, envs=None):
        self.key, self.title, self.desc = key, title, desc
        self.script, self.base, self.env, self.needs = script, list(args), env, set(needs)
        self.opts, self.action = list(opts), action
        self.envs = envs                 # e.g. ("live", "lab", "both"): pick on the card
        self.env_var = None

    def chosen_env(self):
        return self.env_var.get() if self.env_var else self.env

    def missing(self):
        return [o.label for o in self.opts if isinstance(o, File) and not o.value()]

    def commands(self, smoke=False):
        """[(env, argv)]: one per env ('both' runs live, then lab)"""
        env = self.chosen_env()
        args = self.base + [a for o in self.opts for a in (o.smoke_args() if smoke else o.args())]
        return [(e, [env_python(e)[0], str(ROOT / self.script)] + args)
                for e in (("live", "lab") if env == "both" else (env,))]

    def preview(self):
        env = self.chosen_env()
        args = self.base + [a for o in self.opts for a in o.args()]
        miss = self.missing()
        tail = " ".join(shlex.quote(a) if " " in a else a for a in args)
        if miss:
            tail += f"  <{miss[0].lower()}>"
        who = "live+lab" if env == "both" else env
        return f"[{who}] {self.script} {tail}".rstrip()


# ------------------------------------------------------------------ reports (no process)
def newest(pattern, folder=REPORTS):
    files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime) if folder.exists() else []
    return files[-1] if files else None


def open_path(p):
    if WIN:
        os.startfile(str(p))  # noqa: S606  (opens the file with its usual program)
    else:
        subprocess.Popen(["xdg-open", str(p)])


# ------------------------------------------------------------------ the cards
VIDEO = (("Video", "*.mp4 *.mkv"), ("All files", "*.*"))
GROUPS = [
    ("play", "Play", "戦", "Coach your fights. The live coach runs on .venv-live (Python 3.13).", [
        Card("coach", "Play with the coach",
             "Roblox open. Reads your fight, records it, then trains and writes a report. "
             "F10 or Stop ends the session.",
             "tools/akayuki_coach.py", env="live", needs={"game"},
             opts=[Choice("GPU use", [("light", ["--gpu", "light"]), ("full", ["--gpu", "full"])]),
                   Choice("Sword finder", [("YOLO (new)", ["--sword", "yolo"]), ("BladeNet (old)", ["--sword", "bladenet"])]),
                   # CLAUDE.md: every session is tagged with its control mode (legacy_meta.json / meta.json)
                   Choice("Control mode", [("not set", []), ("free (no lock-on)", ["--control-mode", "free"]),
                                           ("lock-on", ["--control-mode", "lock-on"])]),
                   Flag("Live HUD overlay (dojo / private servers only)", ["--overlay"], warn=True),
                   Flag("Don't save footage", ["--no-video"]),
                   Flag("Don't save frames for labelling", ["--no-collect"]),
                   Flag("Record only, skip training", ["--no-train"]),
                   Number("Auto-stop after", "--minutes", unit="min")]),
        Card("demo", "HUD demo",
             "The coach's HUD with fake data for 20 s. No game needed.",
             "tools/akayuki_coach.py", ["--demo"], env="live"),
        Card("preview", "HUD over a screenshot",
             "Draws the HUD over a screenshot you pick and saves a PNG. No game needed.",
             "tools/akayuki_coach.py", env="live",
             opts=[File("Screenshot", (("Images", "*.png *.jpg"), ("All files", "*.*")),
                        initial=ROOT / "assets" / "calib", flag="--preview")]),
        Card("laptop_play", "Laptop mode",
             "On the laptop: plays with the desktop's FP16 ONNX models on DirectML; never trains.",
             "tools/akayuki_coach.py", ["--laptop"], env="live", needs={"game", "laptop"},
             opts=[Flag("Don't save footage", ["--no-video"]),
                   Number("Auto-stop after", "--minutes", unit="min")]),
    ]),
    ("train", "Label & train", "研", "Teach BladeNet, RangeNet and the coach. Training runs on .venv-lab (Python 3.15).", [
        Card("label", "Sword labeller",
             "Label swords, distances or a tracking clip. Hardest frames first; T in the labeller retrains.",
             "tools/akayuki_label.py", env="lab",
             opts=[Choice("Mode", [("swords", []), ("distance (N/M/F)", ["--distance"]),
                                   ("tracking clip", ["--clip"])]),
                   Choice("Order", [("hardest", []), ("newest", ["--newest"]), ("oldest", ["--oldest"])]),
                   Flag("Also show frames you already confirmed", ["--review"])]),
        Card("pose_label", "Pose labeller",
             "Label fighters for the pose model: box, blade type, 7 points, one fighter at a time. "
             "Enter = frame done; F1 lists the keys.",
             "pose/label_tool.py", env="lab",
             opts=[Choice("Frames", [("full set", ["data/pose/frames"]),
                                     ("trial set", ["data/pose_trial/frames"])])]),
        Card("bn_train", "BladeNet: train", "Retrain the sword finder after labelling.",
             "tools/akayuki_bladenet.py", ["train"], env="lab", needs={"gpu"},
             opts=[Flag("Ignore self-training labels", ["--no-pseudo"]),
                   Number("Epochs", "--epochs", width=5)]),
        Card("bn_check", "BladeNet: check", "How good is BladeNet on held-out frames.",
             "tools/akayuki_bladenet.py", ["check"], env="lab"),
        Card("bn_self", "BladeNet: self-train",
             "Labels extra frames from your session videos (only confident, steady finds).",
             "tools/akayuki_bladenet.py", ["selftrain"], env="lab", needs={"gpu"}),
        Card("tracking", "Tracking test",
             "Cut a clip from the latest session video, label it (labeller, tracking clip), then score it.",
             "tools/akayuki_bladenet.py", env="lab",
             opts=[Choice("Step", [("cut clip", ["clip"]), ("score", ["trackcheck"])])]),
        Card("reread", "Re-read old sessions", "Redo old sessions from their footage with the current BladeNet.",
             "tools/akayuki_reread.py", env="lab", needs={"gpu"},
             opts=[Flag("Also sessions already read with this BladeNet", ["--all"])]),
        Card("range", "RangeNet: enemy distance", "Build samples from the depth teacher, train, or check.",
             "tools/akayuki_range.py", env="lab", needs={"gpu"},
             opts=[Choice("Step", [("data", ["data"]), ("train", ["train"]), ("check", ["check"])])]),
        Card("depth", "Depth teacher", "The depth model that teaches RangeNet: label or check.",
             "tools/akayuki_depth.py", env="lab", needs={"gpu"},
             opts=[Choice("Step", [("label", ["label"]), ("check", ["check"])])]),
        Card("train_only", "Retrain the coach", "Retrain the coach and sword model without playing.",
             "tools/akayuki_coach.py", ["--train-only"], env="lab", needs={"gpu"}),
        Card("night", "Night school",
             "Re-read, self-label, retrain everything, rebuild the laptop bundle. New models only when at least as good.",
             "tools/akayuki_night.py", env="lab", needs={"gpu"},
             opts=[Choice("Do", [("run now", []), ("print nightly task", ["--schedule"])]),
                   Flag("Quick (skip BladeNet retraining)", ["--quick"]),
                   Number("Delete footage except newest", "--keep-videos", width=4, unit="sessions")]),
    ]),
    ("check", "Check", "検", "Health check, calibration and the replay bench. Pick the Python, or both.", [
        Card("health", "Health check", "Every module, BladeNet, labels, models, sessions, laptop bundle, disk.",
             "tools/akayuki_check.py", env="live", envs=("live", "lab", "both"),
             opts=[Choice("Run", [("quick", ["--quick"]), ("full", []), ("profile coach", ["--profile"])])]),
        Card("calib", "Vision calibration", "The 15 calibration screenshots against expected.json.",
             "tools/akayuki_vision.py", ["--calib"], env="live", envs=("live", "lab", "both")),
        Card("bench", "Replay bench", "Times every stage on a recorded clip (p50 / p95). Design 12.1.",
             "bench/replay_bench.py", env="live", envs=("live", "lab", "both"), needs={"gpu"},
             opts=[File("Video", VIDEO, initial=ROOT / "data" / "video"),
                   Flag("Also time the parts of FrameReader.read", ["--split"]),
                   Number("Only the first", "--limit", unit="frames")]),
        Card("dot", "Aim dot calibration",
             "Learns YOUR aim dot's colours (never assumed). Roblox borderless, dot visible: move the mouse "
             "slowly in big circles. Again whenever you change the dot. Reads the screen, sends nothing.",
             "tools/akayuki_dot_calib.py", env="live", needs={"game"},
             opts=[Choice("Do", [("calibrate", ["--live"]), ("check", ["--check"]),
                                 ("self-test (no game)", ["--selftest"])]),
                   Number("For", "--seconds", default="6", width=4, unit="s")]),
        Card("record", "Record a raw clip", "Native-resolution clip of the game for the bench (task 1c).",
             "bench/record_raw.py", env="live", needs={"game"},
             opts=[Number("Seconds", "--seconds", default="120", width=5),
                   Flag("I play with lock-on (Q)", ["--lock-on"]),
                   Choice("Smaller copy", [("none", []), ("crf14", ["--shrink", "crf14"])])]),
    ]),
    ("laptop", "Laptop", "携", "Play on the laptop, train on the desktop.", [
        Card("lt_export", "Export laptop bundle",
             "Desktop: FP16 ONNX models + dist/akayuki_laptop_bundle.zip.",
             "tools/akayuki_laptop.py", ["export"], env="lab"),
        Card("lt_check", "Check DirectML", "Laptop: is DirectML working, and how fast is everything.",
             "tools/akayuki_laptop.py", ["check"], env="live", needs={"laptop"}),
        Card("lt_pack", "Pack sessions", "Laptop: zip what outbox/ recorded to send to the desktop.",
             "tools/akayuki_laptop.py", ["pack"], env="live", needs={"laptop"}),
        Card("lt_import", "Import from laptop", "Desktop: add sessions sent back from the laptop.",
             "tools/akayuki_laptop.py", ["import"], env="lab",
             opts=[File("Sessions zip", (("Zip", "*.zip"), ("All files", "*.*")), initial=ROOT / "dist"),
                   Flag("Then re-read, retrain and re-export (GPU)", ["--train"])]),
    ]),
    ("reports", "Reports", "記", "What the coach and night school wrote.", [
        Card("rep_latest", "Latest session report", "The newest reports/report_*.md.",
             action=lambda: newest("report_*.md")),
        Card("rep_night", "Latest night-school report", "The newest reports/night/night_*.md.",
             action=lambda: newest("night_*.md", REPORTS / "night")),
        Card("rep_profile", "Latest flame graph", "From the health check's profile mode.",
             action=lambda: newest("profile_*.html", REPORTS / "profiles")),
        Card("rep_folder", "Reports folder", "Open reports/ in Explorer.", action=lambda: REPORTS),
    ]),
]
ALL_CARDS = [c for g in GROUPS for c in g[4]]
NEEDS_TEXT = {"game": "NEEDS GAME", "gpu": "GPU", "laptop": "LAPTOP"}


# ------------------------------------------------------------------ jobs (running tools)
CLOSE_WAIT_S = 60        # closing the launcher: ask again after this long whether to keep waiting


def finish_jobs(live, pump, ask_more):
    """Closing the launcher with tools running: stop them like Ctrl+C, then WAIT while they finish what they do
    after Ctrl+C (the coach saves the session, retrains and writes the report: often minutes). Every
    CLOSE_WAIT_S seconds ask_more() is asked; only "no" force-stops (taskkill /T /F). pump() keeps the window
    drawn. The old code force-killed after a fixed 20 s, which cut off the training and the report."""
    for j in live:
        Runner.stop(j)

    def alive():
        return [j for j in live if j.proc is not None and j.proc.poll() is None]
    while alive():
        deadline = time.time() + CLOSE_WAIT_S
        while alive() and time.time() < deadline:
            pump()
            time.sleep(0.1)
        if alive() and not ask_more():
            break
    for j in alive():
        Runner.stop(j, force=True)


class Job:
    _n = 0

    def __init__(self, card, cmds):
        Job._n += 1
        self.id, self.card, self.cmds = Job._n, card, cmds
        self.title = card.title
        self.status = "starting"
        self.proc = None
        self.chunks = []                 # everything printed (for re-showing)
        self.size = 0
        self.t0 = time.time()
        self.t1 = None
        self.rc = None
        self.stop_file = pathlib.Path(tempfile.gettempdir()) / f"akayuki_stop_{os.getpid()}_{self.id}"
        self.stopping = False

    def elapsed(self):
        s = int((self.t1 or time.time()) - self.t0)
        return f"{s // 60}:{s % 60:02d}"


class Runner:
    """starts jobs, reads their output on threads, hands it to the UI through a queue"""

    def __init__(self):
        self.q = queue.Queue()

    def start(self, job):
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job):
        rc = -1
        try:
            rc = self._run_cmds(job)
        except Exception as e:  # noqa: BLE001  (the job must always end: never stuck in "starting")
            self.q.put((job, "text", f"Launcher error: {type(e).__name__}: {e}\n", "bad"))
        finally:
            job.stop_file.unlink(missing_ok=True)
            self.q.put((job, "done", rc, None))

    def _run_cmds(self, job):
        rc = 0
        for i, (env, argv) in enumerate(job.cmds):
            if job.stopping:
                break
            py, found = env_python(env)
            # a file picked outside the project (e.g. "...\\Akayuki AI old\\x.mp4") starts with ROOT's text but
            # isn't inside it: relative_to raised and the job hung in "starting" (audit 11 Dec, L3)
            shown = [pathlib.Path(a).relative_to(ROOT).as_posix() if pathlib.Path(a).is_relative_to(ROOT) else a
                     for a in argv[1:]]
            head = f"$ {env} {ENVS[env][1]} › {' '.join(shown)}\n"
            if not found:
                head = f"({ENVS[env][0]} not found: using {py})\n" + head
            self.q.put((job, "text", ("\n" if i else "") + head, "cmd"))
            env_vars = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                            AKAYUKI_STOP_FILE=str(job.stop_file),
                            PYTHONPATH=os.pathsep.join([str(SITE)] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
            try:
                job.stop_file.unlink(missing_ok=True)
                job.proc = subprocess.Popen(argv, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_vars,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if WIN else 0)
            except OSError as e:
                self.q.put((job, "text", f"Could not start: {e}\n", "bad"))
                rc = -1
                break
            if job.stopping:                       # Stop pressed while it was starting (audit L6)
                job.stop_file.write_text("stop")
            self.q.put((job, "status", "running", None))
            dec = codecs.getincrementaldecoder("utf-8")("replace")
            fd = job.proc.stdout.fileno()
            while True:
                try:
                    b = os.read(fd, 8192)
                except OSError:
                    b = b""
                if not b:
                    break
                self.q.put((job, "text", dec.decode(b), None))
            rc = job.proc.wait()
            if rc != 0:
                break
        return rc

    @staticmethod
    def stop(job, force=False):
        job.stopping = True
        if job.proc is None or job.proc.poll() is not None:
            return
        if not force:
            job.stop_file.write_text("stop")       # -> KeyboardInterrupt in the tool, like Ctrl+C
            return
        if WIN:
            subprocess.run(["taskkill", "/PID", str(job.proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            job.proc.kill()


# ------------------------------------------------------------------ CLI modes
def cli_list():
    for key, name, _k, _d, cards in GROUPS:
        print(f"\n== {name}")
        for c in cards:
            if c.action:
                print(f"  {c.title:32s} opens {c.action() or '(nothing yet)'}")
                continue
            for env, argv in c.commands():
                print(f"  {c.title:32s} [{env} {ENVS[env][1]}{'' if env_python(env)[1] else ' MISSING'}] "
                      f"{' '.join(argv[1:]).replace(str(ROOT) + os.sep, '')}"
                      + (f"   (needs: {', '.join(sorted(c.needs))})" if c.needs else ""))


def cli_smoke():
    """every card's command (all choice options) with --help, through the same Runner as the UI"""
    import itertools
    runner, jobs = Runner(), []
    for c in ALL_CARDS:
        if c.action:
            p = c.action()
            print(f"{'ok' if p is None or p.exists() else 'FAIL':4s} {c.title}: opens {p}")
            continue
        for o in c.opts:                 # every switch on, every number filled in
            if isinstance(o, Flag):
                o.default = True
            elif isinstance(o, Number):
                o.default = o.default or "1"
        choices = [o for o in c.opts if isinstance(o, Choice)]
        combos = itertools.product(*[range(len(o.options)) for o in choices]) if choices else [()]
        seen = set()
        for combo in combos:
            for o, i in zip(choices, combo):
                o.default = i
            for env in ((c.envs[:2]) if c.envs else (c.env,)):
                c.env = env
                cmds = [(e, a + ["--help"]) for e, a in c.commands(smoke=True)]
                k = tuple(map(tuple, (a[1:] for _, a in cmds)))
                if (env, k) in seen:
                    continue
                seen.add((env, k))
                jobs.append(Job(c, cmds))
    todo = list(jobs)
    for _ in range(min(6, len(todo))):   # a few at a time: each one starts a Python + PyTorch
        runner.start(todo.pop(0))
    done, fails = 0, 0
    out = {}
    while done < len(jobs):
        job, kind, val, _ = runner.q.get()
        if kind == "text":
            out.setdefault(job.id, []).append(val)
        elif kind == "done":
            done += 1
            if todo:
                runner.start(todo.pop(0))
            txt = "".join(out.get(job.id, []))
            ok = val == 0 and "usage:" in txt
            fails += not ok
            env, argv = job.cmds[0]
            print(f"{'ok' if ok else 'FAIL':4s} [{env}] {job.title}: {' '.join(argv[2:])}")
            if not ok:
                print("     " + txt.strip().replace("\n", "\n     ")[-1500:])
    print(f"\n{len(jobs) - fails}/{len(jobs)} commands start and parse their options")
    return 1 if fails else 0


# ------------------------------------------------------------------ UI
# palette from the coach HUD (tools/akayuki_coach.py): sumi ink, snow-paper text, aged gold, vermilion
INK, INK2, PANEL, PANEL_HI = "#0d0b0e", "#141115", "#1a1619", "#221d21"
LINE, LINE_HI = "#2c2529", "#6b5a3a"
GOLD, GOLD_D = "#d8b66a", "#6b5a3a"
RED, RED_HI, RED_D = "#c8323c", "#e04450", "#5a1a20"
TEXT, DIM = "#f3ede2", "#a09688"
GOOD, BAD, WARN, INFO = "#8fd9ae", "#ff5a63", "#f0a85a", "#9cc3e6"
ANSI = {"31": "bad", "91": "bad", "32": "good", "92": "good", "33": "warn", "93": "warn",
        "34": "info", "94": "info", "36": "info", "96": "info", "0": None, "": None, "39": None}
WORDS = {"PASS": "good", "ok": "good", "OK": "good", "WARN": "warn", "FAIL": "bad", "ERROR": "bad"}
WORD_RE = re.compile(r"(PASS|ok|OK|WARN|FAIL|ERROR)\b")
ANSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")


def run_ui(shot=None):
    import tkinter as tk
    from tkinter import filedialog, ttk, font as tkfont

    if WIN:
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.title("AKAYUKI · 赤雪 · launcher")
    root.configure(bg=INK)
    S = root.winfo_fpixels("1i") / 96.0       # screen scale (pixels per 96-dpi pixel)

    def px(v):
        return int(round(v * S))

    root.geometry(f"{px(1640)}x{px(940)}")
    root.minsize(px(1000), px(620))
    fams = set(tkfont.families())
    UI = next((f for f in ("Segoe UI", "Helvetica") if f in fams), "TkDefaultFont")
    UIB = next((f for f in ("Segoe UI Semibold", UI) if f in fams), UI)
    JP = next((f for f in ("Yu Mincho", "MS Mincho", "Yu Gothic UI", "Meiryo") if f in fams), UI)
    MONO = next((f for f in ("Consolas", "Cascadia Mono", "Courier New") if f in fams), "TkFixedFont")
    st = ttk.Style(root)
    st.theme_use("clam")
    for o in ("Vertical", "Horizontal"):
        st.configure(f"Ink.{o}.TScrollbar", background=PANEL_HI, troughcolor=INK2, bordercolor=INK2,
                     arrowcolor=DIM, lightcolor=PANEL_HI, darkcolor=PANEL_HI, gripcount=0, arrowsize=px(10))
        st.map(f"Ink.{o}.TScrollbar", background=[("active", GOLD_D)])
    runner = Runner()
    jobs = []
    state = {"group": GROUPS[0][0], "job": None, "cr": False}
    card_btns = {}                        # card key -> (button, card)

    # ---- small widgets ----
    def button(parent, text, cmd, kind="red", size=10, padx=14, pady=5):
        colors = {"red": (RED, RED_HI, TEXT), "ghost": (PANEL_HI, LINE, TEXT),
                  "gold": (GOLD_D, GOLD, INK), "stop": ("#3a1418", RED, TEXT)}
        bg, hi, fg = colors[kind]
        b = tk.Label(parent, text=text, bg=bg, fg=fg, font=(UIB, size), padx=px(padx), pady=px(pady),
                     cursor="hand2")
        b._colors = (bg, hi, fg)
        b.bind("<Enter>", lambda e: b.configure(bg=b._colors[1]))
        b.bind("<Leave>", lambda e: b.configure(bg=b._colors[0]))
        b.bind("<Button-1>", lambda e: cmd())
        return b

    def restyle(b, text, kind):
        colors = {"red": (RED, RED_HI, TEXT), "stop": ("#3a1418", RED, TEXT), "ghost": (PANEL_HI, LINE, TEXT)}
        b._colors = colors[kind]
        b.configure(text=text, bg=b._colors[0], fg=b._colors[2])

    def toggle(parent, var, on_change, bg):
        w, h = px(34), px(18)
        c = tk.Canvas(parent, width=w, height=h, bg=bg, highlightthickness=0, cursor="hand2")

        def draw(*_):
            c.delete("all")
            on = bool(var.get())
            r = h // 2
            fill = RED if on else LINE
            c.create_oval(0, 0, h, h, fill=fill, outline=fill)
            c.create_oval(w - h, 0, w, h, fill=fill, outline=fill)
            c.create_rectangle(r, 0, w - r, h, fill=fill, outline=fill)
            x = w - r if on else r
            c.create_oval(x - r + px(3), px(3), x + r - px(3), h - px(3), fill=TEXT if on else DIM, outline="")

        c.bind("<Button-1>", lambda e: (var.set(not var.get()), draw(), on_change()))
        draw()
        return c

    def segmented(parent, labels, var, on_change, bg):
        f = tk.Frame(parent, bg=LINE, padx=1, pady=1)
        cells = []

        def paint():
            for i, l in enumerate(cells):
                sel = i == var.get()
                l.configure(bg=RED if sel else PANEL2_of(bg), fg=TEXT if sel else DIM)

        for i, t in enumerate(labels):
            l = tk.Label(f, text=t, font=(UI, 9), padx=px(9), pady=px(2), cursor="hand2")
            l.pack(side="left", padx=(0 if i == 0 else 1, 0))
            l.bind("<Button-1>", lambda e, i=i: (var.set(i), paint(), on_change()))
            cells.append(l)
        paint()
        return f

    def PANEL2_of(bg):
        return INK2 if bg == PANEL else PANEL

    def badge(parent, text, fg, bg):
        return tk.Label(parent, text=text, fg=fg, bg=bg, font=(UIB, 7), padx=px(6), pady=0,
                        highlightthickness=1, highlightbackground=fg)

    # ---- header: steel blossom, title, env status ----
    hdr = tk.Canvas(root, height=px(84), bg=INK, highlightthickness=0)
    hdr.pack(fill="x", side="top")

    def draw_header(_e=None):
        import math
        hdr.delete("all")
        W, H = hdr.winfo_width(), px(84)
        # a blade drawn along the bottom edge: gold spine fading out, red edge
        steps = 60
        for i in range(steps):
            x0, x1 = px(24) + (W - px(48)) * i / steps, px(24) + (W - px(48)) * (i + 1) / steps
            a = 1 - abs(i - steps * 0.3) / (steps * 0.75)
            a = max(0.0, min(1.0, a))
            g = tuple(int(int(GOLD[k:k + 2], 16) * a + int(INK[k:k + 2], 16) * (1 - a)) for k in (1, 3, 5))
            hdr.create_line(x0, H - px(10), x1, H - px(10), fill="#%02x%02x%02x" % g, width=max(1, px(1)))
        hdr.create_line(px(24), H - px(8), px(24) + (W - px(48)) * 0.45, H - px(8), fill=RED_D, width=1)
        # blossom: five petals (vermilion) with a gold heart
        cx, cy, R = px(52), px(40), px(20)
        for k in range(5):
            ang = -math.pi / 2 + k * 2 * math.pi / 5
            pts = [cx, cy]
            for t in range(0, 25):
                u = t / 24
                # petal: widest in the middle, with the small notch at the tip of a cherry petal
                d = R * (0.15 + 0.85 * math.sin(math.pi * u) ** 0.6) * (1 - 0.22 * math.exp(-((u - 0.5) * 9) ** 2))
                a2 = ang + (u - 0.5) * 1.15
                pts += [cx + d * math.cos(a2), cy + d * math.sin(a2)]
            hdr.create_polygon(pts, fill=RED, outline=RED_D, smooth=True)
        hdr.create_oval(cx - px(5), cy - px(5), cx + px(5), cy + px(5), fill=GOLD, outline=GOLD_D)
        hdr.create_text(px(86), px(30), text="A K A Y U K I", anchor="w", fill=TEXT, font=(UIB, 20))
        hdr.create_text(px(88), px(58), text="赤雪   steel blossoms red  ·  coach launcher", anchor="w",
                        fill=GOLD, font=(JP, 10))
        x = W - px(24)
        for env in ("lab", "live"):
            name, ver, what = ENVS[env]
            ok = env_python(env)[1]
            t = f"{env.upper()}  {ver}  {what}"
            item = hdr.create_text(x, px(36), text=t, anchor="e", fill=TEXT if ok else DIM, font=(UI, 9))
            bx = hdr.bbox(item)
            hdr.create_oval(bx[0] - px(14), px(32), bx[0] - px(6), px(40), fill=GOOD if ok else BAD, outline="")
            hdr.create_text(bx[2], px(54), text=name + ("" if ok else "  missing"), anchor="e",
                            fill=DIM, font=(MONO, 8))
            x = bx[0] - px(36)

    hdr.bind("<Configure>", draw_header)

    body = tk.PanedWindow(root, orient="horizontal", bg=INK, sashwidth=px(6), bd=0, sashrelief="flat")
    body.pack(fill="both", expand=True, padx=px(14), pady=(px(6), px(14)))

    # ---- left: nav + cards ----
    left = tk.Frame(body, bg=INK)
    nav = tk.Frame(left, bg=INK, width=px(168))
    nav.pack(side="left", fill="y", padx=(0, px(10)))
    nav.pack_propagate(False)
    nav_items = {}

    def select_group(key):
        state["group"] = key
        for k, (row, bar, kan, lab) in nav_items.items():
            on = k == key
            bg = PANEL if on else INK
            for w in (row, kan, lab):
                w.configure(bg=bg)
            bar.configure(bg=RED if on else INK)
            kan.configure(fg=RED if on else GOLD_D)
            lab.configure(fg=TEXT if on else DIM)
        build_cards()

    for key, name, kanji, _d, cards in GROUPS:
        row = tk.Frame(nav, bg=INK, cursor="hand2")
        row.pack(fill="x", pady=(0, px(4)))
        bar = tk.Frame(row, bg=INK, width=px(3))
        bar.pack(side="left", fill="y")
        kan = tk.Label(row, text=kanji, font=(JP, 16), bg=INK, fg=GOLD_D, padx=px(10), pady=px(6))
        kan.pack(side="left")
        lab = tk.Label(row, text=f"{name}", font=(UIB, 11), bg=INK, fg=DIM, anchor="w")
        lab.pack(side="left", fill="x", expand=True)
        for w in (row, kan, lab):
            w.bind("<Button-1>", lambda e, k=key: select_group(k))
        nav_items[key] = (row, bar, kan, lab)
    tk.Label(nav, text="F10 stops the coach.\nStop here = Ctrl+C:\nit still trains and\nwrites its report.",
             bg=INK, fg=GOLD_D, font=(UI, 8), justify="left").pack(side="bottom", anchor="w", padx=px(10))

    cards_wrap = tk.Frame(left, bg=INK)
    cards_wrap.pack(side="left", fill="both", expand=True)
    canvas = tk.Canvas(cards_wrap, bg=INK, highlightthickness=0)
    sb = ttk.Scrollbar(cards_wrap, orient="vertical", command=canvas.yview, style="Ink.Vertical.TScrollbar")
    canvas.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(canvas, bg=INK)
    win_id = canvas.create_window(0, 0, window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win_id, width=e.width), relayout(e.width)))

    def wheel(e):
        if canvas.winfo_containing(e.x_root, e.y_root) and str(canvas.winfo_containing(e.x_root, e.y_root)).startswith(str(canvas)):
            canvas.yview_scroll(int(-e.delta / 120) or (1 if e.num == 5 else -1 if e.num == 4 else 0), "units")
    root.bind_all("<MouseWheel>", wheel)

    grid_state = {"cols": 0, "frames": []}

    def relayout(width=None):
        width = width or canvas.winfo_width()
        cols = 2 if width > px(820) else 1
        frames = grid_state["frames"]
        for i, f in enumerate(frames):
            f.grid(row=1 + i // cols, column=i % cols, sticky="nsew", padx=(0, px(10)), pady=(0, px(10)))
        for c in range(2):
            inner.grid_columnconfigure(c, weight=1 if c < cols else 0, uniform="cards" if c < cols else "")
        grid_state["cols"] = cols

    def build_cards():
        for w in inner.winfo_children():
            w.destroy()
        card_btns.clear()
        g = next(g for g in GROUPS if g[0] == state["group"])
        head = tk.Frame(inner, bg=INK)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, px(10)))
        tk.Label(head, text=g[2], font=(JP, 26), bg=INK, fg=RED).pack(side="left", padx=(0, px(10)))
        hb = tk.Frame(head, bg=INK)
        hb.pack(side="left", fill="x")
        tk.Label(hb, text=g[1].upper(), font=(UIB, 14), bg=INK, fg=TEXT, anchor="w").pack(anchor="w")
        tk.Label(hb, text=g[3], font=(UI, 9), bg=INK, fg=DIM, anchor="w").pack(anchor="w")
        grid_state["frames"] = [make_card(inner, c) for c in g[4]]
        relayout()
        canvas.yview_moveto(0)

    def make_card(parent, card):
        f = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE, padx=px(14), pady=px(12))
        f.bind("<Enter>", lambda e: f.configure(highlightbackground=GOLD_D))
        f.bind("<Leave>", lambda e: f.configure(highlightbackground=LINE))
        top = tk.Frame(f, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=card.title, font=(UIB, 12), bg=PANEL, fg=TEXT, anchor="w").pack(side="left")
        bf = tk.Frame(top, bg=PANEL)
        bf.pack(side="right")
        for n in ("game", "laptop", "gpu"):
            if n in card.needs:
                badge(bf, NEEDS_TEXT[n], RED if n == "game" else (INFO if n == "laptop" else DIM), PANEL
                      ).pack(side="right", padx=(px(4), 0))
        if card.script and not card.envs:
            ok = env_python(card.env)[1]
            badge(bf, f"{card.env.upper()} {ENVS[card.env][1]}", GOLD if ok else BAD, PANEL
                  ).pack(side="right", padx=(px(4), 0))
        desc = tk.Label(f, text=card.desc, font=(UI, 9), bg=PANEL, fg=DIM, anchor="w", justify="left")
        desc.pack(fill="x", pady=(px(4), px(8)))
        desc.bind("<Configure>", lambda e: desc.configure(wraplength=max(px(200), e.width)))

        bottom = tk.Frame(f, bg=PANEL)
        prev = tk.Label(bottom, font=(MONO, 8), bg=PANEL, fg=GOLD_D, anchor="w", justify="left")

        def changed():
            if card.script:
                prev.configure(text=card.preview())

        def opt_row(label):
            r = tk.Frame(f, bg=PANEL)
            r.pack(fill="x", pady=px(2))
            tk.Label(r, text=label, font=(UI, 9), bg=PANEL, fg=TEXT, anchor="w").pack(side="left")
            return r

        if card.envs:
            card.env_var = card.env_var or tk.StringVar(value=card.env)
            r = opt_row("Python")
            iv = tk.IntVar(value=card.envs.index(card.env_var.get()))
            labels = [f"{e} {ENVS[e][1]}" if e in ENVS else "both" for e in card.envs]

            def env_changed(iv=iv):
                card.env_var.set(card.envs[iv.get()])
                changed()
            segmented(r, labels, iv, env_changed, PANEL).pack(side="right")
        for o in card.opts:
            if isinstance(o, Flag):
                o.var = o.var or tk.BooleanVar(value=o.default)
                r = opt_row(o.label)
                if o.warn:
                    r.winfo_children()[0].configure(fg=WARN)
                toggle(r, o.var, changed, PANEL).pack(side="right")
            elif isinstance(o, Choice):
                o.var = o.var or tk.IntVar(value=o.default)
                r = opt_row(o.label)
                segmented(r, [t for t, _ in o.options], o.var, changed, PANEL).pack(side="right")
            elif isinstance(o, Number):
                o.var = o.var or tk.StringVar(value=o.default)
                r = opt_row(o.label)
                if o.unit:
                    tk.Label(r, text=o.unit, font=(UI, 8), bg=PANEL, fg=DIM).pack(side="right", padx=(px(4), 0))
                e = tk.Entry(r, textvariable=o.var, width=o.width, bg=INK2, fg=TEXT, insertbackground=GOLD,
                             relief="flat", font=(MONO, 9), justify="right", highlightthickness=1,
                             highlightbackground=LINE, highlightcolor=GOLD_D)
                e.pack(side="right")
                o.var.trace_add("write", lambda *a: changed())
            elif isinstance(o, File):
                o.var = o.var or tk.StringVar(value="")
                r = opt_row(o.label)

                def pick(o=o):
                    p = filedialog.askopenfilename(parent=root, filetypes=o.types,
                                                   initialdir=str(o.initial) if o.initial and o.initial.exists() else str(ROOT))
                    if p:
                        o.var.set(str(pathlib.Path(p)))
                button(r, "Choose…", pick, "ghost", size=8, padx=8, pady=1).pack(side="right")
                fl = tk.Label(r, textvariable=o.var, font=(MONO, 8), bg=PANEL, fg=GOLD, anchor="e")
                fl.pack(side="right", padx=px(6))
                o.var.trace_add("write", lambda *a: changed())
        bottom.pack(fill="x", side="bottom", pady=(px(10), 0))
        if card.script:
            prev.pack(side="left", fill="x", expand=True)
            prev.bind("<Configure>", lambda e: prev.configure(wraplength=max(px(150), e.width)))
            changed()
            b = button(bottom, "Run", lambda: run_card(card), "red")
            b.pack(side="right")
            card_btns[card.key] = b
            j = running_job(card)
            if j:
                restyle(b, "Force stop" if j.stopping else "■  Stop", "stop")
        else:
            p = card.action()
            tk.Label(bottom, text=(p.relative_to(ROOT).as_posix() if p else "nothing yet"), font=(MONO, 8),
                     bg=PANEL, fg=GOLD_D, anchor="w").pack(side="left")
            b = button(bottom, "Open", lambda: open_card(card), "gold")
            b.pack(side="right")
        return f

    # ---- right: console ----
    right = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
    body.add(left, minsize=px(560), stretch="always")
    body.add(right, minsize=px(360), width=px(640), stretch="never")
    ch = tk.Frame(right, bg=PANEL, padx=px(12), pady=px(10))
    ch.pack(fill="x")
    tk.Label(ch, text="CONSOLE", font=(UIB, 10), bg=PANEL, fg=GOLD).pack(side="left")
    tk.Label(ch, text="  出力", font=(JP, 10), bg=PANEL, fg=GOLD_D).pack(side="left")
    clear_b = button(ch, "Clear finished", lambda: clear_finished(), "ghost", size=8, padx=8, pady=1)
    clear_b.pack(side="right")
    runs = tk.Frame(right, bg=PANEL, padx=px(12))
    runs.pack(fill="x")
    jt = tk.Frame(right, bg=PANEL, padx=px(12), pady=px(6))
    jt.pack(fill="x")
    job_title = tk.Label(jt, text="Nothing running yet. Pick a card and press Run.", font=(UIB, 10),
                         bg=PANEL, fg=TEXT, anchor="w")
    job_title.pack(side="left", fill="x", expand=True)
    stop_b = button(jt, "■  Stop", lambda: stop_selected(), "stop", size=9, padx=10, pady=2)
    tf = tk.Frame(right, bg=INK2)
    tf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(12)))
    out = tk.Text(tf, bg=INK2, fg=TEXT, insertbackground=GOLD, relief="flat", font=(MONO, 9), wrap="none",
                  padx=px(10), pady=px(8), state="disabled", highlightthickness=0, borderwidth=0)
    osb = ttk.Scrollbar(tf, orient="vertical", command=out.yview, style="Ink.Vertical.TScrollbar")
    hsb = ttk.Scrollbar(tf, orient="horizontal", command=out.xview, style="Ink.Horizontal.TScrollbar")
    out.configure(yscrollcommand=osb.set, xscrollcommand=hsb.set)
    hsb.pack(side="bottom", fill="x")
    osb.pack(side="right", fill="y")
    out.pack(side="left", fill="both", expand=True)
    for tag, col in (("good", GOOD), ("bad", BAD), ("warn", WARN), ("info", INFO), ("cmd", GOLD), ("dim", DIM)):
        out.tag_configure(tag, foreground=col)
    out.tag_configure("cmd", font=(MONO, 9, "bold"))

    # ---- jobs ----
    def running_job(card):
        return next((j for j in jobs if j.card is card and j.status in ("starting", "running", "stopping")), None)

    def run_card(card):
        j = running_job(card)
        if j:
            Runner.stop(j, force=j.stopping)
            if not j.stopping or j.proc is None:
                pass
            j.status = "stopping"
            refresh_card(card)
            refresh_runs()
            return
        miss = card.missing()
        if miss:
            show_note(f"{card.title}: choose a file first ({miss[0]}).")
            return
        j = Job(card, card.commands())
        jobs.append(j)
        state["job"] = j
        runner.start(j)
        render_job()
        refresh_card(card)
        refresh_runs()

    def open_card(card):
        p = card.action()
        if p is None or not p.exists():
            show_note(f"{card.title}: nothing yet.")
            return
        open_path(p)
        if p.suffix == ".md":            # also show it here
            j = Job(card, [])
            j.status, j.rc, j.t1 = "done", 0, time.time()
            j.chunks = [(f"{p.relative_to(ROOT).as_posix()}\n\n", "cmd"),
                        (p.read_text(encoding="utf-8", errors="replace"), None)]
            jobs.append(j)
            state["job"] = j
            render_job()
            refresh_runs()

    def show_note(msg):
        j = Job(Card("note", "Note", ""), [])
        j.status, j.rc, j.t1 = "done", 0, time.time()
        j.title = "Note"
        j.chunks = [(msg + "\n", "warn")]
        jobs.append(j)
        state["job"] = j
        render_job()
        refresh_runs()

    def stop_selected():
        j = state["job"]
        if j and j.status in ("starting", "running", "stopping"):
            run_card(j.card)

    def clear_finished():
        jobs[:] = [j for j in jobs if j.status in ("starting", "running", "stopping")]
        if state["job"] not in jobs:
            state["job"] = jobs[-1] if jobs else None
        render_job()
        refresh_runs()

    def refresh_card(card):
        b = card_btns.get(card.key)
        if not b or not b.winfo_exists():
            return
        j = running_job(card)
        if j is None:
            restyle(b, "Run", "red")
        else:
            restyle(b, "Force stop" if j.stopping else "■  Stop", "stop")

    def status_color(j):
        return {"starting": GOLD, "running": GOLD, "stopping": WARN}.get(
            j.status, GOOD if j.rc == 0 else (WARN if j.stopping else BAD))

    def refresh_runs():
        for w in runs.winfo_children():
            w.destroy()
        for j in jobs[-6:][::-1]:
            sel = j is state["job"]
            row = tk.Frame(runs, bg=PANEL_HI if sel else PANEL, cursor="hand2")
            row.pack(fill="x", pady=(0, 1))
            dot = tk.Label(row, text="●", fg=status_color(j), bg=row["bg"], font=(UI, 9))
            dot.pack(side="left", padx=(px(6), px(4)))
            env = "+".join(e for e, _ in j.cmds)
            tl = tk.Label(row, text=j.title + (f"  [{env}]" if env else ""), fg=TEXT if sel else DIM,
                          bg=row["bg"], font=(UI, 9), anchor="w")
            tl.pack(side="left", fill="x", expand=True)
            st = {"done": "done" if j.rc == 0 else ("stopped" if j.stopping else f"exit {j.rc}")}.get(j.status, j.status)
            sl = tk.Label(row, text=f"{st}  {j.elapsed()}", fg=DIM, bg=row["bg"], font=(MONO, 8))
            sl.pack(side="right", padx=px(6))
            for w in (row, dot, tl, sl):
                w.bind("<Button-1>", lambda e, j=j: (state.update(job=j), render_job(), refresh_runs()))
        j = state["job"]
        if j and j.status in ("starting", "running", "stopping"):
            restyle(stop_b, "Force stop" if j.stopping else "■  Stop", "stop")
            stop_b.pack(side="right")
        else:
            stop_b.pack_forget()
        if j:
            job_title.configure(text=f"{j.title}   ·   {j.status if j.status != 'done' else ('finished' if j.rc == 0 else ('stopped' if j.stopping else f'failed (exit {j.rc})'))}",
                                fg=status_color(j) if j.status == "done" else TEXT)

    def write(text, tag=None):
        """append tool output: ANSI colours become tags, a lone \\r rewrites the line (progress bars)"""
        out.configure(state="normal")
        cur = [tag]
        pos = 0
        segs = []
        for m in ANSI_RE.finditer(text):
            segs.append((text[pos:m.start()], cur[0]))
            if m.group(2) == "m":
                codes = m.group(1).split(";")
                for c in codes:
                    if c in ANSI:
                        cur[0] = ANSI[c] if ANSI[c] else tag
            pos = m.end()
        segs.append((text[pos:], cur[0]))
        for s, t in segs:
            for piece in re.split(r"(\r\n|\r|\n)", s):
                if not piece:
                    continue
                if piece == "\r":
                    state["cr"] = True
                    continue
                if piece in ("\n", "\r\n"):
                    state["cr"] = False
                    out.insert("end", "\n")
                    continue
                if state["cr"]:
                    out.delete("end-1c linestart", "end-1c")
                    state["cr"] = False
                m = None if t else WORD_RE.match(piece)
                if m and out.index("end-1c").endswith(".0"):   # PASS / WARN / FAIL / ok starting a line
                    out.insert("end", m.group(1), (WORDS[m.group(1)],))
                    piece = piece[m.end(1):]
                out.insert("end", piece, (t,) if t else ())
        out.configure(state="disabled")

    def render_job():
        out.configure(state="normal")
        out.delete("1.0", "end")
        out.configure(state="disabled")
        state["cr"] = False
        j = state["job"]
        if j:
            for text, tag in j.chunks:
                write(text, tag)
            out.see("end")
        refresh_runs()

    def poll():
        dirty = set()
        try:
            for _ in range(400):
                job, kind, val, tag = runner.q.get_nowait()
                if kind == "text":
                    job.chunks.append((val, tag))
                    job.size += len(val)
                    if job.size > 2_000_000:             # keep the last ~2 MB
                        while job.size > 1_500_000 and len(job.chunks) > 1:
                            job.size -= len(job.chunks.pop(0)[0])
                    if job is state["job"]:
                        at_end = out.yview()[1] > 0.999
                        write(val, tag)
                        if at_end:
                            out.see("end")
                elif kind == "status":
                    job.status = "stopping" if job.stopping else val
                    dirty.add(job)
                elif kind == "done":
                    job.status, job.rc, job.t1 = "done", val, time.time()
                    end = ("finished" if val == 0 else ("stopped" if job.stopping else f"exit code {val}"))
                    job.chunks.append((f"\n── {end} after {job.elapsed()} ──\n", "good" if val == 0 else "warn"))
                    if job is state["job"]:
                        write(job.chunks[-1][0], job.chunks[-1][1])
                        out.see("end")
                    dirty.add(job)
        except queue.Empty:
            pass
        for j in dirty:
            refresh_card(j.card)
        if dirty:
            refresh_runs()
        elif any(j.status != "done" for j in jobs):
            refresh_runs_light()          # the running clocks
        root.after(60, poll)

    tick = {"t": 0}

    def refresh_runs_light():
        now = time.time()
        if now - tick["t"] > 0.5:
            tick["t"] = now
            refresh_runs()

    def on_close():
        live = [j for j in jobs if j.status in ("starting", "running", "stopping")]
        if live:
            from tkinter import messagebox
            if not messagebox.askyesno("AKAYUKI", f"{len(live)} tool(s) still running. Stop them (like Ctrl+C), "
                                                  "let them finish saving / training / the report, and close?",
                                       parent=root):
                return
            finish_jobs(live, root.update, lambda: messagebox.askyesno(
                "AKAYUKI", "Still finishing (saving, training or writing the report). Keep waiting?\n"
                           "No = force stop now (that work is lost).", parent=root))
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    select_group(GROUPS[0][0])
    refresh_runs()
    root.after(60, poll)
    if shot:
        # [group[/card[/seconds]]:]file.png  - optionally press a card's Run, wait, then take the picture
        spec, wait = "", 1.8
        if ":" in shot and not re.match(r"^[A-Za-z]:[\\/]", shot):
            spec, shot = shot.split(":", 1)
        parts = spec.split("/") if spec else []
        if parts:
            root.after(300, lambda: select_group(parts[0]))
        if len(parts) > 1:
            card = next(c for c in ALL_CARDS if c.key == parts[1])
            root.after(600, lambda: open_card(card) if card.action else run_card(card))
            wait = float(parts[2]) if len(parts) > 2 else 8

        def grab():
            from PIL import ImageGrab
            root.update()
            x, y = root.winfo_rootx(), root.winfo_rooty()
            ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height()), all_screens=True).save(shot)
            root.destroy()
        root.after(int(wait * 1000), grab)
    root.mainloop()


def main():
    a = sys.argv[1:]
    if a[:1] == ["--list"]:
        cli_list()
    elif a[:1] == ["--smoke"]:
        sys.exit(cli_smoke())
    elif a[:1] in (["-h"], ["--help"]):
        print(__doc__)
    elif a[:1] == ["--shot"] and len(a) > 1:
        run_ui(shot=a[1])
    elif a[:1] == ["--classic"]:
        run_ui()
    else:
        # the PySide6 launcher is the main one; it starts itself in .venv-live if this Python lacks
        # PySide6, and falls back to run_ui() here if that isn't possible either
        try:
            sys.path.insert(0, str(ROOT))
            import akayuki_qt
        except Exception as e:           # a broken new launcher must never lock you out
            print(f"New launcher unavailable ({e.__class__.__name__}: {e}): opening the classic one")
            run_ui()
            return
        sys.exit(akayuki_qt.main())


if __name__ == "__main__":
    main()
