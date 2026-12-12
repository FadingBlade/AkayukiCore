"""
Where everything lives. Every AKAYUKI script takes its file locations from here, so the folder
layout is defined in one place:

    Akayuki AI/
      akayuki.py            the launcher (one window for every tool below)
      tools/akayuki_*.py    the programs (python tools/akayuki_coach.py ...; this file is tools/akayuki_paths.py)
      setup/                requirements files + setup_envs.bat (.venv-live / .venv-lab)
      models/               trained networks: blade_net.pt, range_net.pt, model.pt, duel.pt, agent.pt
        <name>_v<k>/        a model pack (model.json + its files): one entry in the launcher's model
                            picker (tools/akayuki_models.py; models/active.json = the one in use)
        depth_anything/     the depth model that teaches RangeNet
        laptop/             FP16 ONNX copies for laptop mode
      data/
        sessions/           one .npz per coach session (what the models train on)
          <date>_<n>/       recorder v2 (coach --rec-v2): states.npz, clips/, hard_frames/, meta.json
          legacy_meta.json  game version / control mode of the sessions recorded before recorder v2
        heldout/            sessions NEVER trained on (npz + video + times); training globs skip it
        video/              the footage of each session (for re-reading)
        blade_frames/       frames for the blade labeller + labels.json (+ motion/ maps)
        range/              distance learning: depth teacher, RangeNet samples, helper frames
      reports/              session reports + advice_log.json (night/, profiles/)
      assets/calib/         calibration screenshots + expected.json
      assets/templates/     image templates the vision matches (death screen, your state text)
      assets/game_knowledge.json   your key bindings / game basics (edit freely)
      bench/                replay bench (design 12.1), pose/ fighter-pose detector, tests/verify/ checks
      docs/                 notes and guides
      backups/              older models and label files kept just in case
      dist/                 the laptop bundle zip
      debug/                check images the tools write (safe to delete)
      outbox/               laptop mode only: sessions waiting to go to the desktop
"""
import pathlib

TOOLS = pathlib.Path(__file__).resolve().parent   # tools/: the akayuki_*.py programs
ROOT = TOOLS.parent                               # the project folder

MODELS = ROOT / "models"
ACTIVE_MODEL_FILE = MODELS / "active.json"        # the model pack picked in the launcher (not in git)
LOCAL_PACK = "local"                               # "Your models": the files right in models/ (default)
ROLE_FILES = {"coach": "model.pt", "duel": "duel.pt", "blade": "blade_net.pt", "range": "range_net.pt",
              "agent": "agent.pt"}


def find_pack(pack_id):
    """(folder, manifest) of the model pack with this id (models/*/model.json), or (None, {})"""
    import json
    for mf in sorted(MODELS.glob("*/model.json")):
        if mf.parent.name.startswith("."):          # an install in progress
            continue
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and m.get("id") == pack_id:
            return mf.parent, m
    return None, {}


def active_pack():
    """(id, folder, manifest) of the model pack in use: $AKAYUKI_MODEL, else models/active.json,
    else "local" (folder None): the files right in models/, exactly as before model packs existed"""
    import json
    import os
    pid = os.environ.get("AKAYUKI_MODEL", "").strip()
    if not pid:
        try:
            pid = str(json.loads(ACTIVE_MODEL_FILE.read_text(encoding="utf-8")).get("id", "")).strip()
        except (OSError, ValueError, AttributeError):
            pid = ""
    if not pid or pid == LOCAL_PACK:
        return LOCAL_PACK, None, {}
    folder, m = find_pack(pid)
    if folder is None:
        import sys
        print(f"[models] model pack '{pid}' not found in models/: using your own models", file=sys.stderr)
        return LOCAL_PACK, None, {}
    return pid, folder, m


PACK_ID, PACK_DIR, PACK = active_pack()


def _net(role):
    """a network's file for the pack in use: the pack's own file (its mine/ copy once you have trained
    it further), or the file in models/ for a role the pack doesn't ship"""
    name = (PACK.get("files") or {}).get(role) if PACK_DIR is not None else None
    if not name:
        return MODELS / ROLE_FILES[role]
    if not (PACK_DIR / name).resolve().is_relative_to(PACK_DIR.resolve()):
        return MODELS / ROLE_FILES[role]          # a manifest pointing outside its pack is never used
    mine = PACK_DIR / "mine" / pathlib.Path(name).name
    return mine if mine.exists() else PACK_DIR / name


def save_path(path):
    """where a training tool saves `path`. A shipped (locked) pack's files are never overwritten: what
    you train on top of it goes to its mine/ folder (used from then on). Anything else: `path` itself."""
    path = pathlib.Path(path)
    if PACK_DIR is None or not PACK.get("locked", True) or path.parent.name == "mine":
        return path
    try:
        path.resolve().relative_to(PACK_DIR.resolve())
    except ValueError:
        return path
    out = PACK_DIR / "mine" / path.name
    out.parent.mkdir(exist_ok=True)
    return out


BLADE_NET = _net("blade")
COACH_NET = _net("coach")
DUEL_NET = _net("duel")
AGENT_NET = _net("agent")
RANGE_NET = _net("range")
LAPTOP_MODELS = MODELS / "laptop"
DEPTH_MODEL = MODELS / "depth_anything"     # Depth Anything V2 Small (Apache-2.0): distance teacher

DATA = ROOT / "data"
SESSIONS = DATA / "sessions"
HELDOUT = DATA / "heldout"                         # held-out sessions: never train on these
LEGACY_META = SESSIONS / "legacy_meta.json"        # tags of the pre-recorder-v2 sessions
VIDEO = DATA / "video"
FRAMES = DATA / "blade_frames"
RANGE_DATA = DATA / "range"                       # distance learning: depth teacher, RangeNet samples
DEPTH_TEACHER = RANGE_DATA / "depth_teacher.json"  # nearness of each labelled enemy sword (akayuki_depth.py)

REPORTS = ROOT / "reports"                         # session reports
ADVICE_LOG = REPORTS / "advice_log.json"
REPORTS_NIGHT = REPORTS / "night"                  # akayuki_night.py
REPORTS_PROFILES = REPORTS / "profiles"            # akayuki_check.py --profile flame graphs
ALWAYS = REPORTS / "always"                        # akayuki_always.py (always-on learning loop)
ALWAYS_JOBS = ALWAYS / "jobs"                      # one JSON per job, written only by the supervisor
ALWAYS_LOGS = ALWAYS / "logs"                      # one log per job

ASSETS = ROOT / "assets"
CALIB = ASSETS / "calib"
TEMPLATES = ASSETS / "templates"

KNOWLEDGE = ASSETS / "game_knowledge.json"
SETUP = ROOT / "setup"                             # requirements files, setup_envs.bat
DOCS = ROOT / "docs"
BACKUPS = ROOT / "backups"
DIST = ROOT / "dist"
LAPTOP_BUNDLE = DIST / "akayuki_laptop_bundle.zip"
DEBUG = ROOT / "debug"
ALWAYS_STAGE = DEBUG / "always"                    # always-on jobs' staging folders (result.json, outputs)

# laptop mode keeps the same layout inside outbox/ (sessions, video, blade_frames)
OUTBOX = ROOT / "outbox"
OUTBOX_SESSIONS = OUTBOX / "sessions"
OUTBOX_VIDEO = OUTBOX / "video"
OUTBOX_FRAMES = OUTBOX / "blade_frames"


def save_model(obj, path):
    """torch.save through a temporary file, flushed to disk, then renamed over `path` (a crash or reboot mid-save
    leaves the old file, never half a new one). A file in models/ that gets replaced is first copied to
    backups/models/ (night school's rotation, newest 5 kept): new versions never silently overwrite the old."""
    import os
    import torch
    path = pathlib.Path(path)
    if path.exists() and path.resolve().is_relative_to(MODELS.resolve()):
        try:
            import akayuki_night as NIGHT
            NIGHT._backup(path)
        except Exception as e:  # noqa: BLE001  (say so; the save itself still goes through the temp file)
            print(f"[backup of {path.name} failed: {e}]")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".saving")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def debug_file(name):
    """path for a check image a tool writes (debug/ is created on first use)"""
    DEBUG.mkdir(exist_ok=True)
    return DEBUG / name


# ---------------------------------------------------------------- this PC (other people's hardware)
def is_lfs_pointer(path):
    """True if `path` is a Git LFS pointer (a ~130-byte text stub) instead of the real file: the
    repo was cloned without Git LFS, or that folder was left out of the download"""
    try:
        with open(path, "rb") as f:
            return f.read(24) == b"version https://git-lfs."
    except OSError:
        return False


def torch_device():
    """'cuda' when this PC has an NVIDIA GPU that the installed PyTorch can really run on, else 'cpu'.
    PyTorch 2.15 has no kernels for GTX 9xx/10xx (Maxwell, Pascal) or Volta: there
    torch.cuda.is_available() is still True but every kernel fails, so the GPU's compute capability is
    checked against the PyTorch build. AKAYUKI_DEVICE=cpu (or cuda) overrides."""
    import os
    want = os.environ.get("AKAYUKI_DEVICE", "").strip().lower()
    if want in ("cpu", "cuda"):
        return want
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        cc = major * 10 + minor

        def num(a):                     # 'sm_86' -> 86, 'sm_100a' -> 100, 'compute_120' -> 120
            return int("".join(ch for ch in a.split("_")[-1] if ch.isdigit()) or 0)
        archs = torch.cuda.get_arch_list()
        # an sm_XY build runs on the same major version with an equal or newer minor; compute_XY (PTX)
        # is compiled for any newer GPU when it loads
        if archs and not any((a.startswith("sm_") and num(a) // 10 == major and num(a) <= cc)
                             or (a.startswith("compute_") and num(a) <= cc) for a in archs):
            return "cpu"
    except Exception:
        return "cpu"
    return "cuda"


def dpi_aware():
    """Windows: per-monitor DPI awareness, so window rectangles, screen grabs and the overlay all use
    real pixels at any display scale (125%, 150% ...) and on mixed-scale monitors. Call before any
    window or screen capture is made; a second call (or a non-Windows PC) does nothing."""
    import sys
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)        # Windows 8.1+: per monitor
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()          # older: system DPI
        except Exception:
            pass
