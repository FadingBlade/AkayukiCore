"""
Where everything lives. Every AKAYUKI script takes its file locations from here, so the folder
layout is defined in one place:

    Akayuki AI/
      akayuki.py            the launcher (one window for every tool below)
      tools/akayuki_*.py    the programs (python tools/akayuki_coach.py ...; this file is tools/akayuki_paths.py)
      setup/                requirements files + setup_envs.bat (.venv-live / .venv-lab)
      models/               trained networks: blade_net.pt, range_net.pt, model.pt, duel.pt, agent.pt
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
BLADE_NET = MODELS / "blade_net.pt"
COACH_NET = MODELS / "model.pt"
DUEL_NET = MODELS / "duel.pt"
AGENT_NET = MODELS / "agent.pt"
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

# laptop mode keeps the same layout inside outbox/ (sessions, video, blade_frames)
OUTBOX = ROOT / "outbox"
OUTBOX_SESSIONS = OUTBOX / "sessions"
OUTBOX_VIDEO = OUTBOX / "video"
OUTBOX_FRAMES = OUTBOX / "blade_frames"


def debug_file(name):
    """path for a check image a tool writes (debug/ is created on first use)"""
    DEBUG.mkdir(exist_ok=True)
    return DEBUG / name
