# AKAYUKI AI coach

A deep-learning coach for the Roblox sword-fighting game **AKAYUKI**. It watches your screen
while you play, reads the fight (your sword, enemy swords, threat arrows, hits, deaths, the kill
feed), learns from your sessions on the GPU, and coaches you live through an in-game HUD and a
report after every session.

- **Vision**: finds your sword and enemy swords with a trained network (BladeNet), follows
  enemy blades frame to frame, reads threat arrows, red hit flashes, death screens and kill-feed
  XP lines, about 30 times a second.
- **Learning**: after each session it trains on everything you've played. Outcomes come from the
  kill feed (wound / sever / kill) and deaths, so advice is about what actually wins.
- **Coaching**: live HUD (best move, sword advice, threat radar, PARRY HERE ring) and a session
  report: mistakes with timestamps, which openings and parry answers win your exchanges, and
  whether last session's advice helped.
- **Any GPU**: NVIDIA RTX cards train and play on CUDA; AMD, Intel and older NVIDIA cards play in ONNX
  mode on DirectML. Laptop mode: play on a laptop, the desktop does the training.

## Install

**You need:** Windows 10 or 11 (64-bit), [Python 3.13](https://www.python.org/downloads/windows/)
(64-bit, keep "py launcher" ticked), [Git](https://git-scm.com/download/win) and
[Git LFS](https://git-lfs.com) (the trained models are stored with it), and 8 GB of RAM or more.
Python 3.15 is optional (pose model and depth teacher only).

1. Get the code with git, not "Download ZIP" (the zip can leave the model files out):
   ```
   git lfs install
   git clone https://github.com/korpf002313-jpg/akayuki-ai
   ```
   A clone downloads only what playing needs (about 10 MB of models and templates), not the
   recordings and training data. To train on those too: `git lfs pull --include="**" --exclude=""`.
2. Double-click `setup\setup_envs.bat`. It looks at your PC and installs the right build:

   | Your PC | What you get |
   |---|---|
   | NVIDIA RTX 20-series / GTX 16-series or newer, driver 580+ | PyTorch on CUDA: the full coach, and it trains on your GPU after every session |
   | AMD or Intel graphics, GTX 10-series or older, or no GPU | PyTorch for the CPU + ONNX Runtime DirectML: the coach plays in **ONNX mode** with the shipped models on your GPU (any DirectX 12 GPU), reading 12 times a second. It doesn't train after sessions (too slow without CUDA) |

   It ends with the health check. Its first line, **this PC**, says what it found and what to fix.
   If a download fails, run it again: it carries on where it stopped.
3. Open the launcher: `py akayuki.py` (`pyw akayuki.py` opens it without a console window).

**In Roblox**, use the settings the vision was measured with: TEXT SIZE 100%, chat bubbles off,
invert look / swing off, TANTO OUTLINE on, and a game window close to 16:9 (the HUD readers were
measured at 2560x1440; other 16:9 sizes should work but only 1440p has been tested, and
ultrawide or 16:10 not at all). Windows
display scaling (125%, 150% ...) is taken into account. With two monitors the coach follows the one
Roblox is on (`--monitor N` picks one). Calibrate your own aim dot once (Check → aim dot calibration).

**If something goes wrong**

| Problem | Fix |
|---|---|
| `invalid load key, 'v'` or "Git LFS stubs" | the models weren't downloaded: `git lfs install`, then `git lfs pull` |
| Coach says "ONNX mode" on an RTX card | update the NVIDIA driver, delete the `.venv-live` folder, run the setup again |
| Slow or stuttering game while coaching | Play card, GPU use "light" (the default); on a weak PC close other apps, tick "Don't save footage" |
| Black or wrong-coloured capture | the coach's feed says which capture it uses ("screen capture: dxcam-..." or "mss"). It falls back to plain capture (mss) by itself when the fast one's colours are off (Windows HDR) |
| Force the CPU or GPU | set `AKAYUKI_DEVICE=cpu` (or `cuda`) before starting |

On the developer's PC both Pythons are used: `.venv-live` (3.13) runs the live coach and bot,
`.venv-lab` (3.15) trains. Without `.venv-lab` the launcher trains in `.venv-live`.

## The launcher

`py akayuki.py` opens the launcher (the PySide6 one, see below; `py akayuki.py --classic` opens the
classic Tk window, and it opens by itself if PySide6 can't load). Both run the same cards, defined
in `akayuki.py`. Pick a tool, set its switches, press **Run**. Each card runs its tool in the right Python (`.venv-live` 3.13 for playing,
`.venv-lab` 3.15 for labelling and training; the health check, calibration and replay bench let
you pick either or both), and the output shows in the console on the right. **Stop** works like
Ctrl+C in a terminal (the coach still trains and writes its report); press it again to force-stop.

| Group | Cards |
|---|---|
| Play | Play with the coach (GPU light / full, live HUD overlay, footage / frame saving, record-only, auto-stop), HUD demo, HUD over a screenshot, Laptop mode |
| Label & train | Sword labeller (swords / distance / tracking clip), BladeNet train / check / self-train, tracking test, re-read old sessions, RangeNet, depth teacher, retrain the coach, night school |
| Check | Health check (quick / full / profile), vision calibration, aim dot calibration, replay bench, record a raw clip |
| Laptop | Export bundle, check DirectML, pack sessions, import from the laptop |
| Reports | Latest session report, latest night-school report, latest flame graph, the reports folder |

Badges: **NEEDS GAME** (Roblox must be open), **GPU** (heavy GPU work), **LAPTOP** (meant for the
laptop). `py akayuki.py --list` prints every card's command; `py akayuki.py --smoke` starts each
one with `--help` to check they all still start.

### The main launcher (PySide6)

`akayuki_qt.py` (opened by `py akayuki.py`) has the snow dusk, sakura and blood red look: three big
tiles for Play with the coach, the sword labeller and the health check, every other tool in one
list you can filter by group or search (Ctrl+K), an options sheet when you click a tool, and one
console tab per run. It runs the same cards with the same commands as the classic window.

```
py akayuki.py                 (pyw akayuki.py: no console window)
py akayuki.py --classic       the classic launcher
py akayuki_qt.py --no-snow    no falling snow
py akayuki_qt.py --no-motion  no animations
py akayuki_qt.py --offline    no update check
```

It needs PySide6 (`PySide6_Essentials` 6.12.1, pinned in both requirements files); if the Python
that starts it doesn't have it, it restarts itself in `.venv-live`. The snow pauses whenever the
launcher isn't the active window. Test: `tests/verify/t_launcher_qt.py` presses every button off-screen.

**Model picker.** The chip at the top right (Ctrl+M) chooses which trained models every tool started
from the launcher uses, like picking a model tier. "Your models" (the files right in `models/`) is
the default, so nothing changes until you pick something else. Each other entry is a *model pack*:
a folder in `models/` with a `model.json` next to its network files. To ship a new version, run
`python tools/akayuki_models.py new akayuki_v2 --name "Akayuki 2" --version 2.0 --tagline "..."`
(it copies the current networks and writes the manifest), then commit the folder. Shipped packs are
never overwritten: training on top of one saves to its `mine/` folder. Details:
[docs/MODEL_PACKS.md](docs/MODEL_PACKS.md). Test: `tests/verify/t30_model_packs.py`.

![The model picker, with example packs](docs/img/launcher_model_picker.jpg)

Animations are short (120 to 260 ms) and only run while something changes; `--no-motion` turns
them off.

More in the launcher: a **setup checklist** on first start (venvs, model files pulled from LFS, aim
dot calibrated, Roblox recording settings; "Setup n/7" in the status bar reopens it), **Pinned** and
**Recent** tools at the top of All tools (☆ Pin on a tool's panel), short pop-up notes, and
**⚙ Settings**: snow, the daily update check (off by default; one anonymous request to the GitHub
releases page, so it only finds something once the repo is public and has releases; `--offline`
skips it), and on Windows 10/11 the launcher's own dark title bar and a **glass** look
(the desktop blurred through the window). With the normal frame the Windows title bar is made dark.
Settings live in `launcher_settings.json` (not in git). Drop a `.modelpack.zip` on the window to
install a model pack.

## Everyday use (commands)

The same tools from a terminal, in the project folder. `live` = `.venv-live\Scripts\python`,
`lab` = `.venv-lab\Scripts\python`.

| What | Command |
|---|---|
| Play with the coach (Roblox open) | `live tools\akayuki_coach.py` (feed prints in the terminal) |
| Practice with the live HUD over the game (dojo / private servers only) | add `--overlay` |
| Old GPU setup (NVENC video, depth helper, advice models on the GPU) | add `--gpu full` |
| Stop a session | F10 (or Ctrl+C in the terminal, Stop in the launcher, or close the overlay). It trains and writes a report |
| See the HUD with fake data | `live tools\akayuki_coach.py --demo` |
| Label swords to improve BladeNet | `lab tools\akayuki_label.py` (hardest frames first; `--newest`, `--oldest`, `--review`) |
| Retrain BladeNet after labelling | `lab tools\akayuki_bladenet.py train` (or T in the labeller) |
| How good is BladeNet | `lab tools\akayuki_bladenet.py check` |
| Redo old sessions with a better BladeNet | `lab tools\akayuki_reread.py` (`--all`) |
| Retrain the coach without playing | `lab tools\akayuki_coach.py --train-only` |
| **Learn while you're away** (re-read, self-label, retrain everything, laptop bundle) | `lab tools\akayuki_night.py` (`--quick`; `--schedule` prints the nightly Windows task) |
| Give enemy swords a distance (N / M / F keys) | `lab tools\akayuki_label.py --distance` |
| Enemy distance network (taught by the depth model) | `lab tools\akayuki_range.py data`, then `train` / `check` |
| Tracking test: cut a clip, label it, score it | `lab tools\akayuki_bladenet.py clip`, `lab tools\akayuki_label.py --clip`, `lab tools\akayuki_bladenet.py trackcheck` |
| Health check after any change | `live tools\akayuki_check.py` (`--quick` skips the slow parts) |
| Vision calibration (15 screenshots) | `live tools\akayuki_vision.py --calib` |
| Replay bench (p50 / p95 per stage, design 12.1) | `live bench\replay_bench.py data\video\session_....mp4` (`--split`, `--limit N`) |
| Where does the time go? (coach running) | `lab tools\akayuki_check.py --profile` (flame graph in reports/profiles/) |

Useful coach options: `--no-video` (don't save footage), `--no-collect` (don't save frames for
labelling), `--no-train` (record only), `--minutes N` (auto-stop).

Since 1 Dec 2026 the coach starts light: no overlay, and only the vision uses the GPU (after
three hard freezes on 30 Nov, see docs/DEVELOPMENT_NOTES.md).

Your key bindings live in `assets/game_knowledge.json`.

### The improvement loop
1. Play sessions with the coach. It saves data, footage and frames with enemies.
2. Label swords in a few hundred frames (the labeller) and retrain BladeNet.
3. Re-read old sessions with the better BladeNet (`tools/akayuki_reread.py`), and
   retrain the coach on them (`tools/akayuki_coach.py --train-only`).
4. Optional: BladeNet self-train (`tools/akayuki_bladenet.py selftrain`) labels extra frames from
   your session videos automatically (only confident, steady finds; you can review them in the labeller).
5. Or let night school (`tools/akayuki_night.py`) do 3-4 (and RangeNet, and the laptop bundle) while you're
   away. It only installs a new BladeNet / RangeNet when it scores at least as well on held-out
   frames. It never plays the game for you (Roblox forbids automated play).

What the coach reads about you and the enemies: your sword and enemy swords (BladeNet), how
near each enemy sword is (RangeNet; the full depth model helps when it's unsure, desktop only),
enemy name tags (players with no sword out), a second sword on the same player (dual wield),
and your state from the text above the poise bar: **Staggered** (sword won't follow the mouse),
**Weakened** (follows slowly), **Safe zone**. Those moments aren't counted as your mistakes.

## Laptop mode (ONNX mode)

On a PC or laptop without a usable NVIDIA GPU, the coach runs the trained models as FP16 ONNX on
DirectML (or the CPU), never trains, and saves sessions in `outbox/` for a desktop to train on. It
switches to this by itself when PyTorch has no GPU it can use and ONNX Runtime is installed:

| Where | Command (or the launcher's Laptop cards) |
|---|---|
| Desktop: build the laptop bundle | `lab tools\akayuki_laptop.py export` → `dist/akayuki_laptop_bundle.zip` |
| Laptop: check DirectML and speed | `python tools\akayuki_laptop.py check` |
| Laptop: play | `python tools\akayuki_coach.py --laptop` |
| Laptop: pack sessions to send back | `python tools\akayuki_laptop.py pack` |
| Desktop: import, re-read, retrain, re-export | `lab tools\akayuki_laptop.py import FILE.zip --train` |

The bundle has the same folder layout (`tools/`, `assets/`, `setup/`, `models/laptop/`) and the
launcher; on the laptop it uses the laptop's own Python. Full setup steps: [docs/LAPTOP.md](docs/LAPTOP.md).

## Folder layout

```
Akayuki AI/
├─ akayuki.py              the launcher: one window for every tool below
├─ README.md, CLAUDE.md
│
├─ tools/                  the programs (run from the project folder: python tools\akayuki_X.py)
│  │  ── what you run ──
│  ├─ akayuki_coach.py        the coach: HUD, recording, training, reports
│  ├─ akayuki_label.py        the sword labeller (also --distance, --clip)
│  ├─ akayuki_check.py        health check (and --profile)
│  ├─ akayuki_night.py        night school: learn from your footage while you're away
│  ├─ akayuki_laptop.py       laptop mode: export / check / pack / import
│  │  ── training & tools ──
│  ├─ akayuki_bladenet.py     the sword finder: train / check / selftrain / motion / clip / trackcheck
│  ├─ akayuki_range.py        RangeNet, how near each enemy sword is: data / train / check
│  ├─ akayuki_depth.py        the depth model that teaches RangeNet: label / check
│  ├─ akayuki_reread.py       redo old sessions from their footage
│  ├─ akayuki_autolabel.py    automatic first-guess labels
│  ├─ akayuki_agent.py        an agent that plays from what the coach learned (not for unattended use)
│  │  ── used by the others ──
│  ├─ akayuki_vision.py       everything it sees on screen, tracking, session video
│  ├─ akayuki_duel.py         the sword-fighting model (outcomes, enemy swings, exchanges)
│  ├─ akayuki_watch.py        flash + cursor watchers (run as separate processes)
│  ├─ akayuki_depthhelp.py    the depth model as a live helper in unsure moments (desktop)
│  ├─ akayuki_onnx.py         ONNX export + DirectML runtime for laptop mode
│  ├─ akayuki_timing.py       per-stage timers for the replay bench
│  ├─ akayuki_paths.py        where every file lives (change the layout here)
│  └─ launcher_site/          the launcher's Stop button (Ctrl+C for a tool it started)
├─ setup/                  setup_envs.bat, requirements-live.txt (3.13), requirements-lab.txt (3.15),
│                          requirements.txt (old single-Python setup), requirements_laptop.txt
│
├─ models/                 trained networks: blade_net.pt, range_net.pt, model.pt (coach), duel.pt
│  ├─ depth_anything/      Depth Anything V2 Small (Apache-2.0), RangeNet's teacher
│  └─ laptop/              FP16 ONNX copies for laptop mode
├─ data/
│  ├─ sessions/            one .npz per coach session (training data)
│  ├─ video/               footage of each session (+ frame times) for re-reading
│  ├─ blade_frames/        frames + labels.json (+ clips.json) for BladeNet
│  │  └─ motion/           motion map of each frame
│  └─ range/               distance learning: depth_teacher.json, RangeNet samples,
│                          video/ (frames from footage), helper/ (unsure live moments)
├─ reports/                session reports + advice_log.json
│  ├─ night/               night-school reports
│  └─ profiles/            flame graphs from  tools/akayuki_check.py --profile
├─ assets/
│  ├─ game_knowledge.json  your key bindings / game basics
│  ├─ calib/               calibration screenshots + expected.json
│  └─ templates/           image templates: death screen, Staggered / Weakened / Safe zone
├─ bench/                  replay bench (design 12.1), raw-clip recorder, bench runs
├─ pose/, weights/         fighter-pose detector (Prompt 3) and its Ultralytics weights
├─ tests/verify/           verification scripts t1-t21
├─ reference_code/         reference code from the design (a starting point, not tested code)
├─ docs/                   akayuki_design.md, game_notes.md, PROMPTS.md, gap_report.md,
│                          DEVELOPMENT_NOTES.md (what changed and why), LAPTOP.md, the design PDF
├─ backups/                previous models and label files
├─ dist/                   laptop bundle / packed laptop sessions
└─ debug/                  check images and candidates the tools write (safe to delete)
```

## Current numbers (26/11/2026)

| | |
|---|---|
| Your labels | 628 frames (incl. a 60-frame tracking clip), 346 enemy swords |
| BladeNet, held-out (96 frames, 41 enemy swords: +-0.05 is noise) | enemy swords F1 0.52 read like the coach (with close-ups), your sword 93-94% |
| Tracking (labelled clip) | F1 0.55 with name-tag coasting (BladeNet alone 0.45) |
| RangeNet (enemy distance), held-out | rank corr +0.77 with the depth model; same near/mid/far 76% |
| Your state (Staggered / Weakened / Safe zone) | read from the text above the poise bar |
| Vision speed, everything on | 30 readings/s, 12 ms median, 25 ms slowest 5% (desktop); laptop 8 ms a reading |
| Session video | H.264 on NVENC (laptop: AMF), crash-safe |
| Health check | 11/11 |

Details and the reasoning behind every change: [docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md).
