# AKAYUKI

An AI coach for the Roblox sword-fighting game **AKAYUKI**. It watches your session, offers
optional practice advice, and saves a report. Coach mode never sends controls to the game.

## For players

### Install

On Windows 10/11 64-bit, download **AKAYUKI-Setup.exe** from
[GitHub Releases](https://github.com/FadingBlade/Akayuki-AI/releases) if a release is available.
The installer sets up Python and the required runtime without administrator access. It needs an
internet connection for the first setup; if setup is interrupted, run it again.

If no installer is available yet, use the source install under [Technical reference](#technical-reference).

### Start a coached session

1. Open AKAYUKI and start Roblox.
2. Enter the dojo, a private server, or another session where coaching is appropriate.
3. Choose **Play with the coach**, then **Run**.
4. Use **Stop** in the launcher or F10 in game to end the session. The report is saved automatically.

The coach only observes. Live advice is off by default and should be used only for practice.
The sparring bot is intended for private servers, the dojo, or play with friends who know it is running.

### Screen and game settings

The capture pipeline reads the actual game-window size, and its HUD sampling scales with resolution;
2560x1440 is not required just to launch or capture. HUD accuracy has not been validated for every
aspect ratio or custom UI layout. Run the health check before relying on readings.

For recordings, use the known validation settings: text size 100%, your own aim dot, Tanto outline on,
chat bubbles off, invert look/swing off, borderless 2560x1440 at 180 fps. Recalibrate the aim-dot
finder whenever you change the dot.

### Troubleshooting

- **A model is missing:** run the installer again while online. From source, run `git lfs install`
  and `git lfs pull` in the project folder.
- **AKAYUKI uses the CPU:** it remains usable but runs more slowly. Update graphics drivers and rerun
  setup to try the available GPU runtime.
- **The game view is black or has the wrong colours:** restart Roblox and AKAYUKI; capture methods
  are selected automatically.
- **Setup stopped partway through:** run the installer or `setup\setup_envs.bat` again and read the
  reported error.
- **The game slows down:** choose GPU **light**, turn off footage saving, and close other applications.

## Technical reference

### Source install

Requirements: 64-bit Windows, Git with Git LFS, and Python 3.13 for live tools. From PowerShell:

```powershell
git lfs install
git clone https://github.com/FadingBlade/Akayuki-AI.git
cd Akayuki-AI
setup\setup_envs.bat
py akayuki.py
```

Training uses Python 3.15 when `.venv-lab` is installed; otherwise it uses the live environment.
`setup\setup_envs.bat` creates the environments and installs the pinned dependencies. On supported
hardware it tries CUDA or DirectML; CPU PyTorch is the fallback.

### Components and data

- `akayuki.py` owns tool definitions and the classic fallback launcher.
- `akayuki_qt.py` is the primary launcher. It starts the same tools, manages model packs, and does
  not send input to Roblox.
- `tools/akayuki_models.py` manages versioned model packs; optional update checks use separate app
  and model-pack release sources.
- `tools/` contains capture, coaching, recording, model, and report programs. Run them from the
  repository root as `python tools/akayuki_<name>.py`.
- `tools/akayuki_paths.py` defines shared project paths.
- `data/sessions/` holds recordings and state; `data/heldout/` is reserved for evaluation;
  `data/synth/` holds Studio-generated frames.
- `models/` holds shipped models, local trained models, and model-pack metadata. Keep existing
  trained model files; new versions belong in separate versioned packs.

Each recorded session must store the game version, lock-on control mode, and the fixed recording
settings in `meta.json`. The dot finder uses the saved profile in `assets/` and must be recalibrated
after changing the aim dot.

### Safety and operating limits

- Coach mode sends no keyboard or mouse input.
- Live coach cues are opt-in and practice-only.
- Use the sparring bot only in private servers, the dojo, or with informed friends.
- Bot inputs are limited to the documented whitelist. R (weapon wipe), Z, and M are prohibited;
  the Tanto remains unavailable until its key is confirmed and whitelisted.
- Keep live dependencies in `.venv-live` pinned. Do not upgrade that environment casually.

### Verification and release

Run checks from the repository root:

```powershell
python akayuki.py --list
python tests\verify\t30_model_packs.py
python tests\verify\t55_resolution_scaling.py
python tests\verify\t56_launcher_settings.py
python tests\verify\t57_launcher_geometry.py
```

The resolution test uses synthetic frames; it does not establish live-game HUD accuracy. The Qt
launcher interaction test is `tests/verify/t_launcher_qt.py`. Game, GPU, and Studio checks require
the corresponding local setup.

The Windows installer is defined by `setup/installer.iss` and built by
`.github/workflows/installer.yml` on a `v*` tag. A tag is not a validated release until its Windows
workflow succeeds and the installer has been tested on a clean Windows machine.

To build it locally from a Git checkout on Windows, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File setup\build_installer.ps1
```

The script builds the checked-out commit in an isolated temporary worktree, fetches the required
Git LFS assets, runs the focused checks, installs Inno Setup 6 with `winget` if needed, and writes
`dist\AKAYUKI-Setup.exe`. It requires Git LFS. Checks run in a temporary environment when Python
3.13 (64-bit) is found through the launcher, common install paths, or project environments; otherwise
it warns and continues without checks. Use `-SkipTests` to skip them explicitly. If `winget` is
unavailable, install Inno Setup 6 manually. Use `-Force` to replace an existing output file.

### Further documentation

- [Game controls and facts](docs/game_notes.md)
- [Design and technical details](docs/akayuki_design.md)
- [Model packs](docs/MODEL_PACKS.md)
- [Laptop setup](docs/LAPTOP.md)
- [Development notes](docs/DEVELOPMENT_NOTES.md)
