# Akayuki coach AI: rules for every Claude Code session

## Project
- Deep learning coach for the Roblox game Akayuki. Job 1: coach me (analysis, reports, drills).
  Job 2: a sparring/auto-play bot, used only in private servers, the dojo, or with friends who know.
- Design reference: docs/akayuki_design.md. Task prompts cite its section numbers.
- Layout: akayuki.py (launcher) at the root; the programs in tools/ (akayuki_paths.py defines every
  path); setup/ (requirements, setup_envs.bat); bench/, pose/, docs/, assets/. Run tools as
  python tools/akayuki_X.py from the project folder.
- Reference code from the design is in reference_code/. Treat it as a starting point, not as tested
  production code: each file's first line says what was and wasn't tested.
- Verification scripts are in tests/verify/ (t1-t21). They run without the game unless noted.

## Hard rules
- Keep my existing trained models and pipeline working. New versions go next to the old ones
  (new file names, a config switch); never overwrite model files or delete working code.
- Never send keyboard/mouse input outside the key whitelist in design section 9
  (W, A, S, D, Shift, F, E, X, Space, Q = lock on/off, left click, right click = cycle lock target,
  mouse movement). Never press Z, R or M (R = weapon wipe, an unstoppable stunning animation).
- Hotkeys are mine: coach F7 = HUD toggle, F8/F9 = manual good/bad marks, F10 = stop. The bot uses
  F9 = pause and F10 = stop + release all (manual marks off while the bot runs).
- Live help (PARRY HERE ring, threat radar, live best-move advice, audio cues) is practice-only:
  off unless I switch it on. Post-session reports are fine anywhere.
- Game facts come from docs/game_notes.md and design sections 0d-0f (official Trello and patch notes, game v1.4.4).
  Tag every recorded session with the game version and control mode (lock-on or not).
- Record and test with fixed settings: TEXT SIZE 100%, my own custom aim dot (never assume a
  colour; recalibrate the dot finder whenever I change it), TANTO OUTLINE on, chat bubbles off, invert look/swing off,
  borderless 2560x1440 at 180 fps. Store all of them in meta.json. The bot never throws the Tanto until its key is
  confirmed and added to the whitelist.
- Coach mode sends no input to the game at all.
- Live coach and bot run on Python 3.13 (.venv-live); training runs on 3.15 (.venv-lab). Don't upgrade
  packages in .venv-live unless the task says so. All code must keep running on both 3.13 and 3.15
  (3.15-only extras, like the sampling profiler, are optional and guarded).
- Every speed or accuracy change is measured on the replay bench (design 12.1) before and after.
  Report p50/p95 per stage and any change in outputs. Keep a change only if p95 improves and outputs match
  (or accuracy improves on the held-out session).
- Don't invent numbers. If something can't be run here (no game, no GPU, no Studio), say so and
  give me the exact steps to run it myself.
- One task per session. When the task's "done when" check passes, report and stop.

## Data layout (create if missing)
- data/sessions/<date>_<n>/ : raw recordings and states.npz (design 8.1)
- data/heldout/             : sessions never used for training
- data/synth/               : Roblox Studio frames (design 13)
- models/<name>_v<k>/       : model files + metrics.json
