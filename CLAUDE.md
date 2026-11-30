# Akayuki coach AI: rules for every Claude Code session

## Project
- Deep learning coach for the Roblox game Akayuki. Job 1: coach me (analysis, reports, drills).
  Job 2: a sparring/auto-play bot, used only in private servers, the dojo, or with friends who know.
- Design reference: docs/akayuki_design.md. Task prompts cite its section numbers.
- Reference code from the design is in reference_code/. Treat it as a starting point, not as tested
  production code: each file's first line says what was and wasn't tested.
- Verification scripts are in tests/verify/ (t1-t21). They run without the game unless noted.

## Hard rules
- Keep my existing trained models and pipeline working. New versions go next to the old ones
  (new file names, a config switch); never overwrite model files or delete working code.
- Never send keyboard/mouse input outside the key whitelist in design section 9
  (W, A, S, D, Shift, F, E, X, Space, left click, mouse movement). Never press Z, R or M
  (R = weapon wipe, an unstoppable stunning animation).
- Game facts come from docs/game_notes.md and design sections 0d-0f (official Trello and patch notes, game v1.4.4).
  Tag every recorded session with the game version and control mode (lock-on or not).
- Record and test with fixed settings: TEXT SIZE 100%, aim dot default size and fully opaque,
  TANTO OUTLINE on, invert look/swing off. Store all of them in meta.json. The bot never throws the Tanto until its key is
  confirmed and added to the whitelist.
- Coach mode sends no input to the game at all.
- Live bot runs on Python 3.13 (.venv-live); training runs on 3.15 (.venv-lab). Don't upgrade
  packages in .venv-live unless the task says so.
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
