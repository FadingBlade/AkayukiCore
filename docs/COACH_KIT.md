# Akayuki coach kit

Everything from the design work, ready to drop into your project for Claude Code.

> **Installed (30 Nov 2026):** the kit has been moved out of `akayuki_coach_kit/` into the project root:
> `CLAUDE.md`, `docs/PROMPTS.md`, `docs/akayuki_design.md`, `docs/game_notes.md`, `reference_code/`, `tests/verify/`.
> This file was the kit's README. Steps 1 and 2 below are done; next is Prompt 0.

## What's inside

| Path | What it is |
| --- | --- |
| `CLAUDE.md` | Rules Claude Code reads every session. Copy it to your repo root |
| `docs/PROMPTS.md` | The task prompts in order (0-14), with effort level and "done when" checks |
| `docs/akayuki_design.md` | The full design doc, exported as Markdown (diagrams and charts are left out; see the online doc) |
| `reference_code/` | Code from the doc as separate files. The first line of each says what was tested |
| `reference_code/studio/` | Luau scripts for the Roblox Studio recreation (not run: needs Studio) |
| `tests/verify/` | 19 test scripts covering tests 1-21 (tests 6-8 share one file; test 14 is the health-bar stage in `replay_bench.py`, test 19 is `replay_bench.py`, test 20 is `framecode.py`) |

## How to start

1. Copy the contents of this folder into the root of your project (merge `CLAUDE.md` with any you already have).
2. Commit everything to git before the first prompt, so every change can be undone.
3. Open Claude Code in the project, set Opus to **high** effort, and send **Prompt 0** from `docs/PROMPTS.md`.
4. Read `docs/gap_report.md`, answer its questions, then work through the prompts in order,
   one session each.

## What was tested and what wasn't

- Tested here: pipeline logic (mailboxes, key gates, label shift, watchdog), the parry/defence timing
  logic in simulation, the auto-labeller, storage formats, the replay bench and HUD reading on your
  montage, mouse-output and blade-prediction methods on synthetic data, and the Studio label barcode.
- Not run here (no Windows game session, GPU, TensorRT or Roblox Studio): capture.py, detect.py,
  trt_detector.py, anything that sends input, training on real data, and the Luau scripts.
  The prompts include a check for each of these.

Several tests use made-up timings (t4) or synthetic data (t17, t18). They show which method is better,
not the exact numbers you will get. Re-run them with values from your own recordings.

Some test scripts expect the footage as an argument, e.g. `python tests/verify/t15_swing_duration.py path/to/recording.mp4`.
