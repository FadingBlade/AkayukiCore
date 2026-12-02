# Recorder v2 (Prompt 5, tasks 5a-5d)

Written 2 Dec 2026. Design section 8.1 plus the gap report's changes. Coach mode only: the recorder
reads the screen, the keyboard state (GetAsyncKeyState) and raw mouse counts (WM_INPUT), and
sends nothing to the game.

## What it writes

`python tools/akayuki_coach.py --rec-v2 --control-mode free` (or `lock-on`) records as before
(`data/sessions/session_<time>.npz` + `data/video/session_<time>.mp4`, unchanged, so re-reading
still works) and **also** writes `data/sessions/<YYYYMMDD>_<n>/`:

| File | Contents |
| --- | --- |
| `states.npz` | one row per vision reading (~30/s): `t_ms` (int32, ms since the first reading; `t0_pc` = its perf_counter time, the clock of the video's `.times.npy`), `vis` (float16, the reading's own `VIS_COLS` row), `keys` (packed bits of `key_names`: W A S D Shift F E X Space Q G R Z, left / right click), `mouse` (int32 raw counts dx, dy since the previous reading), `intervention` (uint8, 0 in coach mode), `ev_t_ms` / `ev_kind` (hits, deaths, parries, wounds, severs, kills, manual marks) |
| `clips/clips_NNN.tar` | attack clips: `clip_XXXXXX/<frame>.jpg` (96x96 JPEG q90 crop around the main enemy, window 0.3 of the game height) + `clip_XXXXXX.json` (frame indices into `states.npz`, crop boxes, trigger, contacts). A clip starts with the 30 readings before a windup sign (enemy blade turning faster than 6 rad/s, or a threat arrow) or a contact, and ends 15 readings after the last contact (clash, hit flash, kill-feed line, death), or 1 s after the last windup sign with no contact |
| `hard_frames/` | full native frames (JPEG q90 + `.json` with the detections) where BladeNet found an enemy blade with confidence 0.50-0.55, at most one every 5 s (your choice, 2 Dec: ~59 MB per 30 min on the bench clip), at most 400 |
| `meta.json` | game version, control mode, settings, sensitivity, `px_per_count`, aim-dot profile, model file hashes, capture rate, key names, clip / hard-frame settings |

`meta.json` takes its values from `assets/recorder_profile.json` (edit it when something changes);
`--control-mode` and `--game-version` override it. Without a control mode `--rec-v2` refuses to start.

Check any recording: `python tools/akayuki_reccheck.py` (all folders) or `... data/sessions/<folder>`.
It reloads every array, tar shard, JPEG and hard frame and prints the sizes per 30 minutes next to 8.1.

Notes:
- BladeNet only reports blades above its 0.5 threshold (confidence = mean mask probability), so the
  design's "confidence 0.3-0.5" never occurs; "unsure" here is "just above the threshold".
- The hard-frame cap and band are constants at the top of `tools/akayuki_recorder.py` (`HARD_*`).
- Old sessions: `data/sessions/legacy_meta.json` (game version, control mode, what exists). Nothing in
  the old files changed.
- Held-out: `data/heldout/session_20261126_011156.{npz,mp4,times.npy}` (task 5d). Check with
  `python tools/akayuki_reccheck.py --heldout`.

## Steps that need the game (run these yourself)

All in `.venv-live`, Roblox borderless 2560x1440, TEXT SIZE 100%, TANTO OUTLINE on, invert off.

1. **Raw mouse counts (WM_INPUT vs pynput).**
   ```powershell
   .venv-live\Scripts\python tools\akayuki_mouse_raw.py --compare --seconds 15
   ```
   First 5 s on the desktop (counts and pynput should agree if Windows pointer speed is 10/20 with
   "Enhance pointer precision" off), then click into Roblox and keep moving: pynput goes wrong when
   the game locks the cursor, the raw counts keep counting.

   Counts per inch are NOT calibrated: `assets/recorder_profile.json` uses the G HUB setting (3600)
   as the best estimate (your 2 Dec ruler runs disagreed with each other, so they measured the hand,
   not the mouse). The ruler check stays available but is optional:
   `.venv-live\Scripts\python tools\akayuki_mouse_raw.py --known-cm 10 --dpi 3600 --runs 3`
   (one steady slide per run, hold still 4 s, lift back to 0).
2. **Aim-dot calibration** (and again whenever you change the dot):
   ```powershell
   .venv-live\Scripts\python tools\akayuki_dot_calib.py --live --seconds 6
   ```
   Move the mouse slowly in big circles over the game the whole time. Then:
   ```powershell
   .venv-live\Scripts\python tools\akayuki_dot_calib.py --check --seconds 20
   ```
   Target: dot found on >= 95% of frames. If the dot isn't drawn at the Windows cursor position
   (lock-on), calibrate in free mode.
3. **px_per_count**: not measured yet (it needs the dot finder and the raw counts together in game);
   it stays `null` in `assets/recorder_profile.json` until then.
4. **A 20-minute session** with the recorder:
   ```powershell
   .venv-live\Scripts\python tools\akayuki_coach.py --rec-v2 --control-mode free --minutes 20
   ```
   then
   ```powershell
   .venv-live\Scripts\python tools\akayuki_reccheck.py
   ```
   Send me the printed sizes. To time the recorder live, add `$env:AKAYUKI_STAGE_TIMER = "1"` before the
   coach command: the console then prints p50 / p95 for read, track, record and loop once a second.
