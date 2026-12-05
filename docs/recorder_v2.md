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
| `clips/clips_NNN.tar` | attack clips (since 5 Dec each clip's JPEGs are one stored zip member, `clip_XXXXXX.zip`, and the JPEGs use optimised Huffman tables: 27% smaller, same pixels; read with `akayuki_recorder.iter_clip_shard`, see docs/storage.md): `clip_XXXXXX/<frame>.jpg` (96x96 JPEG q90 crop around the main enemy, window 0.3 of the game height) + `clip_XXXXXX.json` (frame indices into `states.npz`, crop boxes, trigger, contacts). A clip starts with the 30 readings before a windup sign (enemy blade turning faster than 6 rad/s, or a threat arrow) or a contact, and ends 15 readings after the last contact (clash, hit flash, kill-feed line, death), or 1 s after the last windup sign with no contact |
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

## Clip modes: steady crop and capture-rate frames (5 Dec 2026)

Two switches for the attack clips the anticipation net (Prompt 6) trains on. **Both are off by
default**, so `--rec-v2` still writes exactly the clips measured above until you switch them on.

```powershell
.venv-live\Scripts\python tools\akayuki_coach.py --rec-v2 --control-mode free --clip-crop steady --clip-rate capture
```

| Switch | Default (v2) | New |
| --- | --- | --- |
| `--clip-crop` | `main`: centre on the main enemy blade, else the name tag nearest the middle, else the last box | `steady`: follow ONE opponent's blade by its track id (`Follower` in `tools/akayuki_recorder.py`) |
| `--clip-rate` | `reading`: one clip frame per vision reading (~30/s) | `capture`: one clip frame per grabbed frame (the coach's `ScreenSource`, 60/s) |

**Steady crop.** The opponent is the tracker's main enemy blade (the one nearest your blade: the
duel you are in); in `lock-on` control mode, the blade nearest the middle of the screen (the camera
keeps the locked target there; the vision has no lock-target reader, so this is the best "locked
target" there is). The crop stays on that track id while it exists. With no blade, the box holds
still for 0.5 s instead of jumping to a name tag, then falls back to a tag. The box moves 60% of the
way per reading; a move of more than half the crop side cuts straight there (a counted switch).
Each clip json gains `opponent`: per reading (`rows`), `src` (`b` blade / `t` tag / null = held),
the blade's track `id`, and its `box` (`[x0, y0, x1, y1]` in full-frame pixels: the hilt-tip box,
or a point box at the tag). meta.json `clips.follow` lists the settings, switches and held readings.

Why tags lose to blades: on the PvE bench clip, many "name tags" the colour rule finds are the red
glow of your own blade, so the old fallback jumped the crop down to your own sword (frame 184:
blade at (1196, 736) px, "tag" at (1020, 936)).

**Capture rate.** A tap thread (`Recorder.attach_source`) takes every grabbed frame and keeps a
1.5x wider window shrunk to 144x144 in a time ring; the vision thread still decides clip start and
end. When a clip ends, each frame gets the box of the reading nearest in time: a frame that was
also a reading uses the exact window the vision thread copied (as in `reading` mode), a frame
between readings is cut from its wide window (the box at grab time is one reading old; at a real
switch to an opponent more than 0.25 crop sides away the cut is clamped to the wide window).
Clip json for `capture`: `frames` = grabbed-frame numbers (the JPEG names), `rows` = the states.npz
row of each frame (the last reading at or before it), `t_ms` = its time on the states clock,
`boxes` = the box it was cut with. **`anticip/dataset.py` (branch `claude/prompt6-anticip-9a21fa`)
reads `frames` as states rows: it must use `info.get("rows", info["frames"])` before it can train
on capture-rate clips** (not changed here). `akayuki_reccheck.py` checks both formats.

### Bench (replay bench, `raw_20261201_193435.mkv`, 2552x1432, 3600 frames, 30/s, Python 3.13, RTX 4070 SUPER)

```powershell
.venv-live\Scripts\python bench\replay_bench.py data\video\raw_20261201_193435.mkv --record --out bench\recorder_v2.json --rec-tag before
.venv-live\Scripts\python bench\replay_bench.py data\video\raw_20261201_193435.mkv --record --out bench\recorder_v2.json --clip-crop steady
.venv-live\Scripts\python bench\replay_bench.py data\video\raw_20261201_193435.mkv --record --out bench\recorder_v2.json --clip-crop steady --clip-rate capture
.venv-live\Scripts\python bench\clip_steadiness.py bench\runs\rec_raw_20261201_193435_py3.13+before bench\runs\rec_raw_20261201_193435_py3.13+steady bench\runs\rec_raw_20261201_193435_py3.13+steady+cap
```

Jump = the crop centre moves more than half the crop side between consecutive readings of a clip.
"Main blade in crop" = the clip frame's states row has the main enemy blade and its midpoint lies
inside the crop; "before contacts" = the same over the 6 readings up to each clash / hit / landed
hit / death (119 readings). Results in `bench/clip_modes.json`.

| Run | Jump rate | Step px p50 / p95 | Main blade in crop | ... before contacts | Clips MB (per 30 min) | Bytes / frame |
| --- | --- | --- | --- | --- | --- | --- |
| `main`, `reading` (before) | 14.1% | 8.9 / 898 | 99.6% | 100% | 7.32 (109.9) | 3460 |
| `steady`, `reading` | **6.1%** | 0.0 / 313 | 99.6% | 100% | 7.31 (109.7) | 3455 |
| `steady`, `capture` | **6.1%** | 0.0 / 313 | 99.6% | 100% | 7.34 (110.2) | 3470 |

38 clips, 2116 frames in every run; pipeline outputs MATCH the run without the recorder in all three
(events_sha1 f1ce0e8b015d, rows_sha1 ba2387c50780). `akayuki_reccheck.py` passes on all three.

What was tried on the way (same bench, `bench/follow_sweep.py` replays the follower over a cached
vision run in seconds; it matches the full runs to ~1.5 points):
- following whoever was followed (blade or tag, re-pick only after 0.5 s): 2.2% jumps but the main
  blade in the crop only 56.5% (37% before contacts): it clung to one person while another attacked.
- waiting N readings before moving to a new main enemy: N = 2: 5.0% jumps, 96.5% / 92.6% before
  contacts; N = 3: 4.9%, 95.3% / 89.5%. **N = 1 (chosen, `FOLLOW_SWITCH_N`)** loses nothing.
  Most of the cut from 14.1% comes from holding still instead of jumping to a tag; the 6.1% left
  are real changes of the main enemy in a crowded PvE arena (169 switches in 2 minutes). In a 1v1
  duel there should be far fewer.
- capture mode cutting every frame with the box known at grab time: 89.5% / 82.2% (one reading
  late at each switch), then with the 1.5x window only: 91.6% / 88.1%, hence the exact window for
  frames that were also readings.

Per-frame cost, ms p50 / p95 (3600 frames):

| Run | record (vision thread) | clip tap (per grabbed frame) | read+track+record |
| --- | --- | --- | --- |
| `main`, `reading` (before) | 0.11 / 0.23 | - | 21.44 / 34.96 |
| `steady`, `reading` | 0.11 / 0.24 | - | 21.08 / 34.87 |
| `steady`, `capture` | 0.11 / 0.26 | 1.03 / 1.32 | 19.89 / 28.78 |

(`read` varies 19.7-21.3 p50 between runs of the same code; the recorder changes nothing in it.)
The steady follower costs ~0.01 ms p95 on the vision thread. The tap's 1.0-1.3 ms per frame runs on
its own thread live (OpenCV's resize releases the GIL); on the bench it runs in the loop, so it is
timed separately and not inside `read+track+record`.

**Capture rate: what the bench can't show.** The bench clip (and every raw clip in data/video) was
recorded at 30/s, so on the bench every grabbed frame is also a reading: the frame count, sizes
and accuracy above are the 30/s case. The between-readings path is covered by
`tests/verify/t24_clip_capture.py` (fake 60/s source, real tap thread, readings on every other
frame: 100 frames over 51 readings, 50 between readings, the enemy within 6% of the crop middle,
reccheck OK; passes on 3.13 and 3.15), not by real footage. Projected from the bench (58.8% of
readings fall in clips, 3470 bytes per frame):

| Capture rate | Clip frames per 60-170 ms arc | Clips per 30 min | Tap CPU (one core, from p50 1.03 ms) |
| --- | --- | --- | --- |
| 30/s (today) | 2-5 | 110 MB | - |
| 60/s (coach `ScreenSource` default) | 4-10 | ~220 MB | ~6% |
| 120/s (`ScreenSource(hz=120)`, not wired to a flag) | 7-20 | ~440 MB | ~12% |

8.1 budgets 300-500 MB per 30 min for clips: 60/s fits with room, 120/s only just (and a busier
session with more time in clips would go over). Extra RAM: the 144x144 frames (~62 KB each: ~4 MB for the 1 s ring at 60/s, up to ~30 MB for an
8 s clip), on top of the reading windows `reading` mode already holds. **Keep `--clip-rate capture` off
by default until a live session confirms it** (steps below).

### Live check for the clip modes (run this yourself)

```powershell
$env:AKAYUKI_STAGE_TIMER = "1"
.venv-live\Scripts\python tools\akayuki_coach.py --rec-v2 --control-mode free --clip-crop steady --clip-rate capture --minutes 10
.venv-live\Scripts\python tools\akayuki_reccheck.py
.venv-live\Scripts\python bench\clip_steadiness.py data\sessions\<the new folder>
```

Send me: the printed `record` / `loop` p50 / p95 and the vision rate (should stay ~30/s, as without
the switches), reccheck's clip MB per 30 min, and meta.json `clips` (`capture_frames`,
`tap_skipped`: should be near 0, `frames_between_readings`, `follow.switches`). Then the same 10
minutes in a 1v1 duel with `--control-mode lock-on` to check the lock-on pick.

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
