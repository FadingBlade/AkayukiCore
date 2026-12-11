# Code audit, 11 Dec 2026: logic errors, reliability, waste

Scope: `akayuki.py`, `akayuki_qt.py`, `tools/`, `anticip/`, `pose/`, `bench/`, `tests/verify/`, Studio Lua (light read).
Models and data files were out of scope. The working tree was main at 3978ee9 plus other sessions' uncommitted work.
That work was left alone: none of the fixes touch their hunks, and items that live in their files are only reported (section 4).

**Nothing is committed.** You get the fixes in the working tree, 7 new tests (`tests/verify/t41`–`t47`), a suite runner
(`tests/verify/run_all.py`) and this report.

How the findings were found and checked:
- Seven reviewers, one per area: vision, coach, bot, recorder, training, launcher, misc.
- Each finding was reproduced with a small script, checked against the library or Windows docs, or both.
- Each fix has a check in a t41–t47 test that **failed before the fix and passes after it**. The failing outputs were saved before any fix.
- Sources used:
  - the pynput source (listener threads are daemons; `Controller.move` = SetCursorPos);
  - Microsoft's docs on `mouse_event` (MOUSEEVENTF_MOVE is relative), WM_INPUT ("must call DefWindowProc so the system can clean up") and DXGI (`DXGI_ERROR_ACCESS_LOST`, a duplication is refused on the secure desktop);
  - Python's `os.replace` / `os.fsync` docs;
  - CLAUDE.md, design section 9 (key whitelist), `docs/game_notes.md`.

Severity: **H** = wrong results or unsafe input now. **M** = wrong results in a case that happens, or lost work. **L** = latent, or cosmetic.

## 1. Fixed (test, before → after)

### Bot (`tools/akayuki_agent.py`, outside the still-guard session's hunks): t41

| # | Sev | What was wrong | Fix | Test before → after |
| --- | --- | --- | --- | --- |
| B1 | H | Exploration picked macros with `random.choice(MACROS)` and ignored `--mask`. A masked key was wanted on 143 of 200 ticks | `vec(...) & mask` | t41: 143/200 ticks → 0/200 |
| B2 | M | F10 only set an Event, so keys stayed held until the main loop came round. If the loop hung (vision, a GPU stall), keys stayed held | Hands has its own F10 listener: `halt()` releases everything under a lock and refuses every later press | t41: no `halt` → crash; now releases all and presses nothing after |
| B3 | M | Only the NEVER_PRESS list (Z, R, M) stood between the bot and the keyboard: any other key would have been sent | `ALLOWED_KEYS` = design section 9 exactly. `_do` and `tap` refuse anything outside it (and count it) | t41: refuses non-whitelisted keys, every whitelisted key still works, the list matches design 9 |
| B4 | M | `roblox_in_front()` matched "Roblox" anywhere in the title (a browser tab "Roblox wiki" counted) and returned True when it couldn't read the window | Exact title `"Roblox"` (same rule as `akayuki_vision.roblox_rect`), and False on an error | t41 |
| B9 | L | Swipes used pynput `move()`, which is SetCursorPos (absolute). In a mouse-locked game that is not a relative look | `_move`: `user32.mouse_event(MOUSEEVENTF_MOVE)` (relative) on Windows | Code reading against the Microsoft and pynput docs only. Not tested here: it needs the game |
| B10 | L | `tap("x")` released X only on the normal path. An exception mid-hold left the draw key held, and `release_all` didn't release X | Release in `finally`, and `release_all` releases X too | t41 |
| B7 | M | Bot sessions weren't tagged with the game version and settings (CLAUDE.md) | `save_session` → `akayuki_recorder.tag_legacy_session` (source "sparring bot") | t43 (T1 checks) |

t39 (still guard) and t40_never_press still pass.

### Coach (`tools/akayuki_coach.py`): t42 (10 failing checks before)

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| C1 | H | Live "next move / wrong" advice, the first rule finding and the sword line were posted to the HUD **without `--overlay`**. CLAUDE.md says live help is practice-only and off unless you switch it on | `Session.live_help` (False unless `--overlay`); `live_advice()` posts those only when it's on. "[collecting data…]" always shows |
| C2 | M | In `session_stats`, a manual GOOD mark (F8) scored −0.5, like a BAD one | `marked_events()` helper: GOOD +0.5, BAD −0.5, used by stats and rewards |
| C3 | M | `rule_findings` "deaths" fallback counted every marked hit as a death | Count only `why == "manual"` death marks |
| C4 | M | Held-out split gap of 12 ticks was shorter than the 16-tick return horizon (RET_TICKS), so the training targets saw held-out ticks | `holdout_masks()`: gap = max(HTICKS, RET_TICKS) |
| C5 | M | An unreadable `model.pt` (e.g. a Git LFS pointer) was skipped silently and the post-session retrain then overwrote it, with no backup | `model_unreadable` → retrain refuses and says why. Every ungated save first backs up through night school's rotation (backups/models, newest 5). The gate stays off after a session, as designed |
| C8 | L | `advice_log.json` was written in place, so a crash mid-write lost the log, and an unreadable log was silently replaced | Atomic write; an unreadable log is moved aside to `advice_log.bad_<time>.json` |
| C9 | L | `_atomic_save` didn't fsync before the rename | flush + `os.fsync`, then `os.replace` |
| T-M5 | M | The coach's sword-model retrain caught **every** error, including "CUDA error: unknown error". Night school then went on exporting with a broken GPU context | Re-raises when `akayuki_night.is_gpu_error(e)` (t44) |

### Recorder, data, model packs: t43 (17 failing checks before)

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| R1 | H | `akayuki_autolabel.py run()` rewrote **every** entry: 776 pseudo labels and 218 hand-checked ("claude") labels would have been replaced by fresh guesses | Skips done entries and anything whose source isn't "auto"; refreshes only its own guesses |
| R2 | H | `Recorder.close()`: the `extra["capture"]` dict replaced meta.json's measured `vision_hz` / `game_area` | Merged: measured values win |
| R3 | M | `states.npz` and meta.json were written in place: a crash at the end of a session lost them | Temp file → fsync → replace. A periodic checkpoint during a session is left as a recommendation (section 3) |
| R4 | M | Clips and hard frames dropped by the writer queue (disk behind) were still counted, so reccheck reported missing clips | `_Writer.put` returns whether it queued; only queued ones are counted |
| R5 | M | Chat bubbles off (a CLAUDE.md fixed setting) wasn't in the profile or meta.json | `"chat_bubbles": false` in `assets/recorder_profile.json`; reccheck fails when any of the 6 fixed settings is missing |
| R7 | L | A pack manifest could name a file outside its folder (`../x.pt`) | `load_pack` refuses it; `akayuki_paths._net` falls back to the main model |
| R8 | L | `reread_rows` returned a bare list on one path and `(rows, covered)` on the other | Always `(rows, covered)` |
| R9 | L | Reread's temp file `session_x.npz.tmp.npz` matched `session_*.npz` globs | `.reread_tmp_<name>` |
| R10 | L | reccheck crashed on an unreadable hard-frame JSON | Reports it as a FAIL line |
| T1/L1 | H | The launcher's coach card couldn't pass the control mode, so coach sessions weren't tagged with game version and control mode (CLAUDE.md) | Coach card "Control mode" choice. Every coach session is tagged in `legacy_meta.json` (game version, control mode or a note that it's unknown, settings, dot calibrated?) |

### Training tools: t44 (6 failing checks before)

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| T-H1 | H | The laptop bundle didn't ship `akayuki_videoread.py`, which BladeNet and reread import at load time, so BladeNet silently never loaded on the laptop. The same was true of `akayuki_still_guard.py` for the agent | Both added to `akayuki_laptop.CODE`. A file that doesn't exist is skipped, as before |
| T-H2 | H | `blade_net.pt`, `range_net.pt` and `agent.pt` were written in place with `torch.save`, with no backup: a crash mid-save lost the model | `akayuki_paths.save_model()`: temp file → fsync → replace, and a file in models/ is first backed up (night school's rotation). Used by the three `train()` functions |
| T-M2 | M | RangeNet held-out leak: depth-helper frames (`helper/<date>_<time>_n`) within 3 s of a held-out frame stayed in training (126 of 1142) | `too_close` reads the helper frame's wall time from its name |
| T-L1 | L | BladeNet's "frames with nearness" count was taken after enemy frames were duplicated, so it was doubled and its gate halved | Counts distinct frames |

### Launcher (`akayuki.py`, `akayuki_qt.py`): t45 (5 failing checks before)

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| L2 | M | Closing the launcher force-killed tools 20 s after Ctrl+C. The coach saves, retrains and writes the report after Ctrl+C, which often takes minutes, so that work was cut off | `finish_jobs()` (both launchers): Ctrl+C, then wait. Every 60 s it asks "keep waiting?"; only "No" force-stops |
| L3 | M | A file picked outside the project whose path starts with the project's (`…\Akayuki AI old\x.mp4`) raised ValueError in the reader thread, and the job hung in "starting" forever | `is_relative_to`. `_run` always ends the job (try/finally) and shows a launcher error |
| L4 | L | Double-clicking a running tool's row in "All tools" stopped it | Opens its sheet instead. Stop stays a deliberate click |
| L6 | L | Stop pressed while a job was starting was lost: the tool ran on | The stop file is written once the process has started |

### Vision and capture: t46 (8 + 5 failing checks before) and the replay bench

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| V1 | H | `Tracker`: after a reading that missed your blade, its turn speed and tip speed were divided by one interval while the blade had moved over two. 4.5 rad/s read as 9.0, over SWING_TURN (6), so it counted as a swing | Divide by the time since the blade was last seen (`prev_own_t`) |
| V2 | H | When the screen grabber thread died, `VisionTrack` kept reading the last frame forever: no error, a frozen picture for the coach and the bot | No new frame → no reading. A dead grabber raises its error; `latest()` / `wait_new()` give no frame, so callers grab the screen themselves |
| V3 | M | DXcam returning None made the capture loop spin a core (12.7 M calls in 3 s) | Waits 5 ms; after 2 s without frames it switches to mss |
| V4 | M | HDR capture: after access was lost (lock screen, UAC), the re-open is refused while the secure desktop is up. The exception ended the capture for good | Keeps the last image and retries every 0.5 s; a released camera stays closed |
| V5 | M | With the game window on another monitor, the DXcam crop was empty (width −24), which led to a ZeroDivision later | A window not ≥90 % on DXcam's monitor is grabbed with mss |
| V6 | L | After a display mode change, the HDR buffer kept the old size | Reallocated when the size changes |
| V7 | L | `akayuki_mouse_raw`: WM_INPUT returned 0 without calling DefWindowProc. Microsoft's WM_INPUT page says it must, so the system can clean up | Passed on to DefWindowProc. The test is a source check; the effect can't be observed without real raw input |

**V8 (added after a live dojo minute, first person):** your-blade tracking flickered.
- **What was wrong:**
  - The reader kept calling ceiling beams and the red edge of the "GO TO THE ARENA" panel your blade: 395 of 1308 readings, confirmed by eye on 6 frames.
  - A look-alike at the same angle alternated with your real blade every reading. The jump filter only counted a jump when the angle also changed by 1 rad.
- **Fix (`Tracker._own_filter`):**
  - A hilt jump of more than 0.15 of the screen in one reading is a jump.
  - A hilt outside `OWN_HILT_ZONE` (x 0.10–0.92, y ≥ 0.30) is not yours. That zone holds 808 of your 815 hand-checked own blades.
- **The recorded minute:** one-reading bounces 11 → 0; hilt jumps over 0.15 58 → 15.
- **Held-out bench (one run):**
  - Timing unchanged: track 0.05 / 0.10 ms; read 10.04 / 13.13 ms is within the noise range above.
  - 370 of 2528 rows change. Enemy columns move too, because the main enemy is chosen relative to your blade.
  - Swing ticks stay at 384. `own_seen` goes 0.713 → 0.699.
  - Events go from 3 to 4 parries (`events_sha1 cbb63c503767`); everything else is the same.
- **Test:** t46 V8 fails 2 of 3 checks on the old code and passes now.

**Replay bench (design 12.1), held-out `session_20261126_011156.mp4`, 16845 frames, CUDA, .venv-live 3.13:**

Four alternating passes (old, new, old, new) with nothing else running. "Old" is `akayuki_vision.py` as it was before the
fixes, including another session's 11-line edit; "new" is with the fixes. Bench code: `bench/replay_bench.run`.

| stage (ms) | old #1 p50 / p95 | old #2 p50 / p95 | new #1 p50 / p95 | new #2 p50 / p95 |
| --- | --- | --- | --- | --- |
| read (FrameReader, not changed) | 10.00 / 13.25 | 9.46 / 12.56 | 9.06 / 11.65 | 10.22 / 13.51 |
| track (Tracker, V1) | 0.04 / 0.09 | 0.05 / 0.09 | 0.05 / 0.10 | 0.05 / 0.10 |
| hud | 0.35 / 0.49 | 0.35 / 0.49 | 0.34 / 0.47 | 0.37 / 0.53 |
| read+track | 10.05 / 13.33 | 9.51 / 12.64 | 9.11 / 11.73 | 10.28 / 13.59 |

Outputs:
- **Events:** identical in all four passes: 226 events (death 12, hit 4, kill 38, parry 3, sever 29, wound 140), `events_sha1 f87f5dca15d4`.
- **Rows:** `rows_sha1` changes from `7c400aeaa628` to `be6e1fd08800`, and each version repeats exactly between its own runs.
  The rows differ in only three columns, all your-blade speeds, which is what V1 is meant to change:

  | column | rows changed (of 2528) | mean old → new |
  | --- | --- | --- |
  | `own_turn_mean` | 453 | 2.360 → 2.181 |
  | `own_turn_peak` | 226 | 5.665 → 5.286 |
  | `own_tip_speed` | 269 | 1.616 → 1.508 |

- **Swings:** ticks over SWING_TURN go from 804 to 759, and `swing_ticks` (the coach's swings) from 410 to 384. The removed ones are
  readings right after a missed blade, where the old code doubled the speed.

How to read this:
- This is a correctness fix, not a speed change. Track p95 moves by 0.01 ms, which is the timer's resolution; the read stage (code not
  touched) varies 11.65–13.51 ms from run to run. By CLAUDE.md's speed rule it neither earns nor loses its place.
- There's no hand-checked swing ground truth for this session, so I can't show that accuracy improved. The evidence is t46:
  a 4.5 rad/s turn with one missed reading reads 4.5, not 9.0.
- **Your call:** keep V1 (recommended: a doubled speed is wrong by construction) or revert just the `prev_own_t` lines.
- Everything trained on old rows (sword model, coach) saw the inflated speeds. A retrain would see the corrected ones; nothing is retrained by this audit.
- V2–V7 are in the live capture path, which the replay bench doesn't run (it reads a video), so they can't change these numbers.

### Anticipation data and the stagger check: t47 (5 failing checks before)

| # | Sev | What was wrong | Fix |
| --- | --- | --- | --- |
| X-M1 | M | `anticip/train.py`: `--heldout data/sessions/x` (relative) was compared to the absolute training list as raw Paths, so the held-out session stayed in training | `drop_heldout()` compares resolved paths |
| X-M2 | M | `anticip/dataset.py`: with a JPEG missing from a clip, `frames.npy` had more rows than labels. After `concat`, every later session's frames were shifted against its labels | Only the first `len(row)` frames are used (existing caches are fixed too, no rebuild) |
| X-M3 | M | `concat` didn't offset `swing_id`, so swing k of every session was judged as one swing (miss recall, false-miss rate) | Offset per session; −1 stays −1 |
| X-M5 | M | `bench/parry_theory/stagger_check.py` timed stagger by frame count / 30 fps. Recorded sessions run below 30/s (25 Nov: 24/s on average; 30 frames = up to 1.65 s), so onset and length were wrong | Real times from `<video>.times.npy` (frame / fps without it) |

**Stagger check with and without the fix.** Both were run into a scratch folder; the committed `bench/parry_theory/stagger.json` is untouched, so regenerate it yourself.

| group | old (frames / 30) | new (real times) |
| --- | --- | --- |
| real (clash or contact) | 8 of 12, lengths 0.30–0.73 s | 8 of 12, lengths 0.41–0.77 s |
| fake | 0 of 32 | 0 of 32 |
| unclear | 2 of 16 | 1 of 16 (one onset was later than 0.17 s in real time) |

The conclusion ("Staggered" marks real contacts, never fakes) is unchanged. Only the measured lengths and onsets move.

Existing anticipation metrics: X-M3 changes nothing for a single held-out session (the usual case). X-M1 only applied when `--heldout` was given as a relative path. Retraining the anticipation model to see the effect is a GPU run that wasn't part of this task.

## 2. Tests and suite

New tests: `t41_audit_bot`, `t42_audit_coach`, `t43_audit_recorder`, `t44_audit_training`, `t45_audit_launcher`, `t46_audit_vision`,
`t47_audit_misc`. All of them run without the game or a GPU (CUDA hidden where it matters). `tests/verify/run_all.py` runs
the whole folder with one Python and marks "skip?" when a test failed for a missing optional package or video.

Suite run with `scratchpad/run_suite.py` (same runner as the baseline), every script in `tests/verify`, both venvs, same PC, GPU visible:

| | before the audit | after |
| --- | --- | --- |
| .venv-live (3.13) | 38 / 45 pass | 44 / 52 pass |
| .venv-lab (3.15) | 42 / 45 pass | 48 / 52 pass |

All 7 new tests pass on both venvs. Every failure, with its reason:

| test | venv | reason | before the audit? |
| --- | --- | --- | --- |
| t5, t17, t18 | live | `sklearn` isn't installed in .venv-live (CLAUDE.md: no package installs there) | same |
| t26 | live | `torchvision` isn't installed in .venv-live | same |
| t16 | both | `pytesseract` isn't installed | same |
| t21 | both | Skips without a footage video (exits 1) | same |
| t29_epoch_sweep | both | Another session's uncommitted `akayuki_duel` change (section 4) | same |
| t37_hdrcap | both | Failed once in the suite run: its live check compares an HDR grab with a normal capture and needs a still screen ("39.8 % identical" while the suite's own windows changed). Run alone afterwards: **6 of 6 passes** (3 per venv, 99.2 % identical) | passed in the baseline. Not caused by V4/V6: the failing check doesn't reach `_next`'s reopen path. It's a flaky live check |

The suite run left `git status` unchanged: no tracked file was modified by the tests.

## 3. Found and left as they are (with the reason)

| # | Sev | Where | What | Why it's left |
| --- | --- | --- | --- | --- |
| C6 | M | coach `_slow_state` → `play_stats`, `rule_findings` | Rescans the whole session once a second / every 10 s, so the cost grows quadratically: 0.6 → 55.9 ms (play_stats) and 0.9 → 59.4 ms (rule_findings) from 5 to 60 min (synthetic: 1 swing/s, 1 hit/10 s) | The replay bench doesn't time the coach's tick thread, so a change there can't be measured before/after as CLAUDE.md requires. Fix when there's a bench for it: running totals plus `bisect` |
| C7 | M | `tools/hud.py` `BloodEvents` | When one update loses 2+ segments they get one timestamp, so a 2–3× faster drain (a second wound) isn't reported | How much a second wound speeds the drain isn't in game_notes. The simple fix adds a spurious wound 3 in simulation. Needs the drain rate from the game, then `hud.py check` on the held-out video |
| C10 | L | coach HUD | Advice shown is one tick (0.25 s) behind the state it was computed on | Live help is off by default now (C1); changing the order changes the advice timing everyone is used to. Measure first |
| C11 | L | launcher coach card | Post-session retraining runs on 3.13 (.venv-live), not .venv-lab | That's how the coach works by design (it retrains in-process after a session). Both venvs pass the training tests |
| R3b | M | recorder | No periodic checkpoint of `states.npz` during a session: a crash loses the session's rows | A checkpoint writer is a feature with its own speed cost. It needs a bench run with `--record` to show it doesn't hurt p95 |
| R6 | M/L | recorder `model_versions` | Lists `models/*.pt` and `*_v*/*` only: pack files and the active pack id are missing from meta.json | Needs the pack picker's state from the launcher, in the coach's session code (a sibling session has open edits there) |
| T-M1 | M | `akayuki_bladenet.py trackcheck` | Scores BladeNet + tracker on the clip frames, but `split()` puts all 60 clip frames in training, so the score is on training frames | The fix changes BladeNet's training set (a retrain): a GPU run, not part of this task. Until then, read trackcheck as a training-set score |
| T-M3 | M | `akayuki_bladenet.py train` | Epoch and threshold are both chosen on the same 151 val frames, so the stored F1 (0.353 at thr 0.8, the top of the grid) is optimistic | Same: changes the gate (MIN_F1) and needs a retrain to measure |
| T-M4 | M | `akayuki_laptop.py verify` | Checks only coach_embed.onnx against PyTorch; bladenet / coach_q / duel_* are never compared | onnxruntime isn't installed in either venv, so a wider check can't run here. Install it in a lab venv and extend `verify` |
| T-L2 | L | bladenet pseudo `self_` frames | 14 of 238 sit within 3 s of a held-out frame | Changes the training set (retrain) |
| T-L4 | L | `akayuki_onnx.py` export | Overwrites models/laptop/*.onnx one by one, meta.json last; a failure halfway mixes old and new | The file carries another session's uncommitted edit; reported to it |
| T-L5 | L | `akayuki_compile.py:73` | Reads `set` as cp1252 on 3.13 and UTF-8 on 3.15 | Latent: no non-ASCII environment values today |
| T-L6 | L | `akayuki_night.py` | `P.BLADE_NET` resolved at import, so the first install into a pack's `mine/` leaves the same night's re-read on the old file | Unverified (no pack active here) |
| L5 | L | launcher sword-finder choice | The coach card always passes `--sword`, so an `AKAYUKI_SWORD` set in the environment never applies to a coach started from the launcher | Which should win is your call; the card shows its choice |
| X-M4 | M | `anticip/train.py` | Training windows are left-padded (the GRU runs through padding), while eval starts from a zero state. Logits differ by up to 0.031 | The fix changes training; needs an anticip retrain on the GPU to show it helps held-out accuracy |
| X-L1/L3 | L | several tests | Print-only checks, or broad excepts that turn crashes into passes | Rewriting older tests is out of scope; new tests use `check()` / `section()` and exit 1 on a failure |
| X-L2 | L | t21 and others | A skip (no footage video) exits 1 | `run_all.py` labels those "skip?". Changing exit codes would hide real failures in old scripts |
| X-L4 | L | tests/verify | Duplicate numbers: t24, t29, t30, t31, t40 (`t40_never_press` committed, `t40_clash_labels` another session's) | Docs and commits cite the numbers; renumbering would break those references. New tests start at t41 |
| X-L5 | L | `sword_model_compare`, `overlay_bench` | Nearest-rank percentiles, while the replay bench (`tools/akayuki_timing.py`) uses numpy's linear ones | Small differences only; the replay bench numbers are unaffected |
| X-L6 | L | `t40_never_press` | One check is a tautology | Committed test of another session's area; the real guard is now also checked by t41 (B3) |
| tests | — | `tests/verify/replay_bench.py` | An old prototype of `bench/replay_bench.py` | Not provably unused (`docs/gap_report.md` and `docs/PROMPTS.md` cite it), so not deleted |

## 4. In other sessions' files (reported to them, not edited)

Also in the shared notes folder: `code_audit_for_siblings.md`.

- **B5, `tools/akayuki_duel.py` (sword-model v3 session, uncommitted, still changing).** The bot reviewer flagged the duel ensemble path as reporting n = 0 members. **Not re-verified here:** I couldn't reproduce it from the current `DuelEnsemble` / `_train_ensemble`. Re-check once that session is done.
- **B6, `tools/akayuki_still_guard.py:79` (still-guard session, untracked).** `stag = v[VI["staggered"]] > 0.0`, while `akayuki_clash.STAG_SHARE` and the coach use 0.3. A single misread reading puts the guard into "staggered".
- **B8 (latent), `akayuki_agent.py`, the still-guard hunk.** The agent's parry flag lands in the impact column.
- **T-L3, `akayuki_onnx.py`.** No `clash_learned` in the duel meta, so a v3/v2plus laptop bundle shows no clash odds.
- **t29_epoch_sweep fails on both venvs (before and after this audit).** The uncommitted duel change makes `session_arrays(d, path)` take 2 args, while the test's mock is `lambda d:`. `load_sessions`' `except Exception: continue` swallows the TypeError and returns None.

## 5. What you need to run yourself

1. **Review and commit when you're happy.** Nothing is committed. Files with audit edits:
   - `akayuki.py`, `akayuki_qt.py`
   - `assets/recorder_profile.json`
   - in `tools/`: `akayuki_agent.py`, `akayuki_coach.py`, `akayuki_recorder.py`, `akayuki_reccheck.py`, `akayuki_autolabel.py`, `akayuki_models.py`, `akayuki_paths.py`, `akayuki_reread.py`, `akayuki_laptop.py`, `akayuki_bladenet.py`, `akayuki_range.py`, `akayuki_vision.py`, `akayuki_hdrcap.py`, `akayuki_mouse_raw.py`
   - `anticip/train.py`, `anticip/dataset.py`
   - `bench/parry_theory/stagger_check.py`
   - `tests/verify/t41`–`t47`, `tests/verify/run_all.py`

   Other sessions also have uncommitted edits in agent, coach, duel, vision and onnx. Stage hunk by hunk (`git add -p`) if you commit them separately.
2. **Rerun the suite on your own** (about 10 minutes per venv). Run it with a still screen, for t37:

       .venv-live\Scripts\python tests\verify\run_all.py
       .venv-lab\Scripts\python tests\verify\run_all.py

3. **Things that need the game (not run here):**
   - The bot's relative swipes (B9): a short dojo session with the sparring bot.
   - The coach's live help switch (C1): start the coach without "Live HUD overlay" and check that the HUD shows only "[collecting data…]".
   - With the overlay, the advice comes back.
4. **Regenerate the stagger check** if you want the corrected numbers in the repo: `python bench/parry_theory/stagger_check.py`.
5. **Optional retrains** to pick up the training-side fixes (each one backs up the old model first now):
   - BladeNet / RangeNet (T-M2, T-L1);
   - the coach and sword model, if you want them on the corrected own-blade speeds (V1).

   Measure each on the held-out session before keeping it, as CLAUDE.md asks.
