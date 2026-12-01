# Gap report: your AI vs the design (Prompt 0)

Written 30 Nov 2026. No code was changed. Sources: `docs/akayuki_design.md` (all sections),
`CLAUDE.md`, `docs/PROMPTS.md`, `docs/game_notes.md`, every `tools/akayuki_*.py` file, `docs/DEVELOPMENT_NOTES.md`,
the checkpoints in `models/`, and the 8 recordings in `data/sessions/`.

**Short version.** You already have a working coach: shared screen capture, BladeNet (your
blade, enemy blades), a blade tracker, kill-feed / death / status readers, session video with
re-reading, an outcome-learning coach network, a GRU "duel" model, a Markdown report with advice
tracking, a laptop mode and a nightly retrain. The design's core pieces are still missing: fighter
pose keypoints, body zones, the HUD bars (health, poise, dashes, ping, score), per-frame state
logging, the anticipation network, and the input safeguards. Two things need attention before any
new feature:

1. **`tools/akayuki_agent.py` can press keys that CLAUDE.md forbids.** Its key list includes `r` (wipe)
   and `mouse_right`, and only `e` and `q` are masked by default (`tools/akayuki_agent.py:88`,
   `Hands._do` at `:348`). It has no whitelist at the input call, no F8 kill switch, and no
   watchdog. Don't run `tools/akayuki_agent.py play` without `--dry-run` until Prompt 11 is done.
2. **Your recorded data is too coarse for the design's timing work.** States are saved 4 times a
   second (0.25 s ticks); swings last 50 to 170 ms. Only 2 of 8 sessions have video, at 960x518 and
   about 24 to 27 frames/s. The design's reaction-time, label-shift and time-to-contact numbers all
   assume per-frame data at 60 fps or more. Recorder v2 (Prompt 5) should come before the detector
   work (Prompt 3), not after it.

---

## Your answers (30 Nov) and what they change

| # | Your answer | What it changes |
| --- | --- | --- |
| 1 | The 8 sessions were recorded two versions behind, so on **1.4.2** | All legacy sessions get `game_version: 1.4.2`. 1.4.2 had no "swing without lock-on" mode, text-size setting or aim-dot setting (those came in 1.4.3 and 1.4.4), so control mode is the default one and the settings are "not applicable". Hitboxes behave as in 1.4.2 (follow the body). The final held-out test must be a new 1.4.4 session (see 6). |
| 2 | A slash to the chest or head kills at once. A slashed arm or leg makes you bleed; two cut limbs bleed you out. A graze to chest or head bleeds, and so does a stab. You die when the 20 segments are empty from blood loss | The 20-segment bar is a **blood** bar that drains while you bleed, not a per-hit damage bar. See "New: wounds and bleeding" below. |
| 3 | The aim dot is customised by each player in settings | No fixed colour anywhere in the code. `DotFinder` (cyan dot, red ring) matches your current setting; it becomes a calibrated profile stored in `meta.json`, and a calibration step rebuilds it whenever you change the setting. Only your own dot is ever on your screen, so opponents' settings don't matter. |
| 4 | Keep your own hotkeys | The coach keeps F7 = HUD toggle, F8 / F9 = manual good / bad marks, F10 = stop. The bot uses the agent's existing F9 = pause and F10 = stop (stop = release everything and end), and manual marks are switched off while the bot runs so F9 means one thing at a time. The design's F7 pause / F8 kill switch are dropped. |
| 5 | First "stay on 3.15"; then (same day) **go with the design: live on 3.13, training on 3.15** | Why 3.13 is the right call, checked with dry runs on 30 Nov: on 3.15 there are no wheels for onnxruntime / onnxruntime-gpu or for TensorRT's Python bindings (`tensorrt` only resolves to a 10.0.0b6 beta stub); on 3.13 there are (onnxruntime-gpu 1.32.0, `tensorrt_cu13_bindings` 11.5.0.63), and torch 2.15.0+cu134 exists for both. All `tools/akayuki_*.py` files compile on 3.13; the only 3.15-only feature is the sampling profiler (`tools/akayuki_check.py --profile`), which now tells you to start a 3.15 coach session for profiling. `.venv-live` (3.13.17) was created on 30 Nov with torch 2.15.0+cu134 (CUDA works), setup/requirements.txt and your local DXcam 0.3.0. In it, `tools/akayuki_check.py --quick` gives the same result as on 3.15 (7 pass, 1 warning: the laptop bundle is older than `model.pt`/`duel.pt`; BladeNet held-out F1 0.49 on both, lower than the 0.54 stored in the checkpoint because the check uses today's label set), and `tools/akayuki_vision.py --calib` passes 15/15 on both. Not tested on 3.13 yet: a live coach session with the game (needs Roblox open). Prompt 1 pins it and adds `.venv-lab`. ultralytics pulls in `opencv-python`, which clashes with `opencv-python-headless`: install it with care in Prompt 1. |
| 6 | Hold out `20261126_011156` if I'm sure | Yes, with two caveats. (a) It's the right choice among the old sessions: newest, after the kill-feed glyph fix (its wound / sever / kill counts are plausible), and it has video. (b) BladeNet already trained on frames collected during it (`live_20261126_01*.jpg`), so BladeNet's score on it isn't clean; new models must exclude those frames. (c) It's 1.4.2 footage, so it's the held-out set for legacy data only; the first recorder-v2 session on 1.4.4 becomes the main held-out session. The file is not moved yet: task 5d moves it, because moving it now would change what the current coach trains on. |
| 7 | Yes, live help is practice-only | Task 8a (practice-only switch for PARRY HERE, threat radar, best-move advice) moves to the front: it's the first code change, before Prompt 1. |
| 8 | 2560x1440 at 180 fps | A frame every 5.6 ms, so "±1 frame" checks become ±5.6 ms. Your game currently runs windowed (2552x1377 game area); play borderless at 2560x1440 so HUD fractions stay fixed. Capture can run at 180 for the cheap readers (cursor dot, blood bar, flash), while the detector and anticipation net run at whatever rate fits the bench budget; recorder v2 logs states every captured frame, images only around attacks. If Roblox's own frame-rate cap is below 180, set it to at least 180 or the game renders fewer frames than the monitor shows. HDR is off (answered later on 30 Nov), so capture uses DXcam's faster DXGI path. |
| 9 | Right click (switch between enemies) is allowed | Right click joins the whitelist. Q (lock on / off) was approved later on 30 Nov, so the bot uses the game's lock-on itself. |
| 10 | The bot has never controlled your inputs | No risk from past runs. `agent.pt` doesn't exist; leave `tools/akayuki_agent.py play` unused until Prompt 11. |

### New: wounds and bleeding (from answer 2)

This replaces the design's "contact = bar loses a segment" and your code's "red flash with no death
= hit taken":

| What happened to you | What the screen shows | Event to record |
| --- | --- | --- |
| Slash to head or chest | death screen with the bar still (nearly) full | `killed_outright` (zone: head or chest) |
| Arm or leg slashed | bar starts draining; a second cut limb drains it to empty | `bleed_start` (limb), later `bled_out` |
| Graze to head or chest, or a stab | bar starts draining | `bleed_start` (graze / stab) |
| Bar reaches 0 | death screen with an empty bar | `bled_out` |

- The blood-bar reader looks for the **start** of a drain (a steady bar that begins to fall), not for
  each lost segment. One wound = one event. A faster drain after a second wound marks a second
  wound; the drain rates per wound type are measured from your recordings, not assumed.
- Death screens are split into "killed outright" (bar still high) and "bled out" (bar empty). That
  is a coaching number on its own: how many deaths came from leaving your head and chest open, and
  how many from accumulated bleeding.
- The opponent side matches the kill feed you already read: "Wounded X's body" = graze or stab,
  "Severed X's arm/leg" = limb cut, "Killed X". Two severs on one opponent mean they will bleed
  out: the report tracks limbs cut per opponent.
- Zones carry different stakes: head and chest are lethal, arms and legs start a bleed. The
  anticipation net keeps its 6 zones, but the defence and the report weight head/chest threats
  higher, and "you blocked the lethal zone and took a limb instead" counts as a partial success.
- Your current "hit taken" events (red flash with no death within 3 s) are probably bleed starts.
  Task 4a checks that against the bar on your recordings.

---

## 0. What you have (inventory)

**Recordings** (`data/sessions/`, one `.npz` per session, 133 minutes in total):

| Session | Length | Vision columns | Video | Notes |
| --- | --- | --- | --- | --- |
| 20261124_114614 | 24.0 min | none | no | frames, keys, marks only |
| 20261124_181833 | 1.4 min | 30 | no | 30-column version: labels known to be wrong, the duel model skips it |
| 20261124_182718 | 6.8 min | 30 | no | same |
| 20261124_205245 | 31.4 min | 32 | no | |
| 20261124_211121 | 12.1 min | 32 | no | |
| 20261125_133353 | 20.1 min | 32 | no | |
| 20261125_195556 | 26.7 min | 54 (re-read) | 960x518, ~24 fps | kill feed logged 566 wounds vs 11 severs: the glyph-count bug from DEVELOPMENT_NOTES (fixed mid-session), so its landed-hit labels are skewed |
| 20261126_011156 | 10.5 min | 54 (re-read) | 960x518, ~27 fps | cleanest session (72 flashes, 66 wounds, 80 severs, 34 kills) |

Each file holds `frames` (112x64 RGB thumbnails, one per 0.25 s tick), `actions` (12 keys held),
`mouse` (8 cursor-dot numbers per tick), `vision` (one row per tick, `akayuki_vision.VIS_COLS`),
`events`, and in the newest ones `ev_list`, `reward` and `tick_pc`. None has a `meta.json`, game
version, control mode or settings record. `data/heldout/` and `data/synth/` don't exist yet.
`data/blade_frames/` holds 1,154 JPEGs (960 wide) and `labels.json`: 628 labelled frames,
346 enemy swords, as hilt/tip points (from the README).

**Trained models** (`models/`), read from the checkpoints:

| File | Network | Input | Output | Held-out score stored in the file |
| --- | --- | --- | --- | --- |
| `blade_net.pt` | `akayuki_bladenet.BladeNet`, small U-Net, 0.93 M parameters | RGB frame resized to 384x208, plus up to 3 full-resolution close-ups around enemy name tags in the same batch | 6 heat maps at 192x104: enemy line/hilt/tip, own line/hilt/tip, turned into hilt-to-tip segments by `blades_from_prob` | enemy F1 0.54 whole frame (README: 0.52 with close-ups, read like the coach), own blade 94%, 472 training frames |
| `range_net.pt` | `akayuki_range` RangeNet, 87 k parameters | 64x64 crop around each found sword + its position/length/angle | nearness 0 (far) to 1 (near), taught by Depth Anything V2 Small | rank correlation 0.70 with the depth model, same near/mid/far 73% (the README quotes 0.77 / 76% for an earlier version) |
| `model.pt` | `akayuki_coach.Net`, 0.35 M parameters | two stacked 112x64 frames (6 channels), plus a 12-key action vector for the heads that need it | `policy`: 12 key logits (your habits); `q`: outcome in -1..1 for a given key combination; `fwd`: next frame as 16x28 grey | early-stopped on the last 10% of each session |
| `duel.pt` | `akayuki_duel.DuelNet`, GRU 128, 0.13 M parameters | 8 ticks (2 s) of 73 numbers: 54 vision + 12 keys + 7 cursor | outcome logits for impact / parry / hit in the next 1.5 s given an action (12 keys + cursor dx, dy, speed); enemy blade next tick (8 numbers); style (3) | trained on 24,107 moments, 2,590 impacts |
| `depth_anything/` | Depth Anything V2 Small | full frame | relative depth | teacher only, ~63 ms per frame |
| `laptop/*.onnx` | FP16 ONNX copies of BladeNet, coach net and duel net | same as above | same | DirectML on the laptop |
| `agent.pt` | `akayuki_agent.Policy` | | | **not present** (never trained, or deleted) |

**Live loop as it runs today** (`akayuki_coach.Session.run`): one `ScreenSource` thread grabs the
Roblox client area (DXcam DXGI, WinRT with HDR on, or mss); `VisionTrack` reads it 30 times a
second on a 640-wide working image; flash and cursor watchers run as separate processes on a
shared-memory ring (`tools/akayuki_watch.py`); the main loop samples everything every 0.25 s into one
row. Measured in your notes: 28.7 readings/s, 25 ms median, 42 ms p95 per reading on the desktop
(2552x1377 game area, RTX 4070 SUPER).

---

## 1. What your AI already does, by design section

| Design section | Your code | Status |
| --- | --- | --- |
| 1 Session report | `Session.write_report` (`tools/akayuki_coach.py:1781`): rule checks, cursor stats (`dot_insights`), sword insights (`akayuki_duel.sword_insights`), exchanges and openers (`akayuki_duel.exchanges`, `exchange_insights`: "opening with dash won 97% vs 80%"), event-reading accuracy (`event_check`), advice judged against last session (`judge_advice`, `reports/advice_log.json`) | Partly. No reaction time, timing error per zone, poise timeline, stagger punishes, or clips |
| 1 Mistake clips | Session video + times (`VideoRecorder`, `tools/akayuki_vision.py:1628`); report lists mistakes with timestamps | Partly: timestamps, no cut clips with the tell marked |
| 1 Tells library | none | Missing (needs the anticipation net) |
| 1 Drill recommendations | advice lines from `Session._advise` / `allowed_candidates` / `MIN_GAIN`, tracked across sessions | Partly: key-combination advice, not drills |
| 1 Practice cues | live HUD (`Hud`, `HudOverlay`): best move, threat radar, "PARRY HERE" ring (`VIS.parry_point`) | Visual, not audio, and on in every match (see 2.12) |
| 1 Progress tracking | `advice_log.json`, `session_stats` per session | Partly |
| 2 Architecture: threads + newest-item mailbox | `ScreenSource` (`tools/akayuki_vision.py:261`) is a newest-frame mailbox (`wait_new`, Condition + seq); `VisionTrack` is a separate thread; the video encoder drops frames instead of queueing; watchers in processes | Mostly done |
| 2 `StageTimer`, latency budget | readings/s on the HUD; `tools/akayuki_check.py --profile` flame graphs | Partly: no per-stage p50/p95 |
| 3 Two environments | global Python 3.15.2 (torch 2.15.0+cu134, desktop) and 3.13 (laptop DirectML) | Different (see 2.1) |
| 4.1 Capture | `ScreenSource`, `roblox_rect` (finds the "Roblox" client area every second), DXcam colour check for HDR | Done, and more robust than the design's |
| 4.2 Detection: opponent box + 7 keypoints | BladeNet gives hilt and tip of every blade (2 of the 7 points), no body, no boxes | Partly |
| 4.2 Your own fighter | BladeNet own-blade maps (94%); colour rules as fallback (`FrameReader._own_blade`) | Blade only |
| 4.2 Sword cursor | `akayuki_watch.DotFinder` (cyan dot, red ring) at 30/s | Done (different colour from the design's text) |
| 4.2 Which fighter is the opponent | name-tag colour finder (`FrameReader._names`), blade tracks tied to tags (`BladeTracks.near_tag`), main enemy = blade nearest yours (`Tracker._feed`) | Different method |
| 4.2 Hits you land, kills | kill-feed "+XP" reader (`FrameReader._feed`, `_feed_shape`), live, wound / sever / kill from text shape | Done live; no body part, no OCR |
| 4.2 Hits you take | red screen-edge flash (`_hit`) + death-screen template (`_death`, `assets/templates/death_buttons.png`) | Different method; no 20-segment bar reader |
| 4.2 Dash charges, poise bars, ping, score | not read. Status text above the poise bar is read: Staggered / Weakened / Safe zone (`FrameReader._status`) | Missing except stagger state |
| 4.3 Crop that follows the opponent | BladeNet runs on the whole frame plus close-ups around up to 3 name tags (`_enemy_crops`) | Similar idea, different form |
| 5 Anticipation network | none. Nearest equivalents: tracker velocity × 0.25 (`Tracker.enemy_prediction`, `PRED_VEL`) and DuelNet's enemy-next-tick head (`TIP_LEARNED`) | Missing |
| 5.2 Auto-labeller | events from kill feed, flash, death, clash/parry (`Tracker._feed`), rewards (`event_rewards`, `returns`) | Different: event labels per 0.25 s tick, no time-to-contact or zone |
| 6 Camera / aim | agent `--follow` (P-controller on the dot, `follow_step`), `Hands.look` | Different (see 2.10) |
| 7.1 Timed defence | "PARRY HERE" ring on the HUD only; agent has none | Missing |
| 7.2 Policy | `akayuki_agent.Policy`: 2 frames + dot + vision → key logits + mouse regression, 4 Hz, behaviour cloning weighted by outcome | Different (see 2.9) |
| 7.3 Key gates | `akayuki_agent.decide`: EMA smoothing + on 0.5 / off 0.35 thresholds | Partly (no minimum hold) |
| 7.4 Difficulty, drills | none | Missing |
| 8.1 Session format | one `.npz` per session + MP4 video + `.times.npy` | Different (see 2.6) |
| 8.2 Split by session | coach/duel: last 10% of each session; BladeNet: blocks of neighbouring frames | Different (see 2.7) |
| 8.3 Correction loop | agent records its own sessions (`session_agent_*.npz`), trains only on their good moments | Partly (no takeover key) |
| 8.4 Offline RL | coach `Net.q` head learns discounted reward (kill 1.0, sever 0.3, wound 0.1, parry 0.15, hit -0.3, death -1) | Similar in spirit (an outcome model, not IQL) |
| 8.6 / 14.5 Training speed | AMP FP16/bf16, channels-last, one-cycle LR, early stopping, data on the GPU, DataLoader workers | Done |
| 9 Safeguards | coach: sends nothing (pynput listeners only). Agent: focus check by window title (`roblox_in_front`), F9 pause, F10 stop, release-all on crash, `--mask` | Partly; whitelist and watchdog missing |
| 10 Verification | `tools/akayuki_check.py` (11 health checks), `tools/akayuki_vision.py --calib` (15 calibration images), `bladenet check` / `trackcheck`, `range check` | Your own test suite; the design's t1-t21 are separate |
| 12 idea 1 Replay bench | `tools/akayuki_vision.py --video`, `tools/akayuki_reread.py` re-run the vision over session video | Partly (no stage timing) |
| 12 idea 3 Pre-label then correct | BladeNet suggestions in the labeller, `tools/akayuki_autolabel.py`, `bladenet selftrain` | Done for blades |
| 12 idea 12 Experiment tracking | night-school reports, model backups | Partly |
| 13 Studio recreation | none | Missing |
| 14.1/14.2 Fast inference | BladeNet FP16 in a CUDA graph per batch size (`BladeDetector._prob`), OpenCV resize path, CPU blob finding, `OMP_WAIT_POLICY=PASSIVE`, fixed-deadline pacing | Partly done (no TensorRT, no GC control) |

Extras you have that the design doesn't mention: threat arrows (red chevrons for enemies locked
on from off-screen, `_arrows`), the "Weakened" state, RangeNet + depth helper for distance, dual
wield (second blade per name tag), session video with re-reading by newer models, self-training,
nightly retraining with "install only if at least as good", laptop mode, and advice tracking.

---

## 2. Where your code differs from the design, and which way is better

**2.1 Python environments.** Design: live on 3.13 in `.venv-live`, training on 3.15 in `.venv-lab`.
Yours: everything on global 3.15.2 (torch 2.15.0+cu134, DXcam, WinRT) on the desktop; 3.13 only for
the laptop's onnxruntime-directml. *Unclear.* The design's reason (TensorRT and DXcam reach new
Pythons late) applies only once you use TensorRT, which isn't installed. Your 3.15 setup works today
and `tools/akayuki_check.py --profile` uses 3.15's `profiling.sampling`, which 3.13 lacks. CLAUDE.md makes
3.13 a hard rule, so this is your call (question 5). **Decided 30 Nov: the design's way (3.13 live,
3.15 lab); see answer 5 at the top.**

**2.2 Capture.** Design `capture.py`: `FindWindowW("Roblox")`, DXcam region capture, present timestamps.
Yours: whole-monitor DXcam crop with a colour check that rejects DXGI when HDR is on, then WinRT, then
mss. *Yours is better for this PC* (HDR made DXGI 1.36x too bright in your measurement). Missing
from yours: DXcam's present timestamp (you stamp `perf_counter` at publish time), which the frame-age
check in Prompt 2 needs.

**2.3 Detector: BladeNet vs YOLO26n-pose.** Design: one `fighter` class, box + 7 keypoints, blade-type
classifier, tanto classes. Yours: a U-Net that finds blade segments (hilt, tip) for your blade and every
enemy blade, plus name tags by colour. *Design better for what comes next:* body zones (head, torso,
arms, legs), distance from box height, and the anticipation net's crop all need a fighter box and
body keypoints, which BladeNet can't give. *Yours better today:* it already works (enemy F1 about
0.52, own blade 94%), handles several blades and dual wield, and has 628 labelled frames behind it.
Keep BladeNet running and build the pose model next to it; your hilt/tip labels become 2 of the 7
keypoints and your BladeNet becomes the pre-labeller for them.

**2.4 Hits taken: red flash + death screen vs 20-segment bar.** *Unclear.* Your notes (24 Nov) say
"in this game one hit usually kills", which is why you count a flash with no death after it as a
hit. The design (0b) reads a 20-segment bar that loses segments per hit (16/20 and 9/20 in the
montage). Both may be true in different modes or blades; that changes what a "contact" label is
(question 2). The bar reader is cheap (test 21: about 0.2 ms) and should be added in any case; keep
the death template, which scored 10/10 and 8/8 in your checks.

**2.5 Hits landed: live "+XP" shape reader vs offline OCR.** Yours reads new gold "+XP" lines live
and classes them by width/height ratio (wound / sever / kill) with no OCR. Design: offline OCR with
voting, which also gives the body part (13/15 events, 11/15 with body part in test 16). *Both:* yours
is right for live use (no Tesseract, ~0 cost); the design's adds the body part, which the zone stats
need. Add OCR offline, keep yours live. Your notes also list a gap: 2-digit-XP kills (+50/+55/+60)
count as severs.

**2.6 Session format.** Design 8.1: a folder per session with per-frame float16 `states.npz`, packed
action bits, raw mouse dx/dy, 96x96 attack clips in tar shards, hard frames and `meta.json`. Yours:
one `.npz` with 112x64 thumbnails and one vision row per 0.25 s, plus full video at 960x518.
*Design better for the timing work:* a 0.25 s tick is longer than most swings, so reaction time,
the label shift (12 frames = 0.2 s) and time to contact can't be measured from your rows, and the
video is shrunk and re-encoded. *Yours better for re-reading:* keeping the whole video lets every new
model re-label old sessions (`tools/akayuki_reread.py`), which the design's attack-only clips can't do.
Recommendation: recorder v2 writes the design's per-frame folder *and* keeps your video, in a new
folder layout that the current `session_*.npz` glob doesn't pick up. Keep the old `.npz` writer for
`model.pt` and `duel.pt` until they're retrained on the new format.

**2.7 Train/validation split.** Yours: the last 10% of each session (coach, duel), and blocks of
neighbouring frames (BladeNet). Design 8.2: hold out whole sessions. *Design better:* the same map,
opponent and lighting appear in both halves of a session, so your held-out numbers are optimistic.
Nothing is held out at session level yet (question 6).

**2.8 Swing detection and prediction.** Yours: a swing is your own blade turning faster than 6 rad/s
(`SWING_TURN`); enemy prediction is the tracked velocity scaled by 0.25, because full velocity was
worse than no prediction on your labelled clip (0.114 vs 0.050 screen heights). Design: the opponent's
tip moving toward you defines a swing, and a learned 150 ms path beats extrapolation (test 18:
19.9 px vs 51.0 px). *These agree:* both show straight-line extrapolation is poor; the design's learned
predictor is the fix. Your 6 rad/s rule for *your* swings stays useful for the report.

**2.9 Policy: `akayuki_agent.Policy` vs the design's GRU.** Yours: CNN on two frames + 60 features,
outputs key logits and mouse moves as regression, at 4 Hz, no label shift. Design: GRU on 30 state
numbers per frame, mouse as 20 bins per axis sampled at run time, label shift by your reaction time,
key gates. *Design better:* test 17 (re-run below) showed regression collapsing two-way choices into
almost no movement (0.4% realistic moves vs 82.5% for bins), and at 4 Hz the agent decides once per
quarter second while swings take 50-170 ms. Keep your agent file untouched and build the new policy
next to it.

**2.10 Aim.** Yours: `--follow` moves the mouse so the on-screen cursor dot follows a predicted target,
using the dot's live position as feedback, plus `Hands.look` for camera turns. Design: Q lock-on first,
`LeadAim` only as a fallback. *Design better* if lock-on works as the Trello says; your dot-feedback
idea is still the right way to *steer the blade* (design 7.2 leaves that to the policy's bins).

**2.11 Opponent selection.** Yours: the blade nearest your blade, with name tags as anchors. Design:
match the name under the score banner to a nameplate. *Unclear:* yours is free and works in the shared
arena most of the time; the design's needs OCR of the banner. Worth adding when the HUD reader exists,
because 1.4.3 lets bystanders pass through duelists.

**2.12 Live help during public matches.** Your HUD shows "PARRY HERE", a threat radar of enemies
locked on from behind, and best-move advice in every match. The design's Summary says live cues
belong in the dojo, private servers, or with friends who know, and calls live help against real
opponents in public matches cheating under Roblox's rules. *Design better* (it's the rule you set in
CLAUDE.md too): add a practice-only switch so the live layers are off unless you turn them on
(question 7). Post-session reports are fine anywhere.

**2.13 Input safeguards.** Design 9: whitelist at the `SendInput` wrapper, F8 kill, F7 pause, focus
guard, watchdog (250 ms), release-all on every exit, sanity limits, config lock. Yours (agent only):
title-based focus check, F9 pause, F10 stop, release-all on crash, a `--mask` list that defaults to
`e q` and can be emptied from the command line. `KEYS` includes `r` and `mouse_right`; `Hands.tap`
can press any key; `Hands.look` uses the old `mouse_event` call. *Design better, clearly.*
Also a hotkey clash: the coach already uses F7 (HUD toggle), F8/F9 (manual good/bad marks) and F10
(stop), while the design wants F7 = pause and F8 = kill switch (question 4).

**2.14 Keys recorded.** Yours records 12: W A S D Space Shift E Q R F, left and right click. Not
recorded: X (calm draw: your notes show you pressed it), G, K, Z. *Design better* for coaching
calm-draw use; adding keys changes `model.pt`'s input size, so do it in recorder v2 and leave the old
key vector as is.

**2.15 Cursor movement.** Yours: pynput absolute positions → dx, dy per tick (`MouseTrack`), and the
on-screen dot position at 30 Hz (`DotTrack`). Design: raw mouse dx/dy from pynput every frame for the
policy's bins. *Unclear:* your own comment says the game may keep re-centring the cursor, so absolute
positions can cancel out. Raw input (`WM_INPUT`) gives true counts; pynput may not. Check in Prompt 5
by moving the mouse a known amount in game.

**2.16 Resolution handling.** Yours: every HUD position is a fraction of the game area (works at
2552x1377 and 960 wide). Design code: fixed 1920x1080 pixels (`HealthBar.XS = linspace(646, 1274)`,
`f[1010:1040]`). *Yours better:* the design's HUD code crashes on your footage (see section 5).

**2.17 Inference speed work.** Already done in your code: BladeNet FP16 in a CUDA graph (2.8 → 2.5 ms),
OpenCV area resize (19-40 ms → about 4 ms), CPU blob finding, passive OpenMP threads, fixed-deadline
pacing, watchers in processes. Not done: TensorRT, `gc.freeze`/GC control, process priority, per-stage
timers. Prompt 10 should start from these, not repeat them.

---

## 3. Design assumptions that don't match your code, models or data

| Area | Design assumes | Your code / data | Effect |
| --- | --- | --- | --- |
| Detector classes | `fighter` box + 7 keypoints, 6 blade types, `thrown_tanto`, `landed_tanto` | blade segments (enemy / own), name tags; no body, no blade type, no tanto | zones, distance-by-height and the 96x96 crop need a new model |
| Anticipation inputs | 16 frames of 96x96 opponent crops + 8 aux numbers (box, tip/hilt vs chest, opponent poise) | no crops saved, no chest keypoint, no poise reading | needs Prompts 3-5 first |
| Anticipation outputs | zone (6), tip path (9 points), time to contact, 16-number summary | none exists | new model |
| Policy state | 14 numbers incl. my HP, my poise, enemy HP, dash charges, aim error, parry busy | 54 vision columns per 0.25 s; none of HP, poise, dashes, ping | state vector must be rebuilt after Prompt 4 |
| Policy outputs | W A S D, Shift, F, left click (draw-cut vs thrust), X, Space, dx/dy as 20 bins each | 12 key logits incl. R, Q, E, right click; mouse dx/dy regression | new policy file |
| Frame rate | capture 120-144 fps, labeller `fps=60`, state rows per frame | capture up to 60 Hz (DXcam `target_fps=self.hz`, `hz=60`), vision 30 Hz, state rows 4 Hz, video ~24-27 fps | ±1-frame checks mean ±40 ms on your video, not ±17 ms |
| Resolution | 1920x1080 HUD pixels; latency budget at 1280x720 | game area 2552x1377 on a 2560x1440 HDR monitor; work image 640 wide; video 960x518 | HUD code must use fractions; latency targets need re-measuring |
| Sword cursor | "red dot" (4.2, 0b, 0f) | cyan dot with a red/pink ring (`DotFinder`, `akayuki_autolabel`) | check after the 1.4.4 aim-dot settings (question 3) |
| Hits taken | 20-segment bar, several hits per life | red flash + death screen, "one hit usually kills" in your notes | defines the contact label (question 2) |
| Win condition | first to 3 kills (0b) | your notes saw "FIRST TO 1 KILLS" banners | the round-state machine must read the number, not assume 3 |
| Keys sent | whitelist W A S D Shift F E X Space, left click, mouse | agent can send R, Q, E, right click | must be fixed before any play |
| Hotkeys | F8 kill, F7 pause, Mouse4 override | coach: F7 HUD toggle, F8/F9 marks, F10 stop; agent: F9 pause, F10 stop | pick one scheme (question 4) |
| Session layout | `data/sessions/<date>_<n>/` folders, `meta.json`, `data/heldout/` | flat `data/sessions/session_*.npz`, no metadata, no held-out folder | new layout must not break `glob("session_*.npz")` |
| Model layout | `models/<name>_v<k>/` + `metrics.json` | flat `models/*.pt`, metrics stored inside the checkpoint, backups in `backups/` | new models go in the new layout; old paths stay |
| Game version / settings | every session tagged with version, control mode, text size, aim dot, tanto outline | none tagged; sessions are from 24-26 Nov, before the 1.4.3/1.4.4 notes reached the design | question 1 |
| Environment | `.venv-live` (3.13), `.venv-lab` (3.15) | global 3.15 + global 3.13; no venvs; ultralytics, TensorRT, onnxruntime, transformers, MLflow, scikit-learn not installed in 3.15 | Prompt 1 installs them |

**Inconsistencies inside the design and prompts** (fix in the docs, not in code):

- Section 10's pass criteria and the 5.2 labeller code still use light/heavy/feint (windup recall,
  type accuracy, feint recall); 5.5 uses zone accuracy and miss recall. Use 5.5 everywhere; rename
  `feint` to `miss` in the labeller.
- Build order step 1 says "YOLO26n retrained on swing-direction classes"; 4.2 says one `fighter`
  class with 7 keypoints. 4.2 is the current plan. Section 3 also says "retrain your existing labels
  on yolo26n.pt", but your labels are blade segments, not YOLO boxes.
- 7.4's "Feint reading" drill assumes feints exist; the Trello doesn't mention them (0). Rename to a
  "miss / pull-back reading" drill or drop it.
- The 7.2 state vector lacks stagger (own and opponent) and opponent poise, which 0d calls core.
- 13.1 builds only a katana, while 0d/0e want all 6 blades (including the tanto) in the Studio set.
- 7.1 calibrates against the dojo dummy; 0e recommends the PvE arena for 5.5, 7.1 and section 10.
- Section 9's whitelist has no Q or right click, but section 6, build step 7 and Prompt 12 rely on Q
  lock-on (and right click cycles the target). Either whitelist Q, or the bot asks you to lock on.
- 4.2 and 0f say the sword cursor is a red dot; your code and footage show a cyan dot with a red ring.
- 0b says "first to 3 kills"; your notes also show "first to 1" banners.
- Section 10's coaching check says "10 parries"; Prompt 7 says "10 exchanges".
- Prompt 4 cites test t14, which has no file of its own (it's the HealthBar stage in
  `tests/verify/replay_bench.py`; COACH_KIT.md says so).
- `replay_bench.py`, t15, t16 and t21 hard-code 1920x1080 pixel positions and 60 fps; they only work
  on the montage, which isn't on this PC.

---

## 4. Task list (follows design section 11: coach first)

Each task is sized to under 2 hours of Claude Code work (your own recording and labelling time is
extra and noted). Task IDs map onto docs/PROMPTS.md.

### Before Prompt 1

| # | Task | Files | Check |
| --- | --- | --- | --- |
| A | Questions answered (30 Nov, see the top). All answered (HDR off, Q allowed). Still open: the remaining `docs/game_notes.md` in-game checks | `docs/game_notes.md` | |
| B | Do not run `tools/akayuki_agent.py play` without `--dry-run` until task 11a passes | none | |
| 8a | **Moved here (answer 7):** practice-only switch, off by default, for PARRY HERE, the threat radar and live best-move advice; the report and recording are unchanged | `tools/akayuki_coach.py` (`Hud`, `Session.live`), `assets/game_knowledge.json` or a CLI flag | start the coach without the switch on the calibration images / `--demo` | none of the live layers drawn; `tools/akayuki_check.py` still 11/11 |

### Phase 1: the coach

| # | Prompt | Task | Files touched | How it's tested | Check that proves it worked |
| --- | --- | --- | --- | --- | --- |
| 1a | 1 | Pin `.venv-live` (3.13, already created) and create `.venv-lab` (3.15); install ultralytics without adding a second OpenCV; scikit-learn, transformers, MLflow in lab; TensorRT bindings in live; the old global setup keeps working | new `setup/requirements-live.txt`, `setup/requirements-lab.txt`, `setup/setup_envs.bat` | `tools/akayuki_check.py --quick` in each env | 11/11 health checks in the env that runs the coach; `import ultralytics, sklearn` works; only one OpenCV package installed |
| 1b | 1 | Replay bench for **your** footage: reads `session_*.mp4` + `.times.npy` (variable fps); stages wrap `FrameReader.read` and `Tracker.feed`; `StageTimer` in `VisionTrack.run` | new `bench/replay_bench.py`, `bench/stages.py`; `tools/akayuki_vision.py` (timer only, off by default) | run on `session_20261126_011156.mp4` twice | identical event lists on both runs; `bench/baseline.json` with p50/p95 per stage |
| 1c | 1 | Record one short raw clip at native resolution (lossless or high-bitrate) for the bench, because the 960-wide videos take a different resize path from live frames | new `bench/record_raw.py` | you record 2 minutes in the PvE arena | bench runs on the raw clip; baseline numbers for both clips |
| 5a | 5 (moved up) | Recorder v2, part 1: per-frame `states.npz` (float16 vision row + packed keys incl. X and G, timestamps, intervention flag) at the vision rate, written next to the existing `.npz` and video | new `recorder.py`; `tools/akayuki_coach.py` (one call per reading, behind a flag) | t6 sizes; a reload checker | 20-minute session: sizes within 8.1 scaled to your rate; checker reloads everything; < 1 ms per frame added (bench) |
| 5b | 5 | Recorder v2, part 2: `meta.json` (game version, control mode, text size, aim-dot profile, tanto outline, sensitivity, `px_per_count`, model versions, capture fps); aim-dot calibration that builds the `DotFinder` colour profile from your current setting (answer 3); raw mouse counts via `WM_INPUT` vs pynput compared | `recorder.py`; new `mouse_raw.py`, `dot_calib.py`; `tools/akayuki_watch.py` (profile loaded, current values as the default) | move the mouse a known distance in game; change the dot setting and recalibrate | raw counts match the known move within 2%; dot found on ≥ 95% of frames after recalibration; `meta.json` in every new session |
| 5c | 5 | Recorder v2, part 3: attack clips (30-frame ring + 15 after contact, JPEG q90 tar shards) and hard frames | `recorder.py` | t6 | clips open; sizes within 8.1 |
| 5d | 5 | Pick and move the held-out session; tag the 8 old sessions with what you remember (meta only, files not changed) | new `data/heldout/`, `data/sessions/legacy_meta.json` | listing | held-out session excluded from every training script's glob |
| 4a | 4 | HUD readers, part 1: 20-segment **blood** bar (vectorised) with bleed-start / bled-out / killed-outright events (see "wounds and bleeding"), poise bars (own + opponent) with stagger flag, dash pills; all as screen fractions | new `hud.py` | your frames at 2560x1440 from task 1c; hand-checked values on 30 frames; 10 wounds you mark by hand | ≥ 29/30 frames right per reader; ≥ 9/10 bleed starts found within 2 frames; deaths split correctly; < 1 ms together on the bench |
| 4b | 4 | HUD readers, part 2: ping and score digits by template (templates cut from your frames), text-size and mirrored-footage checks | `hud.py`, new `assets/templates/digits_*.png` | 30 hand-read frames | ping and score right on ≥ 29/30 |
| 4c | 4 | Offline event-feed OCR with voting (body part), merged with your live "+XP" reader | new `feed_ocr.py` | events.csv you write for one session | hits dealt and taken ≥ 90% found, ≤ 1 false event per minute |
| 3a | 3 | Frame sampler + pre-labelling: 600 varied frames from raw recordings; hilt/tip pre-filled from BladeNet and your `labels.json`, body points from a large pose model (check it works on R15 avatars first) | new `pose/sample_frames.py`, `pose/prelabel.py` | 20-frame sample | pre-labels drawn on 20 frames look right to you |
| 3b | 3 | Dataset YAML (`kpt_shape [7,3]`, `flip_idx [0,1,2,4,3,5,6]`), training script for lab, FP16 export for live | `pose/dataset.yaml`, `pose/train.py`, `pose/export.py` | 20-frame dry run | scripts run end to end; labelling instructions written (your labelling: several evenings) |
| 3c | 3 | After you label: train, evaluate on held-out frames, compare with BladeNet on blade-tip accuracy; switch by config | `pose/train.py`, `models/fighter_v1/metrics.json`, config switch in `tools/akayuki_vision.py` | held-out frames | tip within 10 px: new ≥ BladeNet, or BladeNet stays |
| 2a | 2 (reduced) | Frame age and opponent crop: add present timestamps, measure frame age, 640 crop around the fighter box from 3c (fallback after 5 lost frames) | `tools/akayuki_vision.py` (new code path behind a flag) | bench `--realtime` | frame age < 2 frames at p95; same detections as full frame on the same frames |
| 6a | 6 | Auto-labeller on per-frame data: contact (bar drop or blade meet), zone from keypoints, time to contact, miss, dash masking (t9c logic) | new `labeller.py` | t9c + 10 contacts you check | 10/10 contacts on the right frame ±1 |
| 6b | 6 | Anticipation net (5.1), training with clips cut short, AdamW warm-up + cosine; one-off comparison of 4 encoders | new `anticip/model.py`, `anticip/train.py`, `models/anticip_v1/` | held-out session | `metrics.json` vs 5.5: zone ≥ 90%, TTI median ≤ 40 ms, miss recall ≥ 60% with ≤ 10% false |
| 7a | 7 | Extend your report (don't replace it): poise timeline, stagger punish rate, reaction time from the tell, timing error per zone, zones hit / hit in, blade at contact, distance and dashes | `tools/akayuki_coach.py` (`write_report` calls a new module), new `report_v2.py` | 10 exchanges you check frame by frame | reaction times within ±1 frame |
| 7b | 7 | 5 costliest exchanges as clips with the tell and ideal reaction drawn; trend over 5 sessions; HTML output next to the Markdown | `report_v2.py` | open the HTML | 5 clips play, marks on the right frames |
| 8b | 8 | Audio cue from the anticipation net; tells library page | new `cues.py`, `report_v2.py` | PvE arena | cue before contact on ≥ 90% of swings, ≤ 1 false per minute |
| 9 | 9 | Studio checklist, Luau review, `overlay_check.py`, SwingLibrary from 6a's labels, A/B/C/D script, all 6 blades | `reference_code/studio/*`, new `synth/*` | scripts that don't need Studio | they run; checklist covers 13.7 |
| 10 | 10 | Optimisation from where you are (see 2.17): TensorRT FP16 for the pose model (live env, 3.13), CUDA graph for the anticipation net, GC control, priority | per technique | bench before/after each | each kept or rejected with p50/p95 |

### Phase 2: sparring and auto-play

| # | Prompt | Task | Files touched | How it's tested | Check |
| --- | --- | --- | --- | --- | --- |
| 11a | 11 | One input module with the whitelist (W A S D Shift F E X Space, left click, right click, mouse movement; Q, refuse R, Z, M and everything else), F10 stop + release-all, F9 pause, manual marks off while the bot runs, focus guard, watchdog, sanity limits; the existing agent routes through it | new `safety.py`, `inputs.py`; `tools/akayuki_agent.py` (`Hands` calls the new module) | t10 + a refused-key unit test | non-whitelisted key refused; release within 250 ms of a simulated crash; 5-minute manual test script |
| 12a | 12 | Q lock-on, right click to cycle targets, lead aim fallback, ping from 4b, defence scheduler firing a cursor move with head/chest threats first, PvE-arena calibration | new `defence.py`, `aim.py` | bench vs labelled contacts; t11-t13 | timing error p50/p90 reported; dojo test plan |
| 13a | 13 | GRU policy with 20-bin dx/dy, label shift by your measured reaction time, anticipation summary as input; new file next to `tools/akayuki_agent.py` | new `policy/*`, `models/policy_v1/` | held-out session | mean \|dx\| within 15% of yours; per-key F1 |
| 13b | 13 | Difficulty levels and drills (with "miss reading" instead of "feint reading") | `policy/*` | unit tests on the wrapper | levels change delay / noise as in 7.4 |
| 14a | 14 | Override key, intervention frames ×3, one-command loop, experiment logging | `policy/*`, new `loop.py` | one full loop | record → retrain → held-out comparison from one command |

### Prompt by prompt: change, keep or skip

| Prompt | Verdict | Why |
| --- | --- | --- |
| 1 | **Change** | Your pipeline isn't stage functions yet; the bench must read your MP4 + `.times.npy` (variable fps) and HUD positions as fractions. Add task 1c (a raw native-resolution clip), because your 960-wide videos go through a different resize path than live frames. `.venv-live` (3.13) already exists; Prompt 1 pins it and adds `.venv-lab` (3.15). |
| 2 | **Shrink, and move after 3** | Capture and vision already run in their own threads with a newest-frame mailbox. What's left is present timestamps, the frame-age measurement, and the opponent crop, which needs the fighter box from Prompt 3. |
| 3 | **Change** | Reuse your 628 labelled frames and BladeNet as the hilt/tip pre-labeller. Label from raw native-resolution frames recorded after Prompt 5 (your saved frames are 960 wide JPEGs; far blades get very thin). Keep BladeNet as the fallback with a config switch. Check first that a COCO pose model finds R15 bodies at all; if not, body points are hand-labelled. |
| 4 | **Change** | Add these readers; keep your kill-feed, death, status and threat-arrow readers. All positions as fractions of the game area. The health bar is a blood bar: detect bleed starts and split deaths into killed outright / bled out. Build digit templates at 2560x1440 borderless. |
| 5 | **Move before 3, change** | Needed first, because every later prompt needs per-frame data. Write the new folder next to the old `.npz` + video; keep the video (your re-read loop depends on it); add X/G to the keys; test raw mouse counts. |
| 6 | Keep (after 3, 4, 5) | Rename feint → miss. Train only on sessions recorded with recorder v2. |
| 7 | **Change** | Extend `write_report` and reuse `exchanges`, `advice_log`, `dot_insights` instead of a separate `report.py` from scratch. |
| 8 | **Change** | The practice-only switch for your existing live layers is done first (task 8a, answer 7); the audio cue uses the same switch. |
| 9 | Keep | Add all 6 blades; SwingLibrary needs 6a's labels. |
| 10 | **Change** | Several 14.x items are done (CUDA graph BladeNet, FP16, OpenCV resize, passive threads); start from the bench numbers. TensorRT runs in `.venv-live` (3.13). |
| 11 | Keep, **urgent before any agent run** | Wrap `akayuki_agent.Hands` too, not only new code. Hotkeys: your scheme (F9 pause, F10 stop), not F7/F8. Right click is whitelisted. |
| 12 | Change | Q is whitelisted; head/chest threats come first in the scheduler. |
| 13 | Keep | New policy next to `akayuki_agent.Policy`; don't overwrite `agent.pt` paths. |
| 14 | Keep | MLflow isn't installed; add it to `.venv-lab`. |

---

## 5. tests/verify: what ran and what it showed

Run on 30 Nov 2026 with `python -I` (Python 3.15.2, numpy 2.5.4, OpenCV 5.1.0) from `tests/verify/`.
t5, t17 and t18 need scikit-learn, which isn't installed in your Python; they ran in a throwaway
venv in the session scratch folder (scikit-learn 1.9.1, your numpy), so your own Python is unchanged.

| Script | Result | Matches the design? |
| --- | --- | --- |
| t1_latest_slot | queue: median frame age 984 ms (max 1308); slot: 3.7 ms (max 7.6) | yes (970 / 3.6 ms; timing varies run to run) |
| t2_camera_pd | P 28.7 px mean; PD 32.6 px mean | yes |
| t2b_camera_sweep | delay-aware P + lead (kp 0.7, ema 0.5): mean 19.7 px, median 8.0 px; old P median 16.7 px | yes |
| t3_keygate | 182 → 24 key events; held 100% of the intent window, 12.1% outside | yes |
| t4_parry_sim | ping compensation 88.3-90.1% at 10-110 ms; per-type without compensation 96.0% → 24.2% | yes |
| t5_label_shift | fires 183 ms after onset without the shift, 17 ms with it | yes |
| t6_storage_struct | 30 min of 60 Hz states: 2.7 MB as float16 + packed bits (max error 0.0005); event clips 167 MB; `sizeof(INPUT)` = 40; GRU step 10.0 µs | yes (doc: 15 µs, so faster on this PC) |
| t9_autolabel | passed: TTI 350 ms at windup start, 20 feint frames | yes |
| t9b_autolabel_dash | passed its own asserts: 30 feint frames, 10 dodge frames masked. This is the frame-level version the design says is wrong (it flags pre-dash frames as feint) | yes, as the known-bad version |
| t9c_autolabel_segments | passed: 20 feint frames, 20 dodged frames masked | yes |
| t10_watchdog | keys released 40 ms after the crash; 0 inputs while paused | yes (doc: 33 ms; well under 250 ms) |
| t11_doc_code | LeadAim mean 19.7 / median 8.0 px; ParryScheduler 88.3% | yes |
| t12_parry_timer | poll 88.3%, timer 91.8% | yes |
| t13_parry_onset | detected-onset fallback: poll 97.1%, timer 97.7% | yes |
| t17_mouse_actions | regression 0.4% realistic moves, 5.8 px/frame; 20 bins 82.5%, 36.2 px/frame (human 35.9) | yes |
| t18_blade_forecast | 60 fps: 51.0 px extrapolated vs 19.9 px learned; zone 78.8% after 67 ms. 120 fps: 76.7 vs 17.8 px; zone 37.2% after 33 ms, 81.2% after 67 ms | yes |
| framecode (t20) | 1999/2000 decoded, 1 rejected by CRC, 0 wrong | yes |
| replay_bench (t14/t19) | **not runnable as written.** Needs `akayukimontage1.mp4`, which isn't on this PC. On your `session_20261126_011156.mp4` it crashes: `f[1010:1040]` is empty on a 518-pixel-high frame (`cv2.error: !_src.empty()`) | Prompt 1 rewrites it with fractional HUD positions |
| t21_hud_vectorise | **same crash** on your video, same cause | runs after the HUD reader uses fractions |
| t15_swing_duration | ran on your video but **the numbers mean nothing**: it assumes 60 fps (yours: 30 nominal, ~27 real), the montage's 59-69 s window, and a 1080-high crop. Output `[(59.28, 217), (65.95, 67), (66.13, 250)]` is not a swing measurement | re-run on a raw clip from task 1c with the real fps |
| t16_hud_ocr | **not run**: needs Tesseract + `pytesseract` (neither installed) and the montage with its hand-made ground truth | redo in task 4c on your own session with your events.csv |

None of these touch the game, your models or your recordings. The four footage tests are the ones the
design itself says to repeat on raw recordings (0c, "Limits of these tests").

**To run t5/t17/t18 yourself** (one-off, outside your live environment):

```powershell
py -3.15 -m venv --system-site-packages $env:TEMP\akayuki-sk
```
```powershell
& "$env:TEMP\akayuki-sk\Scripts\python.exe" -m pip install scikit-learn
```
```powershell
cd "C:\Users\korpf\Downloads\Akayuki AI\tests\verify"; & "$env:TEMP\akayuki-sk\Scripts\python.exe" -I t17_mouse_actions.py
```

---

## 6. Questions for you

**Answered on 30 Nov: see "Your answers" at the top.** HDR is off and Q is allowed, so nothing is open.
The original questions are kept below for reference.

1. **Game version and control mode of the 8 recorded sessions (24-26 Nov).** 1.4.2 or 1.4.3? Lock-on
   or swing without lock-on? Text size, aim dot settings? (CLAUDE.md wants every session tagged.)
2. **Hits taken.** Does one hit usually kill (your 24 Nov note), or does the 20-segment bar lose
   segments per hit (the design's montage)? Does it depend on the mode or blade? Is the 1v1 "first to
   1" or "first to 3", or does it vary?
3. **Aim dot.** After 1.4.4 at default size and full opacity, is the cursor still a cyan dot with a red
   ring (what `DotFinder` looks for), or a red dot (what the design says)?
4. **Hotkeys.** The coach uses F7 = HUD toggle, F8/F9 = manual good/bad marks, F10 = stop; the design
   wants F7 = pause and F8 = kill switch for the bot. Which scheme do you want? (Suggestion: keep the
   coach's keys and give the bot F8 kill / F7 pause only while the bot runs, with marks moved.)
5. **Python for the live coach.** CLAUDE.md says live runs on 3.13 in `.venv-live`. Your coach runs
   today on global 3.15 (torch cu134, DXcam, WinRT all working). Move it to 3.13 in Prompt 1, or keep
   3.15 until TensorRT is actually needed?
6. **Held-out session.** I'd hold out `20261126_011156` (newest, cleanest kill-feed labels, has
   video) and exclude the frames collected during it from BladeNet training. OK?
7. **Live HUD in public matches.** Should the PARRY HERE ring, threat radar and live best-move advice
   be practice-only (off unless you switch them on), as the design and CLAUDE.md's rules imply?
8. **Recording setup.** Monitor refresh rate (60, 120 or 144 Hz)? Can you play borderless fullscreen
   at native resolution? Is HDR staying on? (It forces the WinRT capture path.)
9. **Q lock-on and right click.** Add Q (and right click to cycle targets) to the bot's whitelist, or
   should the bot ask you to lock on?
10. **`tools/akayuki_agent.py`.** Has it ever been run for real (not `--dry-run`)? `agent.pt` isn't in
    `models/`. Agree to leave it unused until Prompt 11?
