# Development notes

What was built, measured and fixed, in order. Older entries use the folder names from before the
reorganisation (25/11): `blade_frames/` is now `data/blade_frames/`, `data/*.npz` is now
`data/sessions/`, `session_video/` is `data/video/`, `*.pt` are in `models/`, `laptop_models/` is
`models/laptop/`, `calib/` and `templates/` are in `assets/`, reports are in `reports/`.

# Coach watch notes: 24 Nov 2026, 18:21–18:26 (5 min)

How I watched: a separate read-only recorder grabbed your screen about 7 times a second (Roblox
was in front the whole time). It ran the coach's own vision on every frame and saved a picture
every 0.5 s. Then I went through the pictures with the detections drawn on them.

What it saw in those 5 minutes: daytime map, sunset, a snowstorm, the 1v1 duel mode, about
10 deaths, one detected clash/parry, and Roblox chat open with red names.

## 0. Correction: the coach WAS running
I first wrote that it wasn't. In fact it saved `session_20261124_182718` (6:49 of play) when you
stopped it, after I had checked the folder. Its report shows the same problems as below:
- "a red arrow showed an enemy BEHIND you before 7 of 7 deaths" (false arrows)
- "2+ enemies 58% of the time" (false arrows)
- 7 deaths from the old detector
- 14 "hits taken" that were really deaths

## 1. Threat arrows: far too many false alarms (most important)
- In 56% of frames it reported arrows, often 6–13 at once (once 23). Real arrows: 0–2.
- It was tuned on the **night** clip. In daylight, lots of things become "pure red" too:
  - enemy red samurai armour
  - your own red **scabbard** at your hip (always on screen)
  - blood splashes
  - the red name in the 1v1 banner ("YOU 0 : 0 TOKUGAWA HARUTO")
  - red chat names ("Thomason")
- How to fix:
  - Match the arrow's actual **shape**: a V-chevron of fixed size (~0.026 screen widths at
    1080p) with a dark outline, sitting on a ring around the middle of the screen, isolated
    (no other red right next to it).
  - Keep an arrow only if it is seen in 2–3 frames in a row, in the same place.
  - Add screen masks for the 1v1 banner (top centre, down to ~25% of the height), the chat box
    (bottom-left, about 20% wide × 20% tall when open), the wider kill feed (x > 55%), and your
    scabbard area (bottom-centre to bottom-right).

## 2. Deaths are under-counted, and "hit taken" is really "died"
- About **10 deaths** happened, but the death-screen detector only caught **3** (14 s, 36 s,
  204 s).
- It missed the 死 screens at 97, 105, 121, 168, 186 s. In fog and snow, the death screen is
  light grey with a pink vignette, and the red chat names add colour. Both break the "97% of
  pixels have no colour" rule.
- The "red edge = you took a hit" detector fired at the **start of each death**: the screen
  flashes red and then goes grey. In this game one hit usually kills, so most "hits taken"
  were deaths counted twice.
- How to fix:
  - Detect the death screen from its fixed parts: the big 死 kanji in the middle, "KILLED BY",
    and the 1V1 / SPECTATE buttons. Or loosen the colour rule and ignore the chat and kill-feed
    areas when measuring it.
  - Merge a "hit" with a death that starts within 1 s, so each death counts once.
  - Look for real non-fatal hits ("Wounded / Severed" lines naming **you**) separately.

## 3. Landed hits: read the kill feed
- Coach session: **1 impact, 9 bad marks**. The recording shows far more successes than that:
  "Severed X's right arm +25XP", "Killed X +100XP", streaks of 2–3.
- Impact flashes alone miss most of your hits. The kill feed lines that end in **+XP** are a
  much better "I landed a hit" signal (Severed = limb, Wounded = body, Killed = kill). Count new
  lines appearing at the top right.
- Right now the models learn from labels that are mostly "bad", which skews every piece of
  advice.

## 4. Your blade
- When the glowing blade is visible, it is found well, including in daylight and the snowstorm
  (51% of frames; the rest are mostly death screens or a sheathed blade).
- Tip vs hilt was right in the frames I checked.
- Problem: the red **scabbard** sometimes wins when the blade is short or edge-on, and red
  armour very close to the camera can too. Fix: prefer the red line that ends at a dark hilt
  near your hands, and reject very wide blobs (armour, blood).
- 43 sudden angle jumps of more than 1 radian between frames: still some frames where it picks
  a different red object. Smoothing over several frames (or a small Kalman filter) would remove
  these.
- The cursor dot was found in 75% of frames. The blade does not point at the dot along a
  straight 2-D line on screen (it is a 3-D sword), so don't use "blade vs dot angle" as an
  error measure.

## 5. Enemy blade
- Found in 37% of frames. In daylight it is mostly real enemy steel or limbs. It still
  sometimes locks onto the curved path edge or the horizon in the snowstorm.
- How to fix: only search near enemies (around name tags, which have a fixed look: green ping
  text + "LV xx" + a pink name) instead of the whole screen.
- Only 1 clash and 1 parry were detected in 5 minutes. Parry detection needs both blades seen
  at the same moment, which is rare at ~7 readings a second. More vision speed (below) helps
  directly.

## 6. "Swings" are counted wrong
- The rule check said "8 of 9 swings ended with no impact", but it counts **left clicks** as
  swings. In this game you swing by **moving the mouse** (the blade follows the cursor); left
  click is draw/thrust.
- How to fix: count a swing each time the blade turn speed peaks (e.g. above 6 rad/s).

## 7. Advice quality
- The report kept recommending "W + R (wipe blood)" as the best move. R is a rare key, and the
  outcome model rates rarely-pressed keys as good because it has seen too few examples of them.
- How to fix: only suggest key combinations you have actually used at least ~20 times, and
  show a "not enough data" message instead of a move when the model is unsure.
- The sword model (`duel.pt`) trained on only ~330 moments with mostly wrong labels (see 2 and
  3). Hide its HUD advice until it has a few thousand moments and at least ~30 landed hits.

## 8. Speed
- My recorder ran the vision at ~7 readings a second (it was also saving pictures). Inside the
  coach, three threads each grab the full screen (cursor dot 30/s, flash watcher 40/s, vision
  20/s), and the coach's main loop grabs a fourth.
- In daylight, the red-blob grouping (written in plain Python) gets slow because so much is
  red. How to fix:
  - Grab the screen **once** and share the frame between the threads.
  - Do the blob grouping on the GPU (or only around where the blade was last seen).
  - Show the real vision rate on the HUD so you can see if it drops.

## 9. Smaller things
- The game was in a window with the Windows taskbar visible. The HUD covers the whole monitor
  and the screen masks are fractions of the monitor, so masks are a little off. Borderless
  fullscreen (F11) gives the cleanest readings.
- The 1v1 banner shows the score ("YOU 0 : 0 THEM, FIRST TO 1 KILLS") and the death screen
  shows "YOU 2 : 9 THEM". Reading these would give exact duel results to learn from.
- The lighting changes a lot (night, day, sunset, snowstorm). Test images for each should be
  kept, and `akayuki_vision.py --video` re-run on them after every threshold change.

## Suggested order
1 and 2, then 3, then 6, then 7, then 8. Fixes 1–3 fix the labels, and every model depends on
the labels being right.

---

# Status after the fixes (same evening)

Checked by replaying the 5-minute recording through the new code, plus 15 calibration
images (`calib/`, night / day / sunset / snow / death). Result: 15/15 as expected.

| # | Problem | Before | After |
|---|---|---|---|
| 1 | False threat arrows | in 56% of frames, up to 23 at once | **0 false** over the whole recording; the real night arrow is still found. Arrows must be a lone V of the right size and fill, pure red (not pink names or orange lanterns), not part of a bigger red thing, and seen in 2 readings in a row. Extra masks for the 1v1 banner, streak counter, chat and kill feed. |
| 2 | Deaths | 3 of 10 found | **10 of 10**, by matching the death screen's 1V1 / SPECTATE buttons (`templates/death_buttons.png`). Works in day, night and fog. The red flash before a death is counted as part of that death; only a flash with no death after it is a "hit taken" (that went from 10 false to 0). The black-and-white flash at the start of a death no longer counts as an impact. |
| 3 | Landed hits | 1 impact logged | **41** from the kill feed (8 kills, 17 severed, 16 wounded), by reading new gold "+XP" lines. |
| 4 | Your blade | scabbard / armour sometimes picked | The blade must have a hot glowing core (day) or be a long, very thin straight red line (night). Single-reading jumps to another object are ignored unless seen twice. Still misses: a blade fading in heavy fog. |
| 5 | Enemy steel | searched the whole screen | Searches only below enemy name tags (falls back to the centre). Still an estimate, so check it with `--calib`. |
| 6 | Swings counted from left clicks | wrong | Counted from fast blade turns (> 6 rad/s). |
| 7 | Bad advice ("W + R") | any key combination | Only key combinations you've used 20+ times. "Keep doing what you're doing" unless a move predicts at least 0.10 better. Sword-model advice stays hidden until 2000 moments and 30 landed hits (the HUD shows progress). |
| 8 | Speed / windowed game | 4 separate full-screen grabs | One shared grabber of just the Roblox game area (no title bar or taskbar). Live test: 30 grabs/s at 2560×1377, vision 16/s with every reader running. The HUD shows the vision rate. |
| 9 | Duel score reading | not done | Not done: reading "YOU 2 : 9 THEM" needs OCR, which isn't installed. |

## DXcam screen capture (25 Nov)
DXcam is installed from `Downloads\PhantomHUD\DXcam-0.3.0` and the shared grabber uses it
automatically. Measured on this PC (2560×1440, Windows HDR on):

| Capture | Grabs/s | Colours vs normal capture | Pixels clipped at 255 |
|---|---|---|---|
| mss (before) | 42–55 | reference | 0.09% |
| DXcam DXGI mode | 120 | 1.36× too bright | 88%: unusable with HDR |
| **DXcam WinRT mode (used)** | 120 (runs at 60) | 0.999× | 0.09% |

- At start-up it checks DXcam's colours against normal capture, using only pixels that
  didn't change between grabs. If they don't match, it falls back (WinRT, then DXGI, then
  mss). The coach feed and the HUD show which one is in use ("screen capture:
  dxcam-winrt"). The test images still pass 15/15 with the new capture.
- With everything running, the impact-flash watcher now sees ~57 frames/s instead of ~43,
  so it misses fewer of the 0.1 s impact frames.
- DXGI mode is tried first. With HDR **off** (checked 25 Nov: 0.975× brightness, no
  clipping, 60 grabs/s) it is used, so there is no yellow border. With HDR on, the colour
  check rejects it and WinRT is used instead.
- With WinRT capture, Windows 10 draws a thin **yellow border** around the screen while WinRT capture is on (only
  Windows 11 lets an app turn it off). It's cut off the frames so the red-flash detector
  doesn't see it.
- The HUD stays out of the capture (checked with `--check-capture`, which now grabs through
  the same capture the coach uses).

## HDR capture (9 Dec)
With Windows HDR on, the shared grabber now uses `tools/akayuki_hdrcap.py` first (backend
`dxcam-hdr`). It reads the desktop from DXGI in half floats (linear scRGB, 1.0 = 80 nits) and undoes
what Windows does to an SDR app: divide by the SDR white level, clip, sRGB-encode. The method is
the "windows" operator of HDR Screenshot Tool v1.0.0 (MagestiUA, MIT licence), adapted:
- **Calibration from Windows itself**: the SDR white level ("SDR content brightness", 240 nits
  here) is read from the display settings and re-read every 2 s, so moving the slider mid-session
  is fine. `python tools/akayuki_hdrcap.py --calibrate` compares against normal capture and saves
  `assets/hdr_capture.json`. Here: sRGB curve, gain 1.0. Gamma 2.2 was 1.22x too bright.
- **Exact**: in the unit test, every 8-bit value comes back unchanged at SDR white levels of 80 to
  480 nits. Live on this PC: 98.6 to 98.8% of still pixels identical to normal capture, mean error
  0.04 to 0.21 levels, ratio 0.995 to 1.001, nothing extra clipped.
- **Speed** (2560×1440): copy 2.4 ms (p95 2.6), conversion on the GPU 6.0 to 6.6 ms (p95 6.7 to
  7.3). That's a 65536-entry lookup by the half-float bits, through PyTorch. On the CPU it takes
  about 22 ms (p95 24). The camera is paced to the grabber's rate (60/s), like DXcam's video
  mode. With Roblox open but not in focus, it published 44 frames/s, against WinRT's 60. The
  difference is repeated frames: only about 33 new images a second came from Windows then.
- No yellow border (it's DXGI). It's off with `AKAYUKI_HDR_CAPTURE=0`, which gives the old order:
  DXGI, then WinRT. If it can't start, or its colours don't match, the old order is used.
- Test: `tests/verify/t37_hdrcap.py`. Its live part runs only when HDR is on.

## Accuracy check: 25 Nov, 13:14–13:19 (night map, snow, 1v1)
I recorded a screenshot every 0.5 s plus every key and mouse press, ran the coach's vision
over it, and checked the results by eye. Last night's two sessions (31 and 12 min) were
checked too. (Correction: the coach did save this run, `session_20261125_133353`, 20:05 of
play. My first process check missed it.)

### The coach's own saved readings vs what really happened (5 min overlap)
The session lines up with the recording exactly: all 8 deaths match. The coach marks a death
when it recognises the death screen, about 0.8 s after the red flash.

| Reading | Result |
|---|---|
| Keys (W A S D Space Shift R, both mouse buttons) | **97.5–99.7% agreement** per key on every 0.25 s tick; the rest are presses that fall between ticks. Accurate. |
| Deaths | **8 of 8**. |
| Cursor dot | Found in 74% of ticks. When the dot is visible the saved position is on it; during fast moves it can be 40–50 px behind (it keeps the last position seen in the tick). |
| Your blade, as saved per tick | **Was wrong during fast swings**: tip and hilt were averaged over the 0.25 s tick, giving a line where the blade never was. **Fixed**: each tick now keeps the latest real reading (same for the enemy blade). |
| Enemy blade position | Mostly not on an enemy (see below). |
| Threat arrows | Hardly recorded at all (the night problem fixed below). |

| Reading | What I found | Fixed? |
|---|---|---|
| Kill feed: count | Lines were counted by "the number of lines went up". It is right in most frames, but a line that flickers out and back is counted twice. | **Yes**: each line is now tracked by its position (they drift up slowly, new ones appear at the bottom). |
| Kill feed: kind | At your 2560 resolution the "+XP" text is narrower relative to the screen, so **+100XP kills were labelled as severs**. | **Yes**: classified by counting characters in "+8XP" / "+25XP" / "+100XP" (4/5/6). This counted every fresh line correctly. Text fading in that splits a letter is handled too. Limitation: kills worth 2-digit XP (+50/+55/+60) count as "sever". |
| Threat arrows | **Missed at night.** Real chevrons near the scabbard failed the "is it alone?" test, and ones low in the corners were hidden by the hotbar / level masks. Last night's sessions saw arrows in only 2–3% of moments. | **Yes**: smaller neighbourhood test, masks trimmed to the HUD itself, wider ring. Now in 4% of night frames, and in daylight 3% (16 of 509) of frames, almost all of them real chevrons (the old detector had 56%, mostly fake). One calibration image I had labelled "no arrow" did have one, and is corrected. |
| Your blade | Correct whenever it's long and visible. **Missed when it points toward or away from the camera** (a short glowing stub). Seen in 45–57% of moments last night. | **Partly**: a short glowing stub is now accepted (night recording 18% → 23% of frames; many of the rest have the blade sheathed or off-screen). Other players' **glowing red blades** can still be taken for yours. |
| Enemy blade | **Mostly wrong.** It usually picks up path edges, scabbards or ground lines, so the "parry" count (18 last night) can't be trusted either. | **No.** Hand-written rules can't tell dark steel from the dark scenery. It needs a small trained detector (see below). |
| Cursor dot | Found in 60–63% of moments last night. I couldn't check it against today's screenshots: my 1280-wide pictures were too small for the 10-pixel dot. | Not checked. |
| Keys | The coach tracks 12 keys. You also pressed **X** (calm draw) 4× and **G** (accept rematch), which it doesn't record. Notable: **R (wipe blood) 131 presses in 5 minutes**, and W is held 60% of the time. | Not changed (adding keys changes the model's input size and needs a retrain). |
| Deaths | 8 in the recording, all matching the 死 screen. | Already fine. |

### Trained enemy-blade detector: BUILT (needs your labels)
- `blade_frames/` holds 464 frames with enemies from the two recordings. The coach adds one
  every 4 s while you play (up to 1500; turn it off with `--no-collect`).
- `python akayuki_label.py` opens the labeller: click the hilt, then the tip, of each enemy
  blade; Enter for the next frame (Enter with no clicks = "no enemy blade here").
- `python akayuki_bladenet.py train` trains BladeNet (a small U-Net, ~3 min on the 4070 for
  200 frames). Or press T in the labeller.
- Once `blade_net.pt` exists, the vision uses it instead of the line finder, and the coach
  feed and report say which one is in use. It also finds several enemy blades at once,
  which hilt/tip and parry detection use.
- Pipeline test with fake blades painted on real frames: it found 85–88% of them, 88% of
  its finds were real (F1 0.87), and the vision step takes 29 ms per frame with it. Real
  blades are harder, so expect to need ~300 labelled frames.

### Optimisation (25 Nov)
| Step | Before | After |
|---|---|---|
| Coach training after a session (12 epochs, ~18k moments) | 29.7 s | **4–5.5 s** |
| Counting labels at session start | 2.8 s (decompressed every frame) | ~0 s (reads only the label arrays) |
| Vision per frame (2560-wide daylight) | 58 ms | **34 ms** |

- Training: frames are stored once (not three shifted copies) and copied to the GPU once,
  batches of 256 in bfloat16 mixed precision, channels-last layout, one-cycle learning
  rate, and no GPU→CPU waits inside the loop.
- **Early stopping**: the last 10% of each session is held back, and the epoch that
  predicts it best is kept. Without it, the faster training overfit the outcome head (held-out
  error 0.55–0.82 vs 0.42). With it: outcome 0.40–0.46 (old: 0.42), next-screen
  prediction better (0.014 vs 0.016), input prediction the same (0.20).
- Vision: connected-blob labelling uses pointer jumping (a few rounds instead of one per
  pixel of blob length) and one GPU→CPU copy per call instead of ~20. Calibration still
  15/15.

### (original plan) a trained detector for enemy blades
Hand-tuned colour and line rules work for things with a fixed look (your glowing blade, the
arrows, the death screen, the kill feed). Enemy steel looks like the scenery. Plan:
1. A small labelling page: show saved frames, click the two ends of each enemy blade
   (~300 frames is enough to start).
2. Train a small keypoint network on the GPU (blade ends + "is there a blade").
3. Use it instead of the line finder. Parry detection then becomes trustworthy.

Notes:
- Sessions recorded before this fix have 30 vision columns (now 32). The sword model skips
  them, because their labels were wrong anyway. The main model (`model.pt`) still uses them.
- Re-check the detectors at any time:  `python akayuki_vision.py --calib`
  (it writes `calib/_sheet.png` with everything drawn on).
- If you add a new screenshot to `calib/`, add what it really shows to `calib/expected.json`.

## BladeNet trained on your labels (25/11)

Your labels: 188 confirmed frames, 49 enemy blades, 160 of your own sword. They look right.
The very short ones are swords pointing at the camera, which is correct.

| | held-out frames | coach uses it? |
|---|---|---|
| Your blade (BladeNet) | 25/26 right (96%) | **yes** (was colour rules: 3/26) |
| Enemy blades (BladeNet) | 1 of 7 found (F1 0.20) | no: needs F1 0.45, line finder stays |

Fixes made while reviewing:
- The net now also learns your own sword (6 maps instead of 3). That's what teaches it that
  your red blade is not an enemy one, and your green labels are no longer wasted.
- Turning the maps into blades threw away most short blades (fat blobs failed the
  "2x longer than wide" rule). Ends now come from the hilt/tip maps. On training frames:
  enemy F1 0.44 -> 0.84, own 70% -> 95%.
- Crash when a blade end landed just off the map edge (pre-existing).
- Held-out frames are now whole runs of neighbouring frames. A random split tested on
  near-copies of training frames.
- The detection threshold is tuned on held-out frames, and a quality gate means a weak net
  is never used: enemy and own each switch on separately.
- Your own sword reads as "none" on the death screen (the net had never seen one).
- Labeller: auto suggestions were deleted if you skipped a frame. Training updates the
  window safely from its thread, and T can't start two trainings at once.
- Inference 6.9 -> 4.4 ms per frame (fp32 plus blob finding on the GPU).

To make enemy blades work: label more frames that have enemy blades in them. Fights at
close range are best; you need roughly 200+ enemy blades. Then press T in the labeller, or
run `python akayuki_bladenet.py train`, and check with `python akayuki_bladenet.py check`.

## Labels lost after 15:20, rescued (25/11)

- Cause: "Accept suggestions" (A) stored the vision's own-sword guess as numpy float32,
  which JSON can't write. Every save after the first one failed, but the window kept
  counting frames as confirmed. 461 frames were only in the window's memory.
- Rescued from the running process (Python 3.15 `sys.remote_exec`). Nothing lost:
  461 frames, 189 enemy swords, 409 of yours. The old 188-frame file is kept as
  `blade_frames/labels_backup_188.json`.
- Fixed: saving now converts any numpy number. Confirm checks that the save worked
  (otherwise the frame stays unconfirmed and a red message appears), and Esc / closing won't
  shut a window whose save failed.
- Checked all 461 frames: 1 duplicate enemy sword removed; 5 frames with an unlabelled
  glowing sword were all your own (harmless: training ignores the own-sword part when you
  didn't mark it). No missed enemy swords found.
- Retrained: enemy F1 **0.20 -> 0.64** on held-out frames (finds 58%, 71% real), your sword
  94%. The coach now uses BladeNet for both. Calibration 15/15 (death_redflash really has a
  faint sword under the red flash; the expected answer was corrected).

## Accuracy / reliability / speed / intelligence pass (25/11)

| # | Feature | Result |
|---|---|---|
| 1 | Own-sword labels from the cursor dot | **Not built.** Tested on your 461 frames: the dot is visible in only 17% and sits a median 0.03 screen widths from the hilt you clicked (29% within 0.02). It would teach wrong hilts. |
| 2 | Labeller shows hardest frames first | Default now. `--newest` / `--oldest` for the old order. |
| 3 | Full-res close-ups of far enemies | Held-out enemy F1 **0.58 -> 0.64** (found 50% -> 65%, real 68% -> 63%). A blade only a close-up sees needs confidence 0.8 (0.7 let junk in). Old model kept as `blade_net_previous.pt`. |
| 4 | Enemy-blade tracking | Ids, smoothing, 0.15 s coasting, velocities. A blade counts after 2 readings (halved phantom tracks: 119 -> 63 in a 30 s clip). 8 new vision columns (now 40); 32-column sessions are padded and still used. |
| 5 | Self-training | `akayuki_bladenet.py selftrain`. Guarded: the first try on your Videos folder made 13/14 junk labels from other games / OBS. Now a HUD-bar test (game 0.71-0.96, everything else 0.46-0.58) and a grey/death-screen test skip non-gameplay. Your 30 s clip gives 0 frames; it feeds on the coach's session videos. |
| 6 | Session video + re-read | `session_video/session_<time>.mp4` (~140 MB / 5 min, `--no-video` to turn off). `akayuki_reread.py` redoes the blade columns with the current BladeNet. Tested: re-read agrees with live on 80-95% of ticks. |
| 7 | Health check | `python akayuki_check.py` (10 checks, `--quick`). |
| 8 | Events vs kill feed | In every report + the check. Your data: impact flashes backed by the kill feed **98%**, parries contradicted by a hit **2%**, deaths with a red flash only **27%** (the red-flash reader misses flashes, so "took a hit" is undercounted). |
| 9 | Speed | OpenCV blob labelling + skipping the unused colour own-sword reader: **21.2 -> 8.5 ms/frame**; CUDA graph for BladeNet (2.8 -> 2.5 ms). With close-ups: 17 ms. `torch.compile` needs Triton, which isn't installed (installed in lab 4 Dec: see "torch.compile in lab"). |
| 10 | Steady 30 readings/s | Vision now runs at 30/s (was 20). |
| 11 | Learning from kill-feed rewards | Outcome target = discounted reward of the next 4 s (kill 1.0, sever 0.3, wound 0.1, parry 0.15, hit -0.3, death -1). Held-out: **39% better than guessing the average** (corr 0.53); the old mark-trained model was far worse on the same test. |
| 12 | Exchanges | 528 exchanges in your sessions: opening with **dash** won 97% vs 80% for waiting (32x). After a parry, no answer is clearly better than attacking yet. |
| 13 | Enemy swing prediction | From tracked velocities now; the sword model's learned tip prediction switches on after 500 tracked moments. PARRY HERE aims at where the blade will be. |
| 14 | Advice tracking | `advice_log.json`. Each report judges last session's tips (followed? results per minute up?); tips that hurt twice are dropped. |

Also fixed: report showed "rely less on E / F" from a -2 placeholder for keys you rarely use; R (wipe blood) is no longer advised (pressed after kills = correlation); a missing `import json` silently stopped the advice log; "rely less on Shift" no longer contradicts "open with dash".

Backups of the replaced models: `blade_net_previous.pt`, `model_previous.pt`, `duel_previous.pt`.

## FP16 + laptop mode (25/11)

**FP16 everywhere a network runs** (desktop, CUDA): BladeNet, coach network, sword model and
agent train with FP16 maths + loss scaling (FP32 master weights) and run in FP16 live. The
live BladeNet is a half-precision copy inside a CUDA graph. Checked against FP32:
- BladeNet network, frame + 3 close-ups: 6.2 -> **3.1 ms**. Same held-out F1 (0.64).
- Coach advice: largest difference 0.0009; same best move in 99.9% of moments.
- FP16 training: coach outcome model 38% better than guessing (bf16 run: 39%); BladeNet
  within run-to-run noise (whole frame 0.60 vs 0.56, with close-ups 0.59 vs 0.64), so the
  current BladeNet was kept.
- Kept FP32 on purpose: the vision's pixel maths (sums of pixel coordinates are past
  FP16's exact range of 2048) and anything on a CPU (FP16 is slower there).

**Laptop mode** (`python akayuki_coach.py --laptop`, see LAPTOP_README.md):
- Networks = FP16 ONNX (laptop_models/, 2.5 MB) on ONNX Runtime + DirectML (Radeon iGPU),
  CPU fallback. Frozen at export: the laptop never trains (`--train-only` is refused).
- 12 readings/s, no close-ups, cursor / flash watchers at 20/s, tracking gate and coasting
  widened for the slower rate, 2 CPU cores left for Roblox.
- Saves everything to outbox/ (session data, video, frames for labelling).
  `akayuki_laptop.py pack` zips what's new; on the desktop `akayuki_laptop.py import ZIP --train`
  imports, re-reads with the full desktop vision, retrains, and builds a new bundle.
- ONNX vs PyTorch: BladeNet same blades in 11/12 frames (map difference 0.01), coach same best
  move 100%, sword model identical advice.
- Round trip tested in an unzipped bundle with no .pt files and no CUDA: laptop-mode recording,
  report, pack, import. Fixed on the way: outbox/ missing on a fresh laptop lost the first session.
- NOT yet measured: speed on the laptop's Radeon / DirectML itself. ONNX Runtime has no build for
  this desktop's Python 3.15, so the checks here used onnx's exact-but-slow reference runner.
  `python akayuki_laptop.py check` on the laptop measures it.

Also fixed: FrameReader's death template stayed on the CPU after the device change (found by the
check script before it reached a live session).

## Laptop mode tested with real ONNX Runtime + DirectML (25/11)

Python 3.13.17 installed next to 3.15 (`py -V:3.13`); a separate environment set up exactly as
LAPTOP_README.md says (CPU-only PyTorch + onnxruntime-directml 1.24.4): the steps work as written.
From the unzipped bundle (no .pt files, no CUDA), on this desktop's RTX 4070 SUPER via DirectML:
- `akayuki_laptop.py check`: DirectML active, 15/15 calibration images.
- BladeNet on DirectML 0.4 ms (22 ms on the ONNX Runtime CPU path). A reading is almost all CPU
  work, so the name-tag finder got an OpenCV path: **28 -> 8.9 ms per reading** on the CPU (same
  tags in 479/480 images; the other has 7+ tags and keeps a different 6).
- Live laptop sessions: ~10.6 readings/s (target 12), video saved, live sword advice on DirectML.

Two bugs found by the live runs, both fixed:
- **Crash (access violation) in 2 of 3 runs:** DirectML can't run two networks at once (advice
  on the main thread + BladeNet on the vision thread). All ONNX runs now share one lock. After the
  fix: 5/5 runs clean.
- **Video frames dropped when the game window changed size** while their times were kept (video
  and times out of step for re-reading). Every frame is now resized to the first frame's size.

Laptop estimate (not measured): its CPU is roughly 1.5-2x slower than 4 threads of this
desktop's, so ~15-20 ms of CPU per reading plus BladeNet on the Radeon, well inside the 83 ms
budget at 12 readings/s. `python akayuki_laptop.py check` on the laptop gives the real number.

## Live performance test (25/11)

45 s live sessions with Roblox running (2552x1377 game frames). "Laptop" = laptop mode in the
Python 3.13 environment, process limited to 6 cores like the 5600H (still this desktop's
faster cores and its 4070 behind DirectML).

| | Before | After |
|---|---|---|
| Desktop: readings/s (target 30) | 21.9 | **28.7** |
| Desktop: median / slowest 5% reading | 23 / 53 ms | 25 / 42 ms |
| Laptop DirectML: readings/s (target 12) | 6.7 | **12.0** |
| Laptop DirectML: median / slowest 5% | 107 / 210 ms | **16 / 20 ms** |
| Laptop DirectML: CPU cores used (of 6) | 4.7 | **1.4** |
| Laptop DirectML: live advice | 67 ms | 11 ms |
| Laptop CPU-only fallback: readings/s | 2.0 | **12.0** (41 ms each) |
| Peak RAM, laptop mode | 1.0 GB | 0.9 GB |

Causes found and fixed:
1. Shrinking the frame: the old code meant to skip every 2nd pixel, but 2552 // 1280 = 1, so it
   float-converted and averaged the whole 2552x1377 frame (19-40 ms on 6 cores). Live frames
   (>= 1280 wide) now shrink with OpenCV from the grabbed BGRA frame (~4 ms). Smaller frames
   (960-wide videos, test images) keep the old maths BladeNet was tuned with: OpenCV there
   cost held-out F1 0.64 -> 0.56. Live-size frames: same readings in 113/124 (borderline blades).
2. Thread oversubscription: laptop mode sized its CPU threads from the total CPU count; now max 4
   and always 2 CPUs left for Roblox, idle threads sleep (OMP_WAIT_POLICY=PASSIVE, no ONNX spinning).
3. Pacing: Windows rounds short sleeps up to its ~15.6 ms tick, so the loop ran slow (30/s ->
   24/s). The vision now runs on fixed deadlines.
4. The session video's frame shrink moved off the vision thread to the encoder (max 8 queued).

Not measurable here: the laptop's own CPU (expect roughly 1.5-2x slower per core: ~25-35 ms per
reading, still far inside the 83 ms budget) and its Radeon under DirectML. On the laptop:
python akayuki_laptop.py check

## Watching a real session (25/11/2026, 19:55, desktop, 2552x1377 window)

Measured inside the running coach (thread stacks sampled every 5 ms, per-thread CPU):

| | |
|---|---|
| Vision readings/s during fights | 18-25 (target 30); 27-28 in quiet moments |
| Vision thread | busy 100% of the time (never waiting for the next frame) |
| Coach CPU use | ~6 cores; ~12 idle PyTorch threads each spinning ~0.2 of a core |
| Video | 960x518, 0 frames dropped, ~40 MB per minute (~2.4 GB per hour) |
| Frames collected for labelling | one per 4 s (cap 1500 in data/blade_frames) |

Found and fixed (they take effect from the next session):
1. BladeNet blade blobs were found on the GPU: 2 maps x (main view + up to 3 close-ups) = up
   to 8 searches a frame, each waiting for the GPU 4-5 times, while the GPU is also drawing
   Roblox: ~1/4 of the vision thread's time. The maps were already copied to the CPU, so the
   blobs are found there now (OpenCV + numpy, `_blobs_np`). Same blades on 60 labelled
   frames (20 enemy, 51 own: 0 differences), 0.36 ms/frame instead of 1.49 even before the GPU waits.
2. `OMP_WAIT_POLICY=PASSIVE` for every coach run (was laptop only), so idle PyTorch threads sleep.
3. Kill feed, two bugs that skewed the outcome labels the coach learns from:
   - The glyph count reads a half-size copy, where the 1-2 px gaps between letters merge: at
     2552 wide "+25XP" counted 1-2 glyphs and "+100XP" 3, so severs and kills were logged as
     wounds (this session so far: 379 wounds, 4 severs, 3 kills).
   - Gold player names in other people's kill lines ("Takeuchi killed Fujin") counted as your hit.
   Now, when the text is at least 12 px tall, each line is re-checked at full size: width/height
   of the gold text is 3.64 (+8XP), 4.36-4.41 (+25XP), 5.18 (+100XP), and an XP line is all
   capitals/digits on one baseline (share of upright columns 0.41-0.52; "Fujin" 0.08). All 6 live
   captures read right; the 960-wide calibration images (text 5-8 px) keep the old reader.
   Several XP lines at once are real (one swing can sever an arm and wound the body), each
   still counts. Older sessions keep their labels: their videos are 960 wide, too small to re-read.

## Enemy blades: motion, resolution, tracking, distance; faster training (25/11/2026, evening)

All BladeNet numbers: the same 96 held-out frames (41 enemy blades, so +-0.05 F1 is noise),
read like the coach does (working image + close-ups of far enemies).

| BladeNet | frames | held-out F1 (close-ups) | found / real | ms (frame + 3 close-ups) |
|---|---|---|---|---|
| **in use** (384x208, trained via labeller T) | 568 | **0.52** | 58% / 47% | 2.5 |
| 640x352 | 568 | 0.30 | 52% / 21% | 8.6 |
| 640x352 + motion | 568 | 0.34 | 52% / 25% | 9.3 |
| 384x208, incl. the clip | 628 | 0.49 | 58% / 43% | 2.5 |
| 384x208 + motion, incl. the clip | 628 | 0.50 | 55% / 46% | 2.6 |

Kept the one in use. 640 wide memorises with this few labels (training loss half as low,
whole-frame F1 0.42 vs 0.53). Motion on the 18 held-out frames that have a map: 0.29 with it,
0.27 hidden (8 blades): no clear gain yet; `train --motion` to try again later.

Built:
- Motion channel (optional 4th input): |change since the previous reading| in grey, with the
  camera's shift (phase correlation) and whole-screen brightness changes taken out first
  (`motion_gray`, same maths in training and live). Live frames saved for labelling now get
  `data/blade_frames/motion/<name>.png`; `python akayuki_bladenet.py motion` made them for the
  350 frames of the session with video (found in the video by picture). Laptop pack/import
  carries them. Sharp camera turns still light up everything (a 3D turn isn't a flat shift).
- Any input size / channel count, saved in the model file (`in_size`, `n_in`); older models load
  as 384x208 RGB. ONNX export / laptop detector follow it.
- Tracking test: `python akayuki_bladenet.py clip` (60 frames, 6/s, busiest 10 s of a session
  video), `python akayuki_label.py --clip`, `python akayuki_bladenet.py trackcheck`.
  Clip (71 blades): BladeNet alone F1 0.45; tracker 0.52; tracker + name-tag coasting 0.55
  (same id kept 13/14), now on (`TRACK_TAG_COAST` 0.3 s; 0.5 / 1 s no better). The other tracker
  settings (coast, confirm, gate, smoothing: 16 combinations) were already the best.
  A hard "must be near a name tag" filter would cost more real blades than false ones (20% of
  real blades are >0.15 from any tag; half the false finds are near one): not used.
- Clip frames always train, never test (1/6 s apart = near copies).

Faster training (`train`): DataLoader with 6 worker processes, 4 batches prefetched, pinned
memory; each worker reads its own JPEGs; crop -> shrink to the network size -> lighting
(4x fewer pixels for the lighting changes). Epoch 11.0 s -> **5.4 s** (628 frames). cuDNN
autotune: no change. Batch 32 / 64: slower (6.0 / 7.3 s; data preparation is still the limit),
so batch 16 stays. Already FP16 (AMP). 8-bit optimiser: not worth it (~2M weights, ~15 MB
optimiser state, and bitsandbytes on Windows). Note: two trainings at once on one GPU slow each
other a lot (Windows time-slices the GPU between programs).

Watchers in processes (`akayuki_watch.py`): the flash and cursor watchers run as separate
processes (numpy only, no PyTorch), reading frames from a 3-slot shared-memory ring the coach
fills from its single screen grab; results come back through a queue. Same results as the
threads (replayed frames with a drawn cursor and flash frames: 21 flashes each, cursor seen
91% at the same place). Vision speed with the full pipeline: 29.9 readings/s either way,
median reading 12-15 ms either way: no measurable gain on the desktop (the watchers were
~7% and ~15% of one thread). `WATCH_PROCESSES = False` in akayuki_coach.py = threads again.

Enemy distance (no ground truth: 40 random labelled swords judged near/mid/far by eye from
the player's size; always "mid" = 52%; leave-one-out scores):

| cue | agrees |
|---|---|
| name tag size | ~47%: tags are drawn at a fixed size (vs blade length: corr +0.04 over 346 blades) |
| sword length / box diagonal | 57% |
| sword box area | 55% |
| sword box aspect ratio | 50% (only says which way it points) |
| vertical screen position (middle / lowest point / hilt) | 38-52% |
| rate of expansion (clip) | noise: size changes ~3x a second from rotation; consecutive changes corr +0.08 |
| **Depth Anything V2 Small** (monocular depth) | **80%** (depth at the sword scaled to the frame's range); 63 ms a frame on the GPU |

The labeller now takes a distance per enemy sword (N / M / F keys; `--distance` for the 346
already labelled), stored as `dist` next to `blades` in labels.json.

## Distance, iai, dual wield, your state, night school (26/11/2026)

Distance:
- A 7th BladeNet output for distance (taught by Depth Anything) hurt sword finding (held-out F1
  0.38 vs ~0.5) and generalised poorly (rank corr +0.42 on 12 held-out swords): not used.
- RangeNet (`akayuki_range.py`), a separate tiny network: 64x64 close-up of each found sword +
  its position / length / angle -> nearness 0..1, taught by the depth model on ~890 swords (your
  labels, BladeNet's finds on saved frames and on 400 session-video frames; video frames within
  3 s of a held-out frame left out). Held-out (41 swords) vs the depth model: rank corr +0.77,
  same near/mid/far 76% (sword length alone +0.44; always "mid" 61%). On the CPU, < 1 ms.
- Depth helper (`akayuki_depthhelp.py`): the full depth model in a background process, asked
  only when the vision is unsure (main enemy's distance on a near/mid/far boundary; an enemy
  blade close to yours on screen; an unarmed enemy mid-screen), <= 3 a second, desktop NVIDIA
  only. Its answer replaces RangeNet's for 1 s; every frame it reads is saved as RangeNet data
  (data/range/helper/). Nearness window scales with image width (640 vs 960: typical diff 0.006).
- Clash rule: an enemy blade with nearness < 0.10 (far) can't clash with yours. Of 4 recorded
  clashes looked at by eye, 2 were far / sheathed swords overlapping on screen, 1 was a hit.

Iai / dual wield (vision record now 54 columns; older sessions padded, `tags_known` 0):
- tag_count / tag_x / tag_y / tag_bare (enemy mid-screen with no sword tracked near: sheathed),
  en_near, tags_known; en2_* = the main enemy's second sword (same name tag, or hilts < 0.06).
- New swords next to a tag count on the first reading at conf >= 0.6 (TAG_CONFIRM): clip, swords
  reported on their first labelled frame 6/23 -> 7/23, F1 0.55 either way.
- Blob split for crossed blades (SPLIT_CROSSED): close pairs 0.50 -> 0.84-0.89 on training
  frames but held-out 0.491 -> 0.459: off.
- Blur augmentation (motion streaks): held-out F1 / motion-blurred F1 = current 0.52 / 0.36,
  retrained 0.54 / 0.22, blur 30% 0.45 / 0.41.

Swing prediction: on the labelled clip, predicting the tip 1/6 s ahead with the tracker's full
velocity missed by 0.114 screen heights (median) vs 0.050 for no prediction; a quarter of the
velocity 0.050 (PRED_VEL 0.25 now). An arc around the hilt was no better than a straight line.

Your state (text above the poise bar): "Staggered" (sword doesn't follow the mouse),
"Weakened" (follows slowly), "Safe zone: ..." read by template on a white-strokes (top-hat)
image; best >= 0.62 and >= 0.15 ahead of the other templates. Session: staggered ~2.7% of
frames, weakened ~0.5%, safe zone ~1.2%. Columns staggered / weakened / safe_zone; those
moments are left out of "what you did wrong" and the cursor statistics; the HUD says
STAGGERED / WEAKENED and drops PARRY HERE while staggered.

Night school (`akayuki_night.py`): re-read, BladeNet self-labelling, RangeNet data + training,
BladeNet retraining, coach + sword model, laptop bundle; new BladeNet / RangeNet installed
only if at least as good on held-out frames. No bot play: Roblox forbids automated play.

## Session video: H.264 on the GPU (26/11/2026)

`pip install imageio-ffmpeg` (ffmpeg.exe). The recorder probes once and uses the first that
works: h264_nvenc (NVIDIA) -> h264_amf (AMD Radeon, incl. the laptop and Ryzen graphics) ->
h264_qsv (Intel) -> libx264 (CPU) -> OpenCV mp4v (no ffmpeg). Fragmented MP4 + the frame times
saved every 10 s: a crash now leaves a readable, usable video (killed mid-way: 156/201 frames
readable; mp4v: none). Measured re-encoding the mp4v footage (BladeNet finding the same swords
as on the source, of 105; for scale, mp4v re-encoded 70 and +-2 grey noise alone 85):
mp4v 32 MB/min; NVENC hq cq22 25 MB/min 68; cq30 8 MB/min 56; AMF qp22 20 MB/min 60;
x264 crf20 20 MB/min 58. VIDEO_CQ = 22 (akayuki_vision.py): fidelity first; 26-30 = 2-4x smaller.
Clean screen frames should compress better than this re-encode: check the size in the next report.

Review fixes: re-read tag includes RangeNet + record width (new columns get filled); depth range
computed once per frame; motion maps saved 480 wide (86 -> 25 MB); night school keeps 5 model
backups and can delete old, already re-read footage (--keep-videos N, opt-in); laptop bundle
carries the modules the health check imports; light blur training (15%) no better: BLUR_P 0.

## Python 3.15 features, measured (3.15.2, normal GIL build)

| feature | result |
|---|---|
| JIT (PYTHON_JIT=1) | slower: reading 6.30-6.43 ms vs 6.01-6.10 ms off. Python code is ~0.02 ms of a 6 ms reading (the rest is numpy / OpenCV / GPU). Off. |
| compression.zstd for session files | zstd 9: 73 vs 78 MB (zlib), zstd 19: 66 MB but 34 s to save; would replace np.savez / np.load everywhere (and the laptop's 3.13): not worth it |
| concurrent.interpreters | numpy can't be imported in a sub-interpreter: the watchers stay processes |
| profiling.sampling | adopted: `python akayuki_check.py --profile [SECONDS]` attaches to the running coach (all threads + watcher / helper processes), saves a flame graph to reports/ and lists who held Python's lock |
| UTF-8 mode on by default | open() is UTF-8 now; the code still names the encoding (the laptop runs 3.13) |
| lazy import | only start-up time; not used |
| free-threaded (no GIL) | not this build (and torch would need its own build) |

## GPU freezes (30 Nov 2026) and the light defaults (1 Dec)

Three hard freezes while the coach ran (20:56, 21:09, 21:24): fans to 100%, black screen, reboot
needed. Windows logged only "rebooted without cleanly shutting down" (Kernel-Power 41, bugcheck 0),
no driver-reset event, no crash dump. The third had nvidia-smi logging every second: at most
69 °C and 152 W (limit 245 W), ~55% busy, then "GPU is lost". The coach's vision ran at a steady
~29 readings/s right up to each freeze. OCCT power and 3D adaptive tests passed (user, 1 Dec).
An NVIDIA driver update (617.42) was installed at 20:40 that evening.

What the coach does that a stress test doesn't, and what changed:

| Suspect | Before | Now (default) |
| --- | --- | --- |
| Live HUD: full-monitor, topmost, see-through layered window (colour key + alpha), redrawn ~8x/s, excluded from capture (WDA_EXCLUDEFROMCAPTURE), over a borderless game | always on | off; `--overlay` for practice |
| Several CUDA users at once: vision thread (BladeNet in a CUDA graph), main thread (coach + sword models), depth-helper process (Depth Anything) | all on the GPU | only the vision thread; models on the CPU, helper off (`--gpu full` = old) |
| NVENC session video | on | libx264 on 2 CPU threads (~16% of one core) |
| Global pynput mouse hook logging every mouse move into Python, never read | on | removed; buttons read with GetAsyncKeyState per tick |

Still to check: whether the freezes stop (needs a session), and the 20:40 driver update.

# Folder tidy-up and launcher (1 Dec 2026)

The root held 20 `akayuki_*.py` scripts, four requirements files, the setup script, the PDF and
`game_knowledge.json`. Moved (git mv, nothing deleted except the 5-line `replay_bench.py` shim):

| Was | Now |
|---|---|
| `akayuki_*.py` | `tools/akayuki_*.py` (run as `python tools/akayuki_coach.py ...`) |
| `game_knowledge.json` | `assets/game_knowledge.json` |
| `requirements*.txt`, `setup_envs.bat` | `setup/` (the .bat switches to the project folder itself) |
| the design PDF, `PROMPTS.md` | `docs/` |
| `replay_bench.py` (shim) | removed: run `bench/replay_bench.py` |

Code changes: `akayuki_paths.ROOT` is now `tools/..` (new `TOOLS`, `SETUP`); messages that showed
paths relative to the script folder now use `ROOT`; the coach puts its own folder on `sys.path`;
`bench/*.py` and `pose/common.py` add `tools/` to `sys.path`; the laptop bundle stores
`tools/...`, `assets/game_knowledge.json` and `setup/requirements_laptop.txt` at the same paths.
Older entries above use the old script paths.

New: `akayuki.py`, one window for every tool (Play, Label & train, Check, Laptop, Reports). Each
card runs its tool in `.venv-live` (3.13) or `.venv-lab` (3.15), shows the output and can be
stopped. Stop is Ctrl+C for the tool (`tools/launcher_site/sitecustomize.py` waits for a stop file
and raises KeyboardInterrupt, which works without a console window), so the coach still trains and
writes its report; a second press force-stops. `py akayuki.py --smoke` starts every card's
command with `--help` (44/44 parse).

Checked after the move, both envs: `tools/akayuki_check.py --quick` 7 pass / 1 warn / 0 fail and
`tools/akayuki_vision.py --calib` 15/15, the same as before it. No timings changed (no code in the
read path moved or changed), so the replay bench wasn't re-run.

## torch.compile in lab (4 Dec 2026)

Design 8.6 / 14.5. Lab only: `.venv-live` was not touched (`pip freeze` identical before/after).

**Setup.** `triton-windows==3.9.0.post30` installed into `.venv-lab` with `--no-deps` (pip changed
nothing else; torch 2.15.0+cu134 / torchvision 0.29.2+cu134 kept) and pinned in
`setup/requirements-lab.txt`. xformers not installed: no project code uses it.
Triton's bundled TinyCC can't compile against Python 3.15's headers (`pyport.h:501: no supported
thread-local variable storage classifier`), so the kernels' C launchers are built with MSVC.
`tools/akayuki_compile.py` does that per process: vswhere -> VS 18 `vcvars64.bat` -> copies its
environment, sets `CC=cl`. It strips quotes from the PATH it hands to vcvars, because the machine
PATH entry `C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit"` (stray quote)
makes vcvars64.bat fail with "\NVIDIA was unexpected at this time". No Triton / no MSVC / no CUDA /
a failed compile -> eager mode and a one-line note. Self-test: `python tools/akayuki_compile.py`
(GELU kernel compiled in 7.1 s cold, max difference vs eager 4.8e-07).

**Measured** (`bench/compile_bench.py`, results in `bench/compile.json`; RTX 4070 SUPER, Py 3.15.2).

BladeNet training step (batch 16, 384x208, FP16 autocast, AdamW, 24 real batches; timed per step with sync):

| mode | p50 ms | p95 ms | first step |
|---|---|---|---|
| eager | 113.6 | 121.9 | 1.9 s |
| `torch.compile` default | **29.9** | **32.9** | 2.0 s (41.6 s with a cold cache) |
| max-autotune-no-cudagraphs (first run) | 26.1 | 27.3 | 155 s |

First run, same order: eager 107.0 / 113.6 vs compiled 26.8 / 27.8. Why so large: in eager,
cuDNN's FP16 channels-last BatchNorm kernels are 82% of the GPU time (profiler, 5 steps);
Inductor writes its own. First-step loss eager vs compiled: relative difference 1e-6. Loss after
192 steps 0.178 vs 0.183 (eager vs eager across runs: 0.167 vs 0.178, so within noise).

Whole `train(epochs=20)` (data loading included, scratch model files, models/ untouched): eager
205 s, compiled **132 s** (compile time included). Held-out after only 20 epochs: enemy F1 0.19 vs
0.24, own blade 63% vs 71%: not worse. A full 120-epoch run hasn't been compared yet.
-> **`TRAIN_COMPILE = "default"`** in `akayuki_bladenet.py` (`train --compile off` = the old way).
max-autotune: 2% faster per step for 2.5 min more compiling: not worth it.

BladeDetector (FP16 network only, 96 held-out frames, 1000 calls each):

| runner | batch 1 p50 / p95 ms | batch 4 p50 / p95 ms | first call |
|---|---|---|---|
| eager | 1.53 / 1.76 | 2.04 / 2.59 | 0.1 s |
| hand-written CUDA graph (14.2) | 0.61 / 0.96 | 1.81 / 2.30 | 0.01 s |
| `torch.compile(mode="reduce-overhead")` | **0.46 / 0.64** | **1.41 / 1.88** | 1.2 s warm cache, 7 s cold |

Compile vs graph: max map difference 0.005-0.006; same blades (within 1% of the frame) on 95/96
images; held-out F1 read like the coach (frame + close-ups) 0.5217 both.

Replay bench, held-out session_20261126_011156, Py 3.15, `--split` (`bench/runs/compile_*/`):

| runner | read p50 / p95 ms | read.bladenet p50 / p95 ms | max | events | outputs vs baseline |
|---|---|---|---|---|---|
| graph | 10.28 / 16.95 | 3.79 / 8.82 | 358 ms | 287 | MATCH (b8a33aaea6b2 / 2ba3e009d09f) |
| compile | 9.49 / 16.25 | 3.11 / 7.76 | **1945 ms** | 289 (+2 parries) | different |

p95 improves but the outputs don't match, and each new close-up count (batch size) compiles again
mid-session (a 1.8 s stall). -> **`BLADE_RUNNER = "graph"`** stays; `"compile"` is opt-in for lab
tools. Live (3.13) has no Triton, so it would fall back to the graph anyway.

**To do yourself:** fix the PATH entry (admin PowerShell; removes the stray quote from the machine
PATH; open a new terminal afterwards):

    $p = [Environment]::GetEnvironmentVariable('PATH','Machine'); [Environment]::SetEnvironmentVariable('PATH', $p.Replace('Windows Performance Toolkit"', 'Windows Performance Toolkit'), 'Machine')

The helper works without it; running `vcvars64.bat` by hand in a terminal needs it.

## Cosmetics: every look a fighter and blade can have (7 Dec 2026)
From your shop screenshots (v1.4.6): `assets/cosmetics.json` holds 10 outfits, 25 head items, 7 katana + 3 tachi
skins and the 20 body colours. The body colours are exact swatch values; blade colours are measured from the shop
pictures. `tools/akayuki_cosmetics.py` prints a summary. What uses it:
- `recorder_profile.json` `cosmetics` (your loadout) is copied into every `meta.json`.
- Vision start-up: `own_mode` gets a WARNING when your equipped skin isn't red. Both the own-blade colour rules
  and BladeNet's own head were made on your red skin. Your current skins (Akayuki, Izanami's Woe) give no warning.
  No per-frame code changed, so replay-bench outputs are unchanged.
- Studio (not run here, no Studio open): `Cosmetics.lua` (new, installed by InstallFromDisk), OutfitBuilder body
  colours from the palette (`COLOURS = "game"`), DuelOutfit armour / helmets / masks / hats / pumpkin
  (`LOOK = "catalogue"`), and SynthDriver dressing fighters and skinning blades (`DRESS, SKINS = true, true`).
  Each has a switch back to the old look. Labels are unchanged: keypoints come from body parts and the Hilt/Tip
  attachments, and clothes are CanQuery = false.
- BladeNet `train --hue P` (recolour P of the frames, own blade not taught on them; saved as
  `blade_net_hue.pt`) and pose `train.py --hsv-h`: both OFF by default. With hue off, augment is identical
  to the old code (200 of 200 samples: same picture, labels and random draws).
- **Not measured:** the hue-off vs hue 0.3 BladeNet comparison. The hue-off run (old training code) died at
  about epoch 40 with `CUDA error: unknown error` and the PC hard-rebooted (Kernel-Power 41, 19:51:58). Same
  signature as 5 Dec; there were also unexpected shutdowns on 6 Dec and at 18:24 on 7 Dec. Rerun it only after
  checking the GPU power connector.
- Test: `tests/verify/t31_cosmetics.py` (3.13 and 3.15: all pass). t22, t24, t27, t28, t30 and t11 still pass.


## Night school: crash safety and fair checks (8 Dec 2026)
`tools/akayuki_night.py` reviewed and updated (not run for real: GPU jobs wait for the power connector check).
- Crash safety: the report is rewritten after every step, `reports/night/running.json` names the running step (the
  next run reports where a crash stopped it), model installs are atomic, the coach and sword model are backed up first,
  damaged model files are put aside and the newest backup restored, a GPU error stops the run, and steps are skipped
  below `--min-free-gb` (10 GB). `--schedule` now uses `.venv-lab` and prints an optional `nvidia-smi -pl` power cap.
- Fair checks: the BladeNet held-out split moves as labels are added. Measured: of today's 114 held-out frames, the
  model committed before 8 Dec had trained on 71. Night school now compares old and new only on frames held out for
  both (`<model>.heldout.json` next to each installed model; with no list yet, same frame counts = same split,
  otherwise the report says the check is biased). It needs 30 such frames (a setting).
  RangeNet: the same, in sword showings.
- The coach and sword model keep the old version unless the new one's held-out loss (the end of every session) is
  at most 1% worse: `retrain(gate=True)` / `duel.train(gate=True)`, off by default, so after a session the coach
  trains exactly as before. `--no-coach-gate` gives the old behaviour. Their saves are atomic now.
  Both gates were run for one epoch on copies of the models (real files untouched). Sword model: 0.3171 vs old
  0.3202 on 2612 moments (installed) and 0.3263 vs 0.3202 (kept old). Coach, on 2 sessions: 0.4366 vs old 0.4148 on
  162 moments (kept old); without the gate it saves as before. (Some of these checks first ran briefly on the GPU by
  mistake: on Windows CUDA_VISIBLE_DEVICES="" un-sets the variable; use -1 to hide the GPU.)
- A step whose inputs haven't changed since its last good run is skipped (`--force` runs it anyway).
  `--cooldown S` pauses between GPU steps.
- The report starts with a status line and the coach's game versions (now 1.4.2 x7, 1.4.4 x1, one untagged:
  session_20261204_194600). Versions are still pooled. Recorder v2 sessions aren't used by night school yet.
- Test: `tests/verify/t32_night_safety.py` (3.13 and 3.15 pass). t28, t29, t30 and t11 still pass.

## Sword finder: YOLO pose vs BladeNet (9 Dec 2026)
Question: would a YOLO pose model with 2 classes (`my_sword`, `enemy_sword`) and 2 keypoints (`hilt`, `tip`)
find swords better than BladeNet? `bench/sword_model_compare.py` trains both on the same frozen copy of
`data/blade_frames/labels.json` (814 frames). It scores them on BladeNet's own held-out frames with BladeNet's
own rules: 126 frames, 56 enemy blades that count, 91 of your blade. Thresholds were tuned on those frames for
both. RTX 4070 SUPER, one run each (seed 0). Results: `bench/sword_compare.json`.

| Model | Enemy F1 | Found | Real | Hilt/tip right | Your blade | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- |
| BladeNet 384x208, as trained now (with self-labelled frames) | 0.410 | 30% | 63% | 88% | 90% | 2.3 / 2.8 ms |
| same, read like the coach (with close-ups of far enemies) | 0.504 | 59% | 44% | | | |
| BladeNet, hue 0.3 | 0.347 | 30% | 40% | 76% | 88% | 2.9 / 3.6 ms |
| BladeNet, your labels only (same data as YOLO) | 0.371 | 46% | 31% | 81% | 88% | 2.9 / 3.6 ms |
| **YOLO26n-pose 640** (your labels only, whole frame, no close-ups) | **0.661** | **70%** | 63% | **97%** | **97%** | 8.4 / 8.9 ms |

- YOLO finds far more enemy blades at the same precision, gets hilt and tip the right way round nearly always,
  and reads your blade better. Its latency is PyTorch FP16 through Ultralytics (pre 0.46, inference 7.12,
  post 0.79 ms p50), not TensorRT yet.
- Caveats: one split and one seed, and only 56 enemy blades, so each F1 is good to about +-0.1. YOLO looks at
  640 px and BladeNet at 384 px. The installed `models/blade_net.pt` (8 Dec) scores 0.576 whole-frame and
  0.543 like the coach here, but it may have trained on some of these frames, so those numbers are optimistic.
- Hue 0.3 made BladeNet worse, so `HUE_P` stays 0.
- GPU: 41 min logged (`debug/gpu_log_20261209.csv`), at most 204 W and 79.5 C, no crash.

### Wired in (9 Dec 2026)
- Model: `models/sword_yolo_v1/` (best.pt, best.onnx, best_fp16.engine, metrics.json). Reader:
  `tools/akayuki_swordyolo.py` (`YoloSwordDetector`, the same interface as BladeNet's detector, plus `check` / `show`).
- Switch: `akayuki_vision.SWORD_FINDER` = `"yolo"` (default) or `"bladenet"`. You can also set it with the
  `AKAYUKI_SWORD_FINDER` env var, `akayuki_coach.py --sword yolo|bladenet`, or the launcher's coach card ("Sword finder").
  If YOLO can't load (no engine, no TensorRT, no GPU), the vision uses BladeNet and says why (`FrameReader.sword_note`).
  Laptop mode keeps its ONNX BladeNet. The old models and code are untouched.
- TensorRT scores lower than PyTorch on the same input. An FP32 engine is the same (score diff 0.49 vs PyTorch),
  so it's the exported graph, not FP16; not solved. Held-out, read like the coach (BladeNet: 0.504):

  | Backend | Threshold | Enemy F1 | Found | Real | Your blade | find_tensor p50 / p95 |
  | --- | --- | --- | --- | --- | --- | --- |
  | PyTorch (lab only, no Ultralytics in .venv-live) | 0.5 | 0.685 | 66% | 71% | 97% | 8.5 ms |
  | **TensorRT FP16 (live)** | 0.6 | **0.624** | 52% | 78% | 93% | **1.47 / 1.55 ms** |

  BladeNet's shortest-blade cut (`MIN_LEN`) is not used for YOLO: it dropped a third of YOLO's held-out hits
  (short, far blades).
- Replay bench (`bench/replay_bench.py --split`, .venv-live, RTX 4070 SUPER; files `bench/sword_replay_bladenet.json`
  and `bench/sword_replay_yolo.json`):

  | Video | Stage | BladeNet p50 / p95 ms | YOLO p50 / p95 ms |
  | --- | --- | --- | --- |
  | held-out session_20261126_011156 (960 wide, 16845 frames) | read | 9.93 / 13.95 | 9.04 / 12.24 |
  | | sword finder (read.bladenet) | 3.74 / 6.49 | 2.62 / 3.57 |
  | | read.prep | 0.57 / 0.69 | 0.99 / 1.77 |
  | | read.range | 0 / 1.60 | 0 / 1.09 |
  | raw_20261204_181428 (2552 wide, live size, 1500 frames) | read | 15.12 / 34.19 | 17.59 / 27.22 |
  | | sword finder | 4.40 / 20.68 | 6.24 / 11.88 |

  p95 is better on both videos. p50 is worse at live size (+2.5 ms), because YOLO reads the 640 px frame and
  BladeNet reads 384 px.
- Outputs change. Held-out session: deaths, hits, kills, severs and wounds are identical, but parries go 108 -> 3.
  On the raw clip: parries 3 -> 0, the rest identical. On the first 6000 held-out frames, BladeNet put an enemy blade
  within `CLASH_DIST` (0.025) of your blade on 113 frames, YOLO on 2. All 8 such frames checked by eye
  (frames 64-1219) were wrong in BladeNet: the "enemy blade" was a second copy of the blade it had already called
  yours. YOLO gives each blade one class, so these fake clashes go away. Parry counts from BladeNet sessions
  were mostly these; don't compare them with YOLO sessions.
- Seen in the same frames, both finders: with your sword sheathed, they sometimes call a far enemy's blade
  yours. To fix this, label more frames with a sheathed sword.
- YOLO also misses some real enemy blades that BladeNet found (frame 916). It finds an enemy blade on 1120 of
  6000 held-out frames vs BladeNet's 2379; going by the held-out precision (78% vs 44%), most of that gap is
  BladeNet false positives.
- Kept under CLAUDE.md: p95 improves, and accuracy improves on the held-out frames (0.624 vs 0.504).
- Test: `tests/verify/t36_swordyolo.py` (decode and letterbox, model folder, BladeNet fallback, GPU checks).
- Export fix: `pose/export.py onnx --fp32` used to overwrite the FP16 `best.onnx`. It now moves it aside and
  restores it.


## Sword model v2: the parry labels (10 Dec 2026)
Problem: the sword model (`tools/akayuki_duel.py`, `models/duel.pt`) learns three outcomes: impact, parry and hit. The parry
labels came from the coach's BladeNet-era clash readings. In the 5 sessions with video, only 7 of 151 parry ticks lie within
1 s of a blade contact confirmed by eye (`reports/parry_speed_theory.md`, `bench/parry_theory/`).
Those labels also counted as "went well" for style learning, and as +0.8 x p_parry in the advice score.

Switch: `akayuki_duel.DUEL_VERSION` (env `AKAYUKI_DUEL`), default `v2` since 10 Dec (your choice). With a model pack
in use the default stays `v1`, because the pack's own sword model was trained with the old labels.
- `v1`: `models/duel.pt`, as before.
- `v2`: `models/duel_v2/duel.pt` (+ metrics.json). The parry column is still trained, but only as a hidden helper. It is
  not shown (coach line and HUD say "parry n/a"; the overlay drops the Clash row), it is not in the advice score, and style
  learns from landed hits only. `advise()` returns `parry_learned`.

Compared by `bench/duel_v2_compare.py` (.venv-lab, RTX 4070 SUPER). Each version is trained fresh for 12 epochs from the same
5 seeds and scored on the held-out session (2514 windows: 795 with a landed hit, 96 with a hit taken). Parry isn't scored,
because its labels are the problem. Results in `bench/duel_v2_compare.json`:

| Version | Landed hit AUC | Hit taken AUC | Same best move as v1 | advise() p50 / p95 |
| --- | --- | --- | --- | --- |
| v1 (parry labels as before) | 0.718 | 0.675 | | 1.03 / 1.33 ms |
| **v2** (parry column a hidden helper) | 0.718 | 0.680 | 81% (51-94% by seed) | 1.02 / 1.23 ms (same network) |
| v2drop (parry column not trained) | 0.729 | 0.629 | 79% | same network |

- Dropping the parry column outright ranked hits taken worse in 4 of 5 seeds. The noisy column still teaches "blades are
  close", which helps predict being hit. That's why v2 keeps it as a hidden helper.
- v2 matches v1's accuracy. Its advice differs in about 1 decision in 5, because it no longer chases misread parries. Whether
  that advice is better can't be measured without real parry labels.
- Accuracy matches but the advice changes, so CLAUDE.md's rule alone didn't decide it. You chose v2 as the default
  (10 Dec). To go back, set `$env:AKAYUKI_DUEL="v1"` before starting the coach.
- The installed `models/duel.pt` scores 0.739 / 0.679 on the same windows. It was trained longer, with night-school top-ups.
  `models/duel_v2` is seed 0 (0.721 / 0.684). Night school trains whichever version is switched on.
