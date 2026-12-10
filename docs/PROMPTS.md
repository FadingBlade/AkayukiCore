# Prompts for Claude Code, in order

## How to use these

- **One prompt = one session.** Start a fresh session (or `/clear`) for each task. CLAUDE.md carries
  the rules, so every prompt can stay short.
- **Effort:** use the level given for each prompt. High = planning, architecture, hard debugging.
  Medium = well-defined building tasks.
- **Fill in the `<...>` parts** before sending (file paths, your answers about the game).
- **Between prompts:** read the diff, run what it tells you to run, and commit with git
  (`git add -A && git commit -m "task N"`). If a task makes things worse, revert with git and ask
  for a fix in the same session.
- **Never skip the "Done when" check.** If it fails, stay in the session until it passes, or
  write down why and move on deliberately.

### Structure of every prompt
```
Context:   which design sections, which of my files, what already exists
Task:      one deliverable
Constraints: anything beyond CLAUDE.md
Done when: a measurable check
Report:    what to show me, then stop
```

---

## Phase 0: understand before changing (do once)

### Prompt 0: gap report (effort: HIGH, no code changes)
```
Context: Read CLAUDE.md, docs/akayuki_design.md (all of it) and my whole codebase, including how
my trained models are loaded and what their inputs/outputs are. My recordings are in data/sessions (one .npz per session) and data/video (session video + .times.npy).

Task: Write docs/gap_report.md. Don't change any code.
1. What my current AI already does, mapped to the design's sections (cite files and functions).
2. Every place my code differs from the design. For each: is the design's way better for this
   game, is mine better, or is it unclear? Give reasons.
3. Design assumptions that don't match my code or models (classes, inputs, outputs, frame rate,
   resolution, keys).
4. A task list that follows design section 11 (coach first), each task under 2 hours, each with
   files touched, how it's tested, and the check that proves it worked. Map it onto Prompts 1-14
   in docs/PROMPTS.md and tell me where my code means a prompt should change or be skipped.
5. Run every script in tests/verify that works without the game; report the results.

Ask me anything you can't work out from the code instead of guessing.
Done when: docs/gap_report.md exists and every tests/verify script was run or explained.
```

---

## Phase 1: the coach (nothing sent to the game)

**Status and order (4 Dec 2026).** Done: 0, 1, 3a-3b (labelling tools; training waits for my
labels), 5, 9. Open: 3c (train the fighter model once I've labelled), 4, 2 (reduced, after 3c),
6, 7, 8. Order from here: **4 now** (in parallel with my labelling), then 3c, then 6, then 7 and 8.
Prompt 6 needs 3c (keypoints for zones) and 4 (blood bar and poise for contact labels); Prompt 7
needs 4 and 6; Prompt 8 needs 6. Code for 6 can be written before then, but its metrics can't.
Training, the replay bench and anything with my recordings run on my PC (GPU, data, Studio);
cloud threads get the code and the LFS data except the videos (see .lfsconfig).

### Prompt 1: environments and baseline (effort: MEDIUM)
```
Context: design sections 3, 10 and 12.1; reference_code/setup_envs.bat, replay_bench.py, helpers.py.
Task: Pin .venv-live (3.13, created 30 Nov with torch 2.15.0+cu134) and set up .venv-lab (3.15), keeping
one OpenCV package (see docs/gap_report.md), with pinned versions in setup/requirements-live.txt
and setup/requirements-lab.txt. Wire my existing pipeline into the replay bench as stages, add
StageTimer to the live loop, and record a baseline on data/video/session_20261126_011156.mp4 and data/video/session_20261125_195556.mp4
(each with its .times.npy next to it; 960x518, ~25-27 fps).
Done when: `python bench/replay_bench.py data/video/session_20261126_011156.mp4` runs my current pipeline end to end and saves
p50/p95 per stage to bench/baseline.json.
Report: the baseline table, then stop.
```

### Prompt 2: newest-frame pipeline (effort: HIGH)
```
Context: design sections 2, 4.1 and 4.3; reference_code/capture.py and detect.py; bench/baseline.json.
Task: Move capture and vision into their own threads with LatestSlot mailboxes, and switch the
detector input to a 640x640 crop that follows the opponent (fallback to full frame after 5 lost
frames). Keep my current detector model.
Done when: on the replay bench in --realtime mode, the age of the frame being processed stays
under 2 frames at p95, and detections match the baseline on the same frames.
Report: before/after table, then stop.
```

### Prompt 3: detector with blade keypoints (effort: HIGH)
```
Context: design sections 4.2, 0b and 0c; my current detector (tools/akayuki_bladenet.py, models/blade_net.pt) and its
labels (data/blade_frames/labels.json, 628 frames); recordings in data/video/ and any raw clips in bench/.
Task: Plan and build the YOLO26n-pose 'fighter' model with 7 keypoints (head, chest, hips,
left hand, right hand, hilt, blade tip), a 6-way blade-type classifier (incl. Tanto), and
'thrown_tanto' and 'landed_tanto' classes (design 0e-0f; TANTO OUTLINE on). Include Christmas skins:
- a frame sampler that picks 600 varied frames from raw recordings (maps, times of day, outfits);
- a pre-labelling step (my current model and/or a large pose model) so I only correct labels;
- dataset YAML (kpt_shape [7,3], flip_idx [0,1,2,4,3,5,6]), training script for .venv-lab,
  and the FP16 engine export for .venv-live.
Tell me exactly what I have to label by hand and with which tool.
Done when: the scripts run on a 20-frame sample end to end, and the plan for the full set is written.
Report: the labelling instructions, then stop. (After I've labelled: a follow-up session trains,
evaluates on data/heldout and compares with my current detector.)
```

**3c hand-over ready (5 Dec 2026):** `anticip/pose_pass.py` turns a trained `models/fighter_v<k>/best.pt`
into `pose.npz` for Prompt 6 (test t31; see docs/anticip.md "The pose pass"). 3c itself still waits for the
labels: 12 of 600 frames were saved after pre-labelling when this was written.

### Prompt 4: HUD readers (effort: MEDIUM)
```
Context: design sections 0b, 4.2 and 5.2, tests t14, t16 and t21; tests/verify/replay_bench.py.
Task: Build hud.py with: health bar (vectorised, 0.5 s persistence filter), dash pills (1-3), the poise
bar (own and opponent's) with a stagger flag, ping and score digits by template matching (build the templates from my frames),
and an offline event-feed reader (OCR + fuzzy match + voting across frames). Detect mirrored
or cut footage and skip it. Assume in-game text size 100% and warn if it differs; read the 1v1
rating from name tags.
Done when: on data/heldout/session_20261126_011156.mp4 (moved there in task 5d) with hand-checked events in
data/heldout/session_20261126_011156_events.csv (I write this file first: time, kind, side), hits taken and hits dealt
are each >= 90% found with no more than 1 false event per minute, and the live readers cost
< 1 ms per frame together.
Report: the accuracy table and timings, then stop.
```

### Prompt 5: recorder v2 (effort: MEDIUM)
```
Context: design section 8.1 and test t6.
Task: Build the session recorder: states.npz (float16 states, packed action bits including raw
mouse dx/dy from pynput, timestamps, intervention flag), attack clips as JPEG q90 in tar shards
(30-frame RAM ring buffer + until 15 frames after contact), hard frames, meta.json.
Done when: a 20-minute session produces files in the size ranges of 8.1, everything reloads with
a checker script, and recording adds < 1 ms per frame to the live loop.
Report: sizes and timings, then stop.
```

### Prompt 6: labeller and anticipation network (effort: HIGH)

**Code done (5 Dec 2026), metrics waiting for 3c and 4:** `anticip/` and `docs/anticip.md` (what runs
now, what waits, and the command for `models/anticip_v1/metrics.json`).

```
Context: design sections 5, 0c, 13.6 and tests t9c, t17, t18; sessions in data/sessions,
held-out session in data/heldout. Needs Prompt 3c (fighter keypoints) and Prompt 4 (blood bar,
poise). Contacts follow docs/game_notes.md: bleed start, killed outright (head/chest), bled out,
clash. A swing with no contact is a miss (not a feint). Gate first: tests/verify/t9c passes on
the real labeller. Training in .venv-lab with bfloat16 autocast; torch.compile only if
bench/compile.json-style checks show it helps.
Task: Run the auto-labeller (contact, zone, time to contact, miss, dash masking) over my
sessions, then train the anticipation net (zone, tip path 150 ms ahead, time to contact,
16-number summary) in .venv-lab, with training on clips cut short so it answers early.
Use AdamW with warm-up and cosine decay (5.3). Compare four encoders once: the from-scratch CNN, ResNet-18, MobileNetV3-Small and frozen DINOv2-S embeddings.
Done when: metrics on the held-out session are written to models/anticip_v1/metrics.json and
compared against the 5.5 pass criteria. Say plainly which criteria pass and which fail.
Report: metrics table and what to do about any failures, then stop.
```

### Prompt 7: session report (effort: MEDIUM)
```
Context: design sections 1 (priority 1), 8.5 and 12 (idea 5). Needs Prompts 4 and 6. Extend my
existing report (tools/akayuki_coach.py write_report, advice_log, exchanges) rather than replacing it;
add how I died (killed outright vs bled out) and limbs cut per opponent (docs/game_notes.md).
Split every number by my style and the opponent's sword: swings.json has own_blade / opp_blade on every
swing and death, and summary.by_own_blade / by_opp_blade (docs/styles_and_swords.md).
Task: Build report.py that turns a session folder into an HTML report: a poise timeline per round
(red-zone time, which actions filled it, wipes near the opponent), stagger punish rate, reaction time from the
opponent's readable tell to my defence, timing error per zone, zones I hit and get hit in,
my blade position at contact, distance and dash charges, the 5 costliest exchanges as clips
with the tell and ideal reaction marked, a drill recommendation, and the trend over the last
5 sessions.
Done when: for 10 exchanges I check frame by frame, reaction times agree within 1 frame.
Report: a sample report, then stop.
```

### Prompt 8: practice cues and tells library (effort: MEDIUM)
```
Context: design section 1 (practice cues, tells library), section 0c (reaction time).
Task: Add an audio cue that fires when the anticipation net is confident an attack is coming
(dojo/private use only, off by default, no game input), and a tells library page per attack
type: earliest confident frame and example clips, per opponent sword (docs/styles_and_swords.md).
Use the PvE arena (design 0e): if the bots' next-cut indicator is visible, use it to score the cue.
Done when: in the PvE arena, the cue sounds before contact on >= 90% of swings, with <= 1 false
cue per minute.
Report: those two numbers, then stop.
```

### Prompt 9 (optional, can run alongside 3-8): Roblox Studio recreation (effort: HIGH)
```
Context: design section 13; reference_code/studio/*.lua, synth_capture.py, framecode.py.
Task: Turn the Studio plan into a checklist I can follow, review the Luau scripts for errors
(you can't run Studio, so reason carefully and tell me what to check), write overlay_check.py
(draws decoded keypoints on captured frames), make SwingLibrary.lua from my labels, and write the
A/B/C/D training comparison script from 13.6.
Done when: the scripts that don't need Studio run, and the checklist covers all of 13.7.
Report: the checklist, then stop. (I'll run Studio and come back with the overlay results.)
```

### Prompt 10: optimisation pass (effort: HIGH)
```
Context: design section 14 and reference_code/trt_detector.py, cuda_graph_step.py, gc_control.py,
process_settings.py; bench numbers so far.
Task: Apply section 14 in its order, one technique at a time, measuring each on the replay bench.
Done when: each technique is kept or rejected with numbers, and capture-to-input p95 is
reported against the 12 ms target.
Report: table of technique / p50 / p95 / kept?, then stop.
```

---

## Phase 2: sparring and auto-play (sends input)

docs/game_notes.md already holds what the official Trello confirms (design 0d). Before Prompt 12,
check the remaining open questions in-game and add the answers there: whether lock-on also turns
the camera, how a clash turns into a parry, and the exact HUD position of the poise bar.

### Prompt 11: safeguards (effort: MEDIUM)
```
Context: design section 9; reference_code/safety.py; test t10.
Task: Key whitelist at the SendInput wrapper (refuse everything else), F10 stop + release all, F9 pause
(my hotkey scheme, see CLAUDE.md; route tools/akayuki_agent.py's Hands through it too),
focus guard, watchdog, release-all on every exit path, config lock.
Done when: an automated test shows a non-whitelisted key is refused, and the watchdog releases
everything within 250 ms of a simulated thread crash. Give me a 5-minute manual test script for the game.
Report: test results, then stop.
```

### Prompt 12: lock-on, aim and timed defence (effort: HIGH)
```
Context: design sections 6, 7.1 and tests t11-t13; docs/game_notes.md (my answers about defence).
Task: Use Q lock-on first, with lead aim only as a fallback, and adapt the defence scheduler to
the real defence mechanic in game_notes.md, including the 60-second calibration routine and live
ping from the HUD.
Done when: replay bench shows the scheduler's planned defence times against labelled contacts
(timing error p50/p90), and the dojo test plan for >= 80% successful defences is written.
Report: the timing errors, then stop.
```

### Prompt 13: policy (effort: HIGH)
```
Context: design sections 7.2-7.4, 8.3 and 0c (20-bin mouse output, label shift, IDM).
Task: Train the GRU policy with binned dx/dy (20 bins per axis, sampled live), left click
(draw-cut vs thrust), X calm draw, W/A/S/D, Shift, F, Space, the label shift by my measured reaction time, and the anticipation summary
as input. Add difficulty levels and drill modes.
Done when: on the held-out session, binned outputs reproduce my mouse-speed distribution
(mean |dx| within 15%), and per-key F1 is reported.
Report: metrics, then stop.
```

### Prompt 14: correction loop and tracking (effort: MEDIUM)
```
Context: design section 8.3 and section 12 (idea 12).
Task: Override key (Mouse4) that hands control to me and records intervention frames; retraining
with those frames weighted 3x; MLflow (or W&B) logging of datasets, configs and metrics for
every training run.
Done when: one full loop (record -> retrain -> compare on held-out) runs from one command.
Report: the command and the comparison, then stop.
```
