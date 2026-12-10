# Anticipation net (Prompt 6, tasks 6a and 6b)

Written 5 Dec 2026. Design sections 5, 0c, 13.6, 14.5 and 14.7; gap report tasks 6a and 6b.
The code is in `anticip/`; the training runs in `.venv-lab`.

## Styles and swords (8 Dec 2026)

Labeller 3 adds your style and the opponent's sword to every reading, swing and death, and
`train.py --cond` trains a net that is told both (off by default; old models are unchanged and load
as before). Every `metrics.json` now splits the held-out scores per sword. See `docs/styles_and_swords.md`.

## What runs now

| Part | File | Status |
| --- | --- | --- |
| Labeller: contacts, zones, time to contact, miss, dash masking, deaths | `anticip/labeller.py` | passes `tests/verify/t25_labeller.py` (t9c checks on the real labeller + 13 game cases) on 3.13 and 3.15 |
| What 3c and 4 hand over (`pose.npz`, `hud.npz`) | `anticip/interfaces.py`, `anticip/pose_pass.py` | Prompt 4 adapter **works**; the 3c pose pass **works** (test t31) and waits only for `models/fighter_v<k>/best.pt` |
| Clips -> cached frame arrays (decoded once) | `anticip/dataset.py` | runs on recorder-v2 clip shards |
| Anticipator (5.1) with 4 encoders | `anticip/model.py` | runs |
| Training (5.3), encoder comparison, scoring vs 5.5 | `anticip/train.py` | runs end to end on synthetic sessions |
| Synthetic sessions (pipeline proof only) | `anticip/synth.py` | `models/anticip_v0_synth/` and `_synth_2/` (same numbers, 2 has the extra metrics) |
| Both recorder clip formats (default, and `--clip-rate capture` from branch `claude/upbeat-robinson-5ae2ed`) | `anticip/dataset.py` | passes `tests/verify/t27_dataset_capture.py` (no GPU); in-between frames get their own time and a shorter time to contact |
| End to end: synth -> labeller -> training (4 encoders) -> metrics, never-overwrite rule | `tests/verify/t26_anticip_e2e.py` | passes in .venv-lab (needs CUDA, ~30 s) |

`anticip/train.py` never overwrites a model: if `<out>/model.pt` exists it stops; pick a new `--out`.

**The synthetic numbers prove only that the pipeline runs.** The crops are flat drawings, and the
ResNet-18, MobileNet and DINOv2 weights were random (no download). Don't read anything about the
real game into them.

## Synthetic run (5 Dec 2026, RTX 4070 SUPER, .venv-lab, Python 3.15, torch 2.15)

`python -m anticip.train --synth --compare --compare-steps 800 --steps 1500 --out models/anticip_v0_synth`
Data: 3 training sessions (13,110 frames, 210 clips), 1 held-out session (4,313 frames, 70 clips,
66 swings scored). Random weights for the three pretrained encoders. The labeller agreed with the
generator's own truth on 276 of 280 swings (the other 4 were dodges whose blade never came at you).
Every contact landed on the exact reading, and 186 of 187 zones were right.

| Encoder (800 steps) | Zone acc | Zone acc ≥ 100 ms early | TTI median (ms) | Miss recall | False misses | Latency p50 / p95 (ms) | Trainable params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn (5.1) | 0.822 | 0.781 | 38.8 | 1.00 | 0.00 | 1.73 / 3.42 | 0.22 M |
| resnet18 | **0.932** | 0.907 | 35.8 | 1.00 | 0.00 | 3.94 / 4.79 | 11.4 M |
| mobilenet | 0.791 | 0.757 | 63.3 | 1.00 | 0.08 | 7.50 / 9.04 | 1.1 M |
| dinov2 (cached) | 0.747 | 0.730 | 45.3 | 1.00 | 0.00 | 1.16 / 1.74 + ViT 4.91 / 5.93 | 0.16 M |

Final model (ResNet-18, 1500 steps): zone 0.934, TTI median 25.6 ms, miss recall 1.00, false misses 0.00:
all four 5.5 criteria pass **on synthetic data**. Training: 95 ms / step p50, 152 s. A second run
after the clash-zone change (`models/anticip_v0_synth_2`) gave exactly the same numbers, plus:

- zone accuracy by time before contact: 0.98 (0-50 ms), 0.99 (50-100), 0.97 (100-200), 0.87 (200-400)
- the **tell** (how long before contact the zone became right and stayed right): median 299 ms
  (quartiles 268-330); in 2 swings it was never right up to contact
- tip at +150 ms during swings: 21.6 crop px for the net vs 59.4 for a straight line from the tip's
  last velocity (2.7x better, as test 18 found). Over all frames (mostly idle) 13.6 vs 15.1.
The latencies are eager PyTorch, batch 1, one frame (encoder + GRU step), with no TensorRT and no
CUDA graph. They only rank the encoders; the live numbers come from the bench in Prompt 10.

## Changes from the 5.1 design code

- **Miss head** (`miss`, one logit per frame): 5.5 scores miss recall, and 5.1 had no output for it.
- **Aux**: 13 numbers instead of 8. Added opponent stagger, two "reader ok" flags, and `gap_dx` /
  `gap_dy` (the opponent's chest minus yours). Range decides many misses, and the crop alone can't
  show it.
- The aux numbers are **standardised** (per-column mean/std of the training frames, stored in the
  model as buffers). They also go through their own small layer, and the heads see them directly as
  well as through the GRU. Without this the miss head stayed at recall 0 on synthetic data even
  though a linear model on the aux reached 99%. The gap signal was too small in raw units to train in
  the step budget.
- The miss loss is weighted by the contact:miss frame ratio (misses are rare).
- On Windows a cache file can't be called `aux.npy`: AUX is a reserved device name, and the write
  hangs. The cache files are `f_<field>.npy`.

## How the labeller follows the game

- Contacts: `bleed_start` and `killed_outright` from the HUD (Prompt 4), and `clash` (from the HUD,
  or the vision row's own `clash` column). On the same reading, killed outright beats a bleed start,
  which beats a clash.
- A `killed_outright` zone is always head or torso (a limb slash can't kill). A bleed start can be
  any zone (limb cut, head/chest graze, stab).
- `bled_out` comes from earlier wounds, not a new cut. A swing it cuts short is masked
  (unknown outcome), not a miss.
- Zone = the part of your fighter nearest the opponent's blade tip at the contact reading (pose
  keypoints from 3c): head, torso (chest to hips), left/right arm (chest to that hand), legs.
- **Clash**: the blades meet before the tip reaches you, so the zone is the one the blade was heading
  for: the ray from the tip at swing start through the tip at the clash, at its point nearest your body.
  If the tip already touches you at the clash, it's simply that zone.
- **Deaths** (`swings.json` "deaths", for Prompt 7's "how I died"): `killed_outright` points at the
  swing that did it; `bled_out` at the last bleed start before it (within 120 s): the cut you bled from.
- A swing = the opponent's tip closing on your body faster than 2 opponent body-heights per second,
  plus 0.2 s of pull-back before it. Where there's no pose, the vision row's windup signs are used.
- A contact belongs to a swing if it lands during it or up to 0.15 s after. No contact = **miss**.
  A dash up to 0.25 s after a contact-less swing masks the whole swing (t9c logic).
- Time to contact is per reading, from the real timestamps (recorder v2 is ~30 readings/s).

All thresholds are in `CFG` at the top of `anticip/labeller.py`. They are guesses until the
10-contact check below.

## What waits, and on what

| Waits for | Why | What to do when it lands |
| --- | --- | --- |
| **Prompt 3c** (fighter pose model) | zones, the swing detector, the tip path and the aux inputs all need both fighters' keypoints | nothing to write: `python -m anticip.pose_pass <session>` runs the newest `models/fighter_v<k>/best.pt` over the session video and writes `<session>/pose.npz` (see "The pose pass" below) |
| **Merging Prompt 4** (`claude/prompt4-hud-63f669`, done, not merged) | contacts (bleed start, killed outright, bled out), opponent poise and stagger | nothing to write: `python -m anticip.interfaces hud <session>` runs `tools/hud.py` over the session video and writes `<session>/hud.npz` |
| A recorder-v2 **held-out session** | 5.5 is scored on it | record one 1.4.4 session and move it to `data/heldout/<date>_<n>/` |
| Your OK for downloads | pretrained ResNet-18 / MobileNetV3 (torchvision) and `facebook/dinov2-small` (~140 MB in all) | add `--pretrained` |

## Commands once 3c and 4 land (in `.venv-lab`, from the project folder)

1. Write the HUD file for every recorder-v2 session (training sessions + held-out). It finds the session
   video by its `.times.npy` and reads every frame once (about 15 frames/s at 2560x1440: 4.5 min for
   2 min of video, then cached next to the video):
   ```powershell
   .venv-lab\Scripts\python -m anticip.interfaces hud data/sessions/<date>_<n> data/heldout/<date>_<n>
   ```
   Then the pose files, once `models/fighter_v1` exists (3c). Its GPU speed isn't measured yet (the COCO
   stand-in ran at ~13 frames/s on the cloud CPU); run one session per command while the PC's power
   cable is suspect:
   ```powershell
   .venv-lab\Scripts\python -m anticip.pose_pass data/sessions/<date>_<n>
   ```
2. Label them, and check 10 contacts by hand (gap report 6a: 10/10 on the right reading, ±1):
   ```powershell
   .venv-lab\Scripts\python -m anticip.labeller --all
   ```
   Each session gets `labels.npz` + `swings.json` (contact reading, kind, zone per swing).
3. Train, with the one-off encoder comparison, and score on the held-out session against 5.5:
   ```powershell
   .venv-lab\Scripts\python -m anticip.train --compare --pretrained --out models/anticip_v1
   ```
   This writes `models/anticip_v1/model.pt` and `metrics.json`: zone accuracy (≥ 90%), TTI median
   error (≤ 40 ms), miss recall (≥ 60%) and false misses (≤ 10%), each with PASS/FAIL, plus the four
   encoders side by side with their latency. 5.3 also says to try `--wd 0.05` against the default 0.01
   and keep the better one on the held-out session.
4. Optional: `--compile` (torch.compile through `tools/akayuki_compile.py`). It's off by default.
   Keep it only if `train.step_ms_p95` in metrics.json drops with the same metrics.
5. Studio (13.6): pretrain on synthetic Studio clips, then fine-tune with `--init <model.pt>`.
   The Studio clips still need an adapter from `data/synth/<run>/labels.jsonl` to the session layout.

## Checked on a real recording (Prompt 4's code, not merged yet)

The bench recording `bench/runs/rec_raw_20261201_193435_py3.13` (recorder v2, 2 min) with its video
`raw_20261201_193435.mkv`, using `tools/hud.py` from the Prompt 4 worktree: all 3,600 rows lined up
with the HUD rows. 3 bleed starts and 1 killed outright were found, and the vision row added 7 clashes.
Your poise was read on 45% of rows; the opponent's on none (nothing was locked on).

The labeller ran on it **without pose** (`--no-pose`) and gave 32 "swings", 29 of them "misses".
Without keypoints a swing is any fast enemy-blade turn, and most of those aren't attacks on you. So
real training labels need 3c; `--no-pose` is only a smoke test.

## Ported from the cloud thread's version (PR #1, closed)

A cloud thread wrote a second Prompt 6 at the same time. This version was kept: it reads Prompt 4's
events instead of detecting wounds from the bar a second time, and it ran at 96 px on the GPU. From
the PR it took the never-overwrite rule, the clash zone from the blade's direction, deaths linked to
their cause, and the extra metrics (zone by time before contact, the tell, the tip path against a
straight line).

The PR's review of the existing code found two things that matter most for real accuracy. Each is a
task of its own:

- **Steady crops**: on the bench recording the recorder's 96x96 clip crop moves by more than half its
  width on 14% of reading-to-reading steps (it jumps between enemies, and between blade and name tag).
  Fix in `tools/akayuki_recorder.py` `_box`: follow one opponent (the locked target, later the 3c
  fighter box) with a jump gate and smoothing, behind a switch.
- **Clip frame rate**: clips are written at ~30 readings/s, so a 60-170 ms arc is only 2-5 frames.
  Writing clip frames at the capture rate (60-120/s) gives the net the pull-back it needs.

## Not done here

- Swing labels for the Studio SwingLibrary (`data/labels/swings.jsonl`, Prompt 9's format) need real
  labels, so they wait for step 2 above.
- The ±1 reading check on 10 real contacts (task 6a) needs real sessions with pose and HUD.

## The pose pass (Prompt 3c -> 6, `anticip/pose_pass.py`, added 5 Dec 2026)

Writes `<session>/pose.npz` from the session video. Rows and frames are lined up on the shared
perf_counter clock (states `t0_pc + t_ms`, the video's `.times.npy`); a row with no frame within 50 ms
stays NaN. The video is decoded once, and a frame shared by two rows is detected once.

**Who is who.** You and the opponent are picked together, as the cheapest pair of two different fighters:
- **you**: the fighter holding your blade (vision row `own_hilt` near a hand or inside the box), else
  the one followed from the last 0.5 s, else the one at the spot the camera keeps you. Your box must be
  at least 0.4 of the frame height: in your 12 labelled frames your box is 0.54-0.69 of the height
  and everyone else's 0.05-0.54. This stops your blade, drawn over a far enemy, from making that enemy
  "you" (seen on real frames).
- **the opponent**: the fighter holding the vision row's main enemy blade (`en_hilt`), else the one
  under the name tag, else the one followed so far. Bystanders are dropped.
- Missing hilt/tip: taken from the vision row where it saw that blade (`src_me` / `src_opp` = 2, confidence 0.5).

`pose_report.json` next to it gives the share of rows with each point and the detector p50/p95.

**Checked** (`tests/verify/t31_pose_pass.py`, no GPU, no model): frames line up (a dropped stretch -> NaN),
keypoints scale back to game-area pixels, a bystander next to the opponent is never picked, the
opponent is followed while the vision row loses the blade, and the labeller gives the same zones on
the written pose as on the true pose (100% of rows).

**Real footage, stand-in model only** (cloud CPU, 5 Dec): `bench/replay_bench.py --record --clip-crop steady`
over the first 1800 frames of `session_20261130_212108.mp4` (960x538, legacy) gave a recorder-v2
folder; `--stand-in coco` (COCO `yolo26n-pose`, 960 px) found your chest on 3% of rows and the
opponent's on 15% (p50 77 / p95 100 ms per frame on CPU). COCO misses most Akayuki avatars, and
**your own avatar is drawn see-through when the camera is close**, which COCO almost never finds. So
the stand-in can't label anything: the fighter model (with you labelled in every frame, as the guide
says) is what makes this work. The HUD pass + labeller ran on the same folder end to end.

Open: on this snowy legacy footage the HUD pass reported 12 `killed_outright` in 63 s, which looks
wrong (the death-screen look may fire on the grey rain/snow map); check `tools/hud.py` on it before
real labels are trusted.
