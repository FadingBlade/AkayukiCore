# Anticipation net (Prompt 6, tasks 6a and 6b)

Written 5 Dec 2026. Design sections 5, 0c, 13.6, 14.5 and 14.7; gap report tasks 6a and 6b.
The code is in `anticip/`; the training runs in `.venv-lab`.

## What runs now

| Part | File | Status |
| --- | --- | --- |
| Labeller: contacts, zones, time to contact, miss, dash masking | `anticip/labeller.py` | passes `tests/verify/t24_labeller.py` (t9c checks on the real labeller + 11 game cases) on 3.13 and 3.15 |
| What 3c and 4 hand over (`pose.npz`, `hud.npz`) + adapter stubs | `anticip/interfaces.py` | interfaces fixed; the two adapters raise `WaitingFor` |
| Clips -> cached frame arrays (decoded once) | `anticip/dataset.py` | runs on recorder-v2 clip shards |
| Anticipator (5.1) with 4 encoders | `anticip/model.py` | runs |
| Training (5.3), encoder comparison, scoring vs 5.5 | `anticip/train.py` | runs end to end on synthetic sessions |
| Synthetic sessions (pipeline proof only) | `anticip/synth.py` | `models/anticip_v0_synth/metrics.json` |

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
all four 5.5 criteria pass **on synthetic data**. Training: 95 ms / step p50, 152 s.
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
| **Prompt 3c** (fighter pose model) | zones, the swing detector, the tip path and the aux inputs all need both fighters' keypoints | fill in `pose_from_fighter_model()` in `anticip/interfaces.py` (the steps are in its docstring); it writes `<session>/pose.npz` |
| **Prompt 4** (HUD readers) | contacts (bleed start, killed outright, bled out), opponent poise and stagger | fill in `hud_from_prompt4()` with `hud.py`'s reader calls; it writes `<session>/hud.npz` |
| A recorder-v2 **held-out session** | 5.5 is scored on it | record one 1.4.4 session and move it to `data/heldout/<date>_<n>/` |
| Your OK for downloads | pretrained ResNet-18 / MobileNetV3 (torchvision) and `facebook/dinov2-small` (~140 MB in all) | add `--pretrained` |

## Commands once 3c and 4 land (in `.venv-lab`, from the project folder)

1. Write pose and HUD files for every recorder-v2 session (training sessions + held-out), with the two
   adapters filled in.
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

## Not done here

- Swing labels for the Studio SwingLibrary (`data/labels/swings.jsonl`, Prompt 9's format) need real
  labels, so they wait for step 2 above.
- The ±1 reading check on 10 real contacts (task 6a) needs real sessions with pose and HUD.
