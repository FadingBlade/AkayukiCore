# Optimal epochs per model (5 Dec 2026)

Tool: `python tools/akayuki_epochs.py [--models ...] [--quick]` (test: `tests/verify/t29_epoch_sweep.py`).
It trains every model from scratch into a temporary folder (never `models/`), on your real recordings
with each model's own held-out split, checks the held-out part every epoch, and writes
`reports/epochs/epochs_<time>.md` + `.json`.

- Constant learning rate (duel, agent): one long run, best epoch = lowest held-out loss.
- One-cycle learning rate (coach, BladeNet, RangeNet): the schedule depends on the length, so
  several lengths are trained and compared on their best held-out score.
- "Recommended" = the shortest epoch / length within 1% of the best held-out score.

## Results

Data: the 9 sessions in `data/sessions` (coach 30,398 moments; agent 28,811), 628 labelled BladeNet
frames (+385 self-trained), 3,008 RangeNet swords. Cloud = CPU, 4 threads, Python 3.13, torch 2.15.
GPU = RTX 4070 SUPER, Python 3.15, torch 2.15 (.venv-lab).

| Model | Before | Now | Best held-out (epoch) | s / epoch | Where measured |
| --- | --- | --- | --- | --- | --- |
| Coach habits net (one-cycle) | 12 | **8** | 0.347-0.350 at epoch 6 in every run of 8-30; 4 epochs 0.357 | 20.6 (CPU) | cloud |
| Sword / duel model (constant) | 12, no held-out | **10 max, keeps best, stops after 8 bad epochs** | 0.684 at epoch 3; 3.51 by epoch 60 (heavy overfitting) | 1.2 (CPU) | cloud |
| Agent (constant) | 15, no held-out | **12, keeps best, stops after 6 bad epochs** | 0.888 at epoch 12; 1.11 by epoch 40 | 17.9 (CPU) | cloud |
| RangeNet (one-cycle) | 60 | 60 (unchanged) | 0.785 (60 run, epoch 24); 90 run 0.792 (+0.007, within noise of 41 held-out swords) | 3.9 (CPU) | cloud |
| BladeNet (one-cycle) | 120 | 120 (unchanged) | 30: 0.458 (ep 23); 60: 0.556 (ep 40); **120: 0.647 (ep 94)**; 160 not run | 2.7-3.7 (GPU), 136 (CPU) | your PC |
| Anticipation net (steps, SYNTHETIC only) | 1500 steps | 1500 (unchanged) | 400 fails TTI + miss recall; 800 and 1500 pass all four 5.5 criteria; 1500 best (TTI 25.6 ms); 3000 crashed | 65 ms / step (GPU) | your PC |
| Pose YOLO (pose/train.py) | 150, patience 40 | unchanged | ultralytics already early-stops on its own val set | - | - |

BladeNet score = held-out F1 + 0.25 x own-blade accuracy. Coach/duel/agent scores are held-out losses
(lower is better), so they are not comparable across models.

## Notes

- Coach: the best epoch is 6 whatever the length, and the training already keeps the best held-out
  epoch, so 8 gives the same model as 12 in two-thirds of the time.
- Duel: in production it fine-tunes from the saved `models/duel.pt` after every session, so the best
  epoch there is even earlier; the new held-out check (last 10% of each session, gap SEQ + AHEAD) and
  early stop handle that. `VAL_FRAC = 0` in `akayuki_duel.py` gives the old behaviour.
- Agent: `--patience 0` gives the old behaviour (all epochs, last one saved).
- RangeNet's held-out set is only 41 swords: curves jump by +-0.1 between epochs. Label more enemy
  blades before tuning it further.
- BladeNet 160: both GPU crashes (15:49 and 16:40, `CUDA error: unknown error` then Kernel-Power 41
  reboot) came after minutes of full load at ~194 W, 66 C. Power delivery, not the code. Not rerun;
  160 is dropped from the BladeNet sweep (user, 5 Dec), which now tries 30, 60 and 120.
- Anticipation net, resnet18, no pretraining, synthetic held-out session (`anticip/train.py` on the
  user's branch `claude/prompt6-anticip-9a21fa`, which isn't in this repo):

  | Steps | Zone acc | TTI median (p90) | Miss recall | False misses | Zone acc >= 100 ms early | Train time |
  | --- | --- | --- | --- | --- | --- | --- |
  | 400 | 0.911 | 44.4 ms (98.6) | 0.22 | 0.00 | 0.88 | 29 s |
  | 800 | 0.932 | 35.8 ms (74.0) | 1.00 | 0.00 | 0.91 | 57 s |
  | 1500 | 0.934 | 25.6 ms (65.4) | 1.00 | 0.00 | 0.91 | 107 s |
  | 3000 | GPU crash at ~step 1800 | | | | | |

  Synthetic flat drawings: this says how long the pipeline needs, nothing about the real game. Redo
  the sweep on real sessions once Prompts 3c and 4 land.
- Third GPU crash at 16:58 (anticip 3000 run, ~4.5 min continuous load, 245 W limit, 77 C). Re-seat
  the GPU power cable before more long GPU runs.
- Still open: GPU seconds/epoch for coach, duel, agent, RangeNet
  (`python tools/akayuki_epochs.py --models range coach duel agent` in .venv-lab once the PC is stable;
  try `nvidia-smi -pl 160` first).
