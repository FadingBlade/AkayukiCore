# Always-on learning loop: staged design (11 Dec 2026)

**Status:** plan. Each milestone in section 8 is sized as one Claude Code session and comes with its own
"done when" check. Progress per milestone is tracked in the table at the end of this file.

**Your decisions in detail (11 Dec 2026):**

1. Your 81 pro-video hand labels: milestone M4 trains BladeNet with and without them, two seeds each. Both versions are scored only on held-out frames from your own footage, because the question is whether pro footage helps on your games. If "with" passes the promotion gate, the labels stay. If not, training skips them, but they stay in `labels.json` and are re-tested once the labels grow by 25%. The 107 frames that were labelled automatically from pro videos are never used either way.
2. Stricter gate: a new model replaces the old one only when all of these hold:
   * its gain is real (the confidence interval is above 0);
   * the gain is big enough to matter, e.g. at least +0.01 F1 for BladeNet;
   * two separately trained copies (seeds) both pass;
   * it is scored on at least 100 held-out frames (night school asks for 30);
   * it is no worse for any game version or control mode;
   * it is no slower on the replay bench.
Night school's "up to 1% worse is fine" no longer applies.
3. Footage: the loop never deletes footage to free space. It removes a video only if it is completely unusable: not one frame decodes, or no frame in the whole video is Akayuki gameplay. Such a video is first moved to `data/unusable/` and listed in every report, then deleted 14 days later unless you move it back. Session data files are never deleted.
4. On/off:
   * The loop runs only while you have it switched on with an "Always-on learning" button in the launcher; pressing it again stops it at once.
   * Closing the launcher doesn't stop it.
   * After a reboot it stays off until you press the button.
   * There is no scheduled start.
5. GPU: no power cap, cool-downs or temperature waits. GPU jobs are still kept short so they can be stopped quickly when you start Roblox, the coach or the bot. A CUDA error stops GPU jobs until you switch the loop off and on again.


**Goal.** Leave the PC running. When you record a session, the models read it, label what they are sure
of, retrain, and replace themselves only when they measurably beat the model in use. The work runs in
parallel where the hardware allows. Each morning a short report says what changed and asks for a few
minutes of labelling where it helps most.

**Starting point.** `tools/akayuki_night.py` already does the serial version: re-read, BladeNet
self-labelling, RangeNet, BladeNet retrain, a second re-read, coach and sword model, laptop bundle. It
also has crash markers, backups and GPU-error stops. This plan keeps that script working as it is. The
always-on loop is a new program next to it (`tools/akayuki_always.py`). Its jobs call the same step code,
and night school stays the fallback (CLAUDE.md: new versions go next to the old ones).

**Your decisions (11 Dec 2026)**, built into the sections below:

| # | Question | Decision | Where |
| --- | --- | --- | --- |
| 1 | Your 81 hand labels on pro-video (`ext_*`) frames | Test whether they improve the model; keep them only if they do | 7.2, M4 |
| 2 | Gate | Stricter than night school's (night accepts up to 1 % worse) | 4.2 |
| 3 | Deleting footage | Never, except footage that is completely unusable | 6, M5 |
| 4 | When it runs | Only while you have it switched on with its own launcher button: press to start, press again to stop | 1.1, 6, M5 |
| 5 | GPU connector | Fixed. No power cap; ordinary GPU-error handling instead of the extra caution | 1.5, M3 |

---

## 0. What exists today (read 11 Dec 2026)

| Piece | Where | What it already does | Gap for always-on |
| --- | --- | --- | --- |
| Night school | `tools/akayuki_night.py` | Serial steps. `running.json` crash marker. `state.json` input fingerprints skip unchanged steps. `_backup` (newest 5 in `backups/models/`). `_install` does an atomic rename. `repair()` restores a cut-off model file. `is_gpu_error` stops the run. Free-disk check per step. `<model>.heldout.json` gives a fair old-vs-new gate | Runs only at a set time (and isn't scheduled on this PC: night review, 8 Dec). Everything runs in one process: a broken CUDA context lives on until the process exits. Nothing runs in parallel. The gate accepts a model up to 1% *worse* (`TOLERANCE = 0.01`) |
| Model save | `akayuki_paths.save_model` | temp file → fsync → `os.replace`, with a backup first (audit T-H2) | No version folder and no `metrics.json`: the file in `models/` is replaced in place |
| Model packs | `akayuki_paths.save_path`, `tools/akayuki_models.py` | A locked pack's files are never overwritten (writes go to `mine/`). Packs can carry `metrics.json` | `models/active.json` is your pack choice. A champion pointer must not hijack it |
| Hand-label protection | `akayuki_autolabel.run` (audit R1) | Never rewrites a `done` entry or any entry whose source isn't `"auto"` | Only autolabel has this rule. `selftrain` checks `done` itself. The labeller, `selftrain` and autolabel all rewrite the whole `labels.json`, so concurrent saves can lose each other's work |
| Label sources now | `data/blade_frames/labels.json` | 994 `you` (done), 815 `pseudo`, 3 `auto`, 102 with no source (not done) | — |
| Self-labelling | `akayuki_bladenet.selftrain` | Confidence ≥ 0.6 on video, ≥ 0.85 on single `live_` frames. "Steady": found again in the frames 0.4 s before *and* after. At most one frame per second. In-game check (death screen, grey screen, HUD bar). Pseudo labels train at half weight, near the blade only (`PSEUDO_RADIUS`), at most `PSEUDO_MAX = 1500` | **Globs `data/video/*.mp4`, which includes the downloaded pro videos: 107 of the 815 pseudo labels are `self_ext_*`** (see section 7). One model labels for itself, and no second opinion is used. 14 of 238 `self_` frames sit within 3 s of a held-out frame (audit T-L2) |
| Held-out | `data/heldout/session_20261126_011156.*`, `akayuki_bladenet.split`, `akayuki_range._split` | Training globs skip `data/heldout`. BladeNet's split takes whole runs of 6 neighbouring frames. RangeNet drops video frames within 3 s of a held-out frame (audit T-M2) | BladeNet's val set is *recomputed* from the current labels, so it moves as labels grow. Its stored F1 picks the threshold on the same val frames, so it is optimistic (T-M3). The one held-out session is game version 1.4.2, not 1.4.6 (0g) |
| HUD as free labels | `tools/hud.py read_video`, `tools/akayuki_clash.py` | Blood-bar events (`bleed_start`, `killed_outright`, `bled_out`), feed events (sever, wound, stab, kill, assist), poise, opponent poise, dashes, staggered. Clash = "Staggered" onset with poise < 0.9 in the tick before. Measured against eye checks: 8 of 12 real contacts, 0 of 32 fakes | Used for the sword model's clash column only. Not used to check or veto pseudo blade labels |
| Second sword finder | `tools/akayuki_swordyolo.py`, `models/sword_yolo_v1/` | YOLO26n-pose. Enemy F1 0.66 vs BladeNet 0.41 (0.50 with close-ups) on BladeNet's held-out frames (9 Dec) | Never used as a second opinion on self-labels |
| Hard frames | recorder v2 `hard_frames/` (`HARD_BAND = (0.5, 0.55)`) | Frames BladeNet was unsure about, at most one per `HARD_EVERY` s | No queue ranks them for you |
| Replay bench | `bench/replay_bench.py` (design 12.1) | p50/p95 per stage, events and rows hashed | Run by hand. Run-to-run noise is large: read-stage p95 ranged 11.65–13.51 ms over four passes in the audit |
| Versioned models | `models/duel_v2`, `duel_v3`, `duel_v3c`, `sword_yolo_v1`, `anticip_v0_synth*` | `metrics.json` with held-out scores (e.g. duel_v3 impact AUC 0.749 on `session_20261126_011156`) | Made by hand, one at a time. No history and no automatic rollback |

Hardware measured today: RTX 4070 SUPER (12 GB, 245 W power limit), 24 logical CPUs, C: 127 GB free
(74 % full; 43 GB free on 8 Dec). RAM and GPU temperatures under load were not measured.

---

## 1. Supervisor and job queue

### 1.1 Shape

```
Launcher button "Always-on learning" (press = on, press again = off)
  └─ akayuki_always.py   supervisor: one process, never imports torch, never sends input
        ├─ watcher       polls data/sessions, data/video, labels.json every 60 s
        ├─ queue         one JSON file per job in reports/always/jobs/, written only by the supervisor
        ├─ GPU slot      0 or 1 job, holds the GPU lease, runs as its own subprocess
        └─ CPU pool      up to N jobs (section 2), each its own subprocess
```

- **The supervisor is the only writer of job state.** Workers report through their exit code and one
  `result.json`, written atomically as their last act, in their staging folder `debug/always/<job id>/`.
  With a single writer there is no locking between workers.
- **Every job is a subprocess** with the right interpreter:
  - training on `.venv-lab`;
  - replay bench and anything that times the live pipeline on `.venv-live` (CLAUDE.md);
  - TensorRT YOLO runs only on `.venv-live`; YOLO via Ultralytics torch runs on `.venv-lab`.

  A broken CUDA context dies with its process. Night school can't do that today, because every step runs
  in one process.
- **Jobs reuse the existing step code.** `akayuki_night.py` gets a `--step "<title>"` option that runs
  one step of `plan()`, records its fingerprint in `state.json` as now, and exits. Without `--step` it
  behaves exactly as today.

### 1.2 Triggers

| Trigger | Condition that makes it fire | What it queues |
| --- | --- | --- |
| **New session** | A **closed** session that has no `processed` record in `reports/always/sessions.json`:<br>• recorder v2: `data/sessions/<date>_<n>/meta.json` and `states.npz` exist, with no `.saving` / `.tmp` files left;<br>• legacy: `session_*.npz` unchanged for 10 min and no coach process alive;<br>• video: `data/video/session_*.mp4` together with its `.times.npy`;<br>• raw: `raw_*.mkv` together with `.times.npy` | Session pipeline (1.3) |
| **Labels changed** | `labels.json` fingerprint differs from the last BladeNet/RangeNet training, debounced 30 min (you may be mid-labelling) | Retrain BladeNet, then RangeNet |
| **Switched on** | You press the launcher button (or run `python tools/akayuki_always.py --on`) | A catch-up sweep: everything whose fingerprint changed while it was off, as night school does now |

The triggers fire only while the loop is switched on. There is no timed start: the loop doesn't start by
itself at a set time or at logon. Night school's own `--schedule` stays available if you ever want that.

- **Poll, don't subscribe.** A 60 s scan of three folders costs nothing and survives sleep, reboots
  and network drives. File-change notifications on Windows drop events when buffers overflow.
- **Coalesce jobs per model.** If "retrain BladeNet" is already queued, a new trigger marks it dirty
  instead of queuing a second one.
- **Laptop outbox.** Sessions arriving from laptop mode (`outbox/`) count once they land in `data/`.

### 1.3 Session pipeline (one new session)

```
CPU: hud_read ─► clash_relabel ─────────────────────────────┐
CPU: tag_check (game version / control mode in meta)        │
GPU: reread ─► consensus_selflabel ─► [retrain BladeNet] ─► eval ─► promote (CPU) ─► reread all (GPU, low prio)
                                       [retrain RangeNet] ─► eval ─► promote
                                       [retrain coach + sword model] ─► eval ─► promote
CPU: review_queue_update ─► laptop_bundle (only after a promotion) ─► report line
```

- **Retrains are gated twice:** by the input fingerprint (night's `step_inputs`), and by a minimum of new
  material. A setting: for example, at least 1 new session or 50 new labels since the last retrain of
  that model. One short session doesn't trigger three 20-minute retrains.
- **Untagged sessions** (no game version or control mode) go through `hud_read` and `reread`, but are
  held out of training until they are tagged. The morning report lists them. CLAUDE.md requires the tag.

### 1.4 Crash-resume

- **Job states:** `queued → running → done | failed | yielded | interrupted`. Each job file stores
  `pid`, `started`, the boot time, `attempt` and the fingerprint of its inputs.
- **On supervisor start** (after a crash or reboot), each `running` job whose pid is gone becomes
  `interrupted`:
  - it is re-queued once;
  - a second interruption makes it `failed`, so a crash never loops.
- **A GPU job that was running when the machine rebooted** (boot time is newer than the job start) is
  logged as "reboot during GPU job" and shown in the report.
- **Jobs are idempotent.** Outputs are staged in `debug/always/<job>/` and committed by atomic rename:
  - models through `save_model` / `_install`;
  - labels through the label store (milestone M1).

  A killed job leaves either the old state or the new one, never half of each.
- **Night school's `running.json` and `repair()` keep working.** The supervisor runs `repair()` on
  every model file at start, as `run()` does now.

### 1.5 GPU lease and GPU safety

**One lease.** `reports/always/gpu.lease` holds the pid, the process start time and the job id. It is
created with exclusive-create (`O_EXCL`). A lease whose pid is dead or older than the current boot is
stale and can be taken. Only GPU-slot jobs take it, and there is never more than one holder.

**No lease while you play.** The lease can't be taken, and a running GPU job is **stopped and
re-queued**, when any of these is true:
- a window titled exactly "Roblox" exists (same rule as `akayuki_vision.roblox_rect`);
- `RobloxPlayerBeta.exe` is running;
- a coach, bot or duel process from this project is running (its command line names `akayuki_coach`,
  `akayuki_agent` or `akayuki_duel`);
- the launcher shows a running tool.

Preemption is by **kill, not by cooperation**. Jobs are short (below) and their outputs are staged, so
a kill costs at most one job's work and needs no hooks in the training loops. Live coach p95 matters
more than a training run.

There is no idle rule: while the loop is switched on and the game is closed, GPU jobs run.

**Short GPU jobs.** The power connector is fixed (your decision 5), so there is no power cap, no
cool-down and no temperature wait. Jobs are still kept short, because preemption kills them and a short
job loses little:
- **Wall-clock limit per GPU job:** 30 min (a setting). A training job that needs longer is split into
  resumable chunks: the checkpoint is saved through `save_model` to its staging folder, and the next chunk
  is queued.
- **GPU readings for the report:** `nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv` is
  read once per job, by a plain process with no CUDA context, and logged. It is only logged; nothing waits
  on it.

**Stop at the first CUDA error.** A job that catches an error where `is_gpu_error(e)` is true exits with
code 4. A crashed job whose stderr matches `GPU_ERROR_WORDS` counts too. On the first one:
- the supervisor writes `reports/always/gpu_error.json` (time, job, error text);
- it starts **no more GPU jobs in this run**: they stay queued;
- CPU jobs carry on;
- the launcher button shows "GPU error". Pressing it off and on again starts a fresh run and clears the
  hold. A reboot clears it too.

A reboot during a GPU job is logged and reported. The interrupted job is re-queued once (1.4), not held.
Nothing retries the GPU within the same run: a CUDA error usually leaves the driver state broken until
the processes using it are gone.

**Why kill a running job but hold on an error?** A kill is something we chose: the GPU was fine. A CUDA
error is a fault we didn't choose.

---

## 2. What runs in parallel

**One GPU slot, a small CPU pool.** The GPU job and the CPU jobs never share data mid-run. They meet only
through committed files (labels, `.hud.npz`, model files). Nothing needs a lock except the label store
(M1) and the GPU lease.

| Job | Slot | Why | Today |
| --- | --- | --- | --- |
| `hud_read` (`hud.py read_video` → `.hud.npz`, `.hud_events.json`) | CPU | numpy / OpenCV template work, < 1 ms per frame live | by hand |
| `clash_relabel` (`akayuki_clash.py relabel`, one session) | CPU | reads `.hud.npz` and the session file | by hand |
| `tag_check`, fingerprints, `game_versions()`, disk check, report writing | CPU | bookkeeping | inside night |
| Frame sampling cache (decode each new video once to sampled 960-wide JPEGs every 0.4 s) | CPU | `selftrain`, RangeNet video data and the review queue each decode the same mp4 today | — (new, optional, M6) |
| `review_queue_update` (rank candidates) | CPU | reads scores that the GPU jobs already wrote | — |
| `laptop_bundle` | CPU | ONNX export is CPU-side; zip | inside night |
| Metrics, bootstrap CIs, drift checks | CPU | numpy | — |
| `reread` | GPU | `FrameReader` runs BladeNet / RangeNet | inside night |
| `consensus_selflabel` | GPU | BladeNet + YOLO inference | `selftrain` (BladeNet only) |
| RangeNet `build_video_data` | GPU | depth teacher (Depth Anything) | inside night |
| Retrain BladeNet / RangeNet / coach + sword model | GPU | training | inside night |
| Challenger eval on frozen held-out | GPU | inference, short | inside night (gate) |
| **Replay bench** | **whole machine** | Its p95 is a timing measurement. Any other load spoils it, so it takes the GPU lease **and** pauses the CPU pool | by hand |

- **CPU pool size.** BladeNet's DataLoader already uses `TRAIN_WORKERS = 6` on this PC (24 logical CPUs).
  Default pool: 4 workers at below-normal priority while a GPU training job runs, 6 otherwise.
- **CPU pool while you play.** 1 worker at idle priority, or 0 if milestone M6 shows any effect on
  replay-bench p95 under load (see M6).
- **What stays serial on purpose.** Everything that writes `labels.json` or a model's role file goes
  through one committed step (label store, promote). GPU jobs are serial because there is one GPU and one
  lease: two training runs would compete for its 12 GB and make each one's timing meaningless.
- **Expected gain.** HUD reading, clash relabel and bookkeeping overlap the GPU work instead of queuing
  behind it. The re-read and self-labelling decode the same video; the frame cache removes one of those
  decodes. These gains are **not measured yet**: M6 measures the wall time of a full night, serial vs
  supervised, with outputs compared.

---

## 3. Self-labelling that doesn't drift

**Drift risk.** A model that labels its own training data learns its own mistakes back, and the error
compounds every round. The defences below are layered: no single filter is trusted.

### 3.1 Trust tiers and source tags

| Tier | Source tag | What | Trained on? | Who may write it |
| --- | --- | --- | --- | --- |
| T0 | `you` (done) | Your clicks in `akayuki_label.py` (incl. pre-labels you confirmed with Enter) | yes, weight 1.0 | the labeller only |
| T1 | `anchor:<kind>` | The game's own signals read from the HUD: blood-bar events, feed events, poise, staggered, death screen, score banner. Clash = stagger onset at poise < 0.9 | as targets for the coach and sword model (as now); as **vetoes** for blade pseudo labels | `hud.py`, `akayuki_clash.py` |
| T2 | `consensus` | Blade found by **both** BladeNet and YOLO, steady in time and carried by the tracker (3.3) | yes, at reduced weight (as `PSEUDO_WEIGHT` now), under the cap (3.5) | the loop, through the label store |
| T3 | `pseudo` | Single-model `selftrain` labels (today's 815) | yes today; after M8, only if the cap leaves room and T2 doesn't cover the frame | the loop |
| T4 | `auto` | Colour-rule suggestions (`akayuki_autolabel`) | never (already the rule) | autolabel |

**Each pseudo or consensus entry also stores:**
- `made_by`: the champion id and sha1 of every model that voted;
- `made_at`;
- `gen`: 1 + the highest `gen` among the pseudo labels the voting model trained on (hand-only model = gen 1);
- `video`: the source video stem;
- `t`: frame time.

These fields make drift traceable: you can see which model taught which.

**One write path.** A new `tools/akayuki_labels.py` is the only code that writes labels:
- `write_pseudo()` **refuses** any frame whose entry is `done`, or whose source is `you`, `claude` or
  any other hand source;
- it refuses any frame from a held-out session or time window (3.6);
- it refuses any frame from footage you didn't record (section 7).

**Pseudo labels live in their own file** (`data/blade_frames/labels_pseudo.json`). The loop then never
rewrites `labels.json`, the file you label into. `dataset()` and `pseudo_dataset()` read both.
`labels.json` is read-only to the loop, and the labeller takes a lock file while it saves. The 815
existing pseudo entries stay where they are and are read as T3. Nothing is migrated in place.

### 3.2 HUD and game events as anchors

The HUD is the game telling us what happened. It doesn't drift when a model drifts, so it is the
anchor. It is only as good as the reader, though, so each event kind is used only after its reader is
measured.

- **Per-kind trust.** `hud.py check <video> --events <csv>` measures precision and recall against
  hand-checked events. An event kind is an anchor only if its measured precision on a held-out video is
  at least `ANCHOR_MIN_PREC` (a setting; start at 0.95). The table of measured values lives in
  `reports/always/anchor_kinds.json`. A kind with no measurement is not an anchor. The clash rule
  already has its eye check: 8 of 12 real contacts, 0 of 32 fakes; after-hit staggers are excluded by
  `clean=True`.
- **Anchors as targets.** Coach and sword-model targets (hit taken, landed, clash) come from these
  readers already. Nothing changes there, except that untagged and other-version sessions are kept apart
  (4.4).
- **Anchors as vetoes for blade pseudo labels.** A consensus blade frame is dropped from training, and
  sent to the review queue (section 5), when it contradicts a nearby anchor. Examples:
  - a `wound` / `sever` dealt to you within ±0.25 s, but no enemy blade within reach of you in the
    frame;
  - a death screen or a non-game frame (`game == False`), yet blades "found".

  Vetoes only remove labels, never add them, so a reader error can cost data but can't teach a wrong
  blade.
- **Anchors as frame pickers.** Self-labelling samples more densely in the 1 s before each anchor event:
  exchanges are where blade labels matter and where blades are visible. This replaces the flat
  "every 0.4 s" (a setting; measured in M9).

### 3.3 Agreement between YOLO, BladeNet and the tracker

**Not independent witnesses.** YOLO and BladeNet are different architectures, but both were trained on
the same hand labels. Agreement between them is weaker evidence than two independent witnesses. That is
why agreement is one filter among several and its precision is *measured* (3.4), not assumed.

**A T2 consensus blade needs all of:**
1. **Both finders see it.** BladeNet and YOLO (`sword_yolo_v1`, torch backend on `.venv-lab`) each
   report the blade with confidence ≥ their thresholds, and the two segments match within
   `_blade_err ≤ 0.05` (the tolerance `_steady` already uses).
2. **Steady in time.** Found again in the neighbouring sampled frames before and after (`_steady`, as now).
3. **The tracker carries it.** `akayuki_vision.Tracker`, fed with the merged detections over ±1 s, keeps
   one track through the frame with no break, and the tip speed stays under the swing-speed bound already
   used for swings.
4. **Own blade only:** with a calibrated dot profile, the hilt sits within `OWN_DOT_DIST` of the aim
   dot. Without one, own-blade pseudo labels are off; CLAUDE.md says never assume the dot.

**One sure, the other silent.** When one finder is sure (≥ 0.85) and the other finds nothing there, the
frame is **not** a label. It is a review-queue candidate (section 5): exactly the frames where the two
models disagree.

### 3.4 Confidence and temporal filters, chosen by measurement

**Today's thresholds are fixed settings:** 0.6 on video, 0.85 on single frames, steady ±1 neighbour, ≤ 1
frame per second.

**From M8, they are chosen on the frozen held-out frames.** Run the whole pseudo-labelling rule on the
held-out frames as if they were unlabelled. Compare its output with your hand labels there, and get the
rule's precision and recall. The output is used only to score the rule; it is never stored as labels.
Pick the loosest thresholds whose precision is ≥ `PSEUDO_MIN_PREC` (a setting; start at 0.9).

**Re-measured at every promotion.** A new champion changes the confidence scale.

**Precision on new footage is measured too.** About 10 % of each week's review budget goes to random
*accepted* pseudo labels (section 5). The answers give an unbiased precision estimate on new footage.
If it falls below `PSEUDO_MIN_PREC`, the tier is switched off and the morning report says so.

### 3.5 A cap on the pseudo-label share

**Today** up to 1500 pseudo frames train next to 994 hand frames, at half weight. By frame count, pseudo
frames can be 60 % of a training run.

**Proposed caps** (all settings; M10 picks the values by held-out F1):
- **Frame share:** pseudo frames ≤ `PSEUDO_SHARE` × hand frames. Start at 0.5, so pseudo frames are at
  most a third of the frames.
- **Weight share:** the summed loss weight of pseudo frames is ≤ 25 % of the total.
- **Spread:** stratified by session and game version, at most `PER_SESSION_MAX` frames from one video,
  so one long session can't dominate. This replaces "newest first".

**Pseudo labels expire.** They are made again by the current champion, not stacked up forever. When a
new champion is promoted, pseudo labels made by older models are dropped from training at the next
re-label: they are kept in the file, marked stale. That prevents compounding.

**Generation cap.** Labels from a model of `gen > 3` (a setting) aren't used. The chain must go back to
hand labels within a few steps.

### 3.6 `data/heldout` is never pseudo-labelled

The label store refuses, and t48/t49 test, four things:
- **Held-out paths:** any path under `data/heldout/`, checked with `resolve()` + `is_relative_to`, as
  audit X-M1 learned.
- **Held-out videos:** any frame from a video whose stem matches a held-out session.
- **Frozen frames:** any frame name in a frozen held-out frame list (4.1).
- **Near-copies:** any frame within **3 s** of a held-out frame's wall time. This is the rule RangeNet
  already applies. The 14 of 238 `self_` frames found by audit T-L2 are marked stale, so they stop being
  trained on without being deleted.

**HUD anchors *are* computed on held-out sessions** (`data/labels/clash/session_20261126_011156.npz`
exists already). They are the game's own signals, used only as evaluation targets there, never as
training data, so they don't break the held-out rule.

---

## 4. Champion / challenger promotion

### 4.1 A frozen held-out set

- **`data/heldout/manifest.json`** lists every held-out file with its sha1:
  - the held-out session's npz, mp4, times and `.hud.npz`;
  - its clash labels;
  - the frozen BladeNet/RangeNet frame list `data/heldout/frames_blade.json`.

  The list is BladeNet's current `split()` val names plus the names in any existing `<model>.heldout.json`,
  frozen once and never recomputed.
- **New labelled frames** are assigned to held-out or training by a hash of their *session*, not by
  position. A frame's assignment then never changes as labels grow. This fixes the night review's item 6
  and the moving split.
- **Evaluation refuses to run** if a manifest hash doesn't match. A changed held-out set would make
  scores incomparable.
- **Growing the held-out set** (more frames, or a new session) is a deliberate action:
  - `--add-heldout`, which you confirm;
  - it bumps `suite_version`;
  - scores are compared only within one suite version.
- **Design 0g asks for the first 1.4.6 recorder-v2 session as the timing held-out.** The loop proposes
  it in the morning report and doesn't move data itself.
- **The threshold is fixed before testing.** BladeNet's detection threshold is chosen on a calibration
  slice of the *training* data, never on held-out frames (audit T-M3). The held-out score is then
  honest.

### 4.2 The promotion rule

A challenger replaces the champion only if all of these hold:

1. **Accuracy clearly improves on the frozen held-out set** (CLAUDE.md: "accuracy improves on the
   held-out session"). Night school's "up to 1 % worse is fine" (`TOLERANCE`) does **not** carry over
   (your decision 2). Two parts, both required:
   - **Real, not noise:** a paired bootstrap of `new − old` on the primary metric, resampling whole
     blocks:
     - runs of 6 neighbouring frames for BladeNet/RangeNet, as `split` uses;
     - exchanges or minutes for the coach and sword model.

     1000 resamples. The lower 95 % bound must be **> 0**.
   - **Big enough to matter:** the point gain must be at least `MIN_GAIN`. Starting settings: +0.01 F1
     for BladeNet, +0.01 rank correlation for RangeNet, +0.005 AUC on the sword model's impact head,
     and −0.5 % held-out loss for the coach. A string of tiny "wins" can't creep in and each cost a
     re-read of every session.
2. **Two seeds agree.** The challenger is trained twice with different seeds, and **both** must pass
   rule 1 against the champion. The one with the better held-out score is installed. This removes lucky
   single runs; it doubles training time, which the loop has.
3. **Enough evidence.** At least 100 held-out frames for BladeNet (night school asks for 30), 100
   held-out sword showings for RangeNet (night: 30), and at least 50 positive windows for each scored
   sword-model head. Otherwise "kept: not enough held-out data". These are settings. BladeNet's val set
   has 151 frames today, so the CI will be wide and promotions rare until the held-out set grows. That
   is the correct behaviour.
4. **No slice gets worse.** On each guard metric and each slice (4.4), the upper 95 % bound of
   `old − new` stays under a guard margin. Example guard: own-blade accuracy ≥ `MIN_OWN` (0.75),
   which already exists.
5. **The replay bench doesn't get slower.** For a retrain with the same architecture, the speed can't
   change by design, but the check still runs:
   - four alternating passes (old, new, old, new) on the held-out video, as the audit did;
   - new read-stage p95 ≤ the larger of the two old passes.

   For any change that touches architecture, runner or input size, CLAUDE.md's full rule applies: p95
   must improve in both passes, and outputs must match (`events_sha1`; changed row columns are listed as
   the audit did).
6. **The file is whole.** `file_ok()` passes after the install.

**Promote = install the version's file at the role path** with `save_model` / `_install`: atomic, with
the old one backed up, at `P.save_path(...)` so locked packs are respected. Then record the version in
`models/champions.json`. `models/active.json` (your pack choice) is never written. Every program that
loads `models/blade_net.pt` today keeps working unchanged.

### 4.3 Versioned models and history

**Every candidate is written to `models/<name>_v<k>/`**, for example `models/blade_net_v7/`. A version
folder is immutable once written, and `k` only grows. It holds:
- the model file;
- `metrics.json`: held-out scores with CIs, `n`, `suite_version`, per-slice scores, bench p50/p95, the
  promotion decision and why;
- `heldout.json`: the frame names it was scored on;
- `train_manifest.json`:
  - sha1 of `labels.json` and `labels_pseudo.json`;
  - pseudo share and generations used;
  - sessions and game versions used;
  - seed and epochs;
  - git commit and dirty flag;
  - Python version.

**This extends today's packs.** `duel_v2` / `duel_v3` already have a model file plus `metrics.json`.
Promotion only changes which version is installed, so rollback is a copy.

**Disk.** Rejected challengers keep `metrics.json` forever. Their weights are kept for the newest
`KEEP_REJECTED` (5) per model. Champions are never deleted. Pruning rejected weights is the only deletion
the loop does in `models/`, and it is a setting you can turn off.

**`reports/always/metrics_history.jsonl`** is append-only, one line per evaluation:
`{time, model, version, role, suite_version, metric, value, ci_low, ci_high, n, slice, decision}`.

**Automatic rollback:**
- **Broken file:** a role file that fails `file_ok` is restored from the champion's version folder
  (night's `repair()`, extended).
- **Prospective check:** each new session is footage neither the champion nor its predecessor trained
  on. For the coach and sword model, its HUD anchors give real targets. If the new champion scores worse
  than the previous one on two new sessions in a row, beyond the bootstrap CI, it is rolled back. The
  version is marked `rolled_back` and the morning report says why.
- **BladeNet has no hand labels on new footage**, so its prospective signals are *proxies*:
  - YOLO agreement rate;
  - tracker continuity;
  - own-blade seen rate;
  - the veto rate (3.2).

  These raise an alarm, never a silent rollback. A proxy can move because the footage changed.

**Drift detection, from the history:**
- **Determinism.** The champion's score on the frozen held-out set must be identical every time it is
  computed. A change means the data, eval code or environment changed, and promotion stops until you
  look.
- **Input drift.** For each new session, compare its distribution with the last 5 sessions (the coach
  report's trend window):
  - share of `game == False` frames, text-size check, mirrored check;
  - blade-seen rates, ping, dash and poise read rates.

  A shift beyond a rolling bound is flagged.
- **Game update.** A session tagged with a game version not seen before freezes promotion of
  *timing* models (coach, sword model, anticipation) until a held-out session of that version exists
  (0g). Blade and range models keep going: their labels are about looks, not timing.

### 4.4 Split by game version and control mode

- **Every metric is reported per slice** `(game_version, control_mode)`, plus "all". Untagged sessions
  are their own slice and are never used for promotion decisions.
- **Training for timing targets doesn't pool versions** (0g). The coach and sword model either:
  - train on the current version's sessions only, or
  - train on all of them with a version feature.

  Which one is decided by a held-out comparison in M7, not assumed. Today they pool 1.4.2 and 1.4.4 and
  untagged, as night's `game_versions()` warns.
- **The promotion slice is the current game version** (1.4.6 now) and your current control mode. A model
  that improves old-version footage but not the current one isn't promoted.

---

## 5. Disagreement review queue

**Goal:** the few minutes a week you spend labelling land on frames that change the model most.

**Candidates** (the loop collects these all week, from footage you recorded only, never from held-out):

| Source | Signal |
| --- | --- |
| Finder disagreement | YOLO sure, BladeNet silent (or the reverse), or both find but the segments differ by more than the match tolerance |
| Anchor conflicts | consensus labels vetoed by a HUD event (3.2) |
| Recorder hard frames | `hard_frames/` (BladeNet confidence in `HARD_BAND`) |
| Uncertainty | `akayuki_bladenet.uncertainty()` (the amount of "maybe a blade") |
| Tracker breaks | a track that drops for 1–3 readings and comes back: one of those frames was probably missed |
| Random audit | ~10 % of the budget: random *accepted* consensus labels. Yes/no only; measures pseudo precision (3.4) |

**Ranking.** Score = disagreement strength × novelty × slice weight.
- **Novelty:** distance from already-labelled frames, using a cheap image thumbnail (`_thumb`, 64 wide)
  or BladeNet's encoder features.
- **Slice weight:** current game version and control mode first.
- **Spread:** at most one frame per 3 s and at most `QUEUE_PER_SESSION` per session.

**Budget.** Set in frames per week (start: 40). From M11 the labeller logs how long each frame takes,
so the morning report shows the real minutes; the budget isn't guessed in minutes.

**Where you answer:** `akayuki_label.py --queue`. It opens `reports/always/review_queue.json` in rank
order, with the champion's guess pre-filled (as the existing `suggest` field):
- **Enter** confirms, and the frame becomes `you`;
- **fix** and Enter also become `you`;
- **skip** marks the frame unclear and moves on;
- **audit items** are just y/n.

**Does it help?** Two measures, both kept in the history:
- the share of queue frames whose guess you changed vs the share for random audit frames (if the queue
  finds errors, its change rate is higher);
- held-out F1 gain per 100 labels from the queue vs per 100 labels before the queue existed.

---

## 6. Unattended reliability

- **On/off: one launcher button** (your decision 4). The launcher gets an "Always-on learning" button.
  - **Press to switch on.** It starts `python tools/akayuki_always.py --on` on `.venv-lab`'s Python and
    writes `reports/always/switch.json` (`{"on": true, "since": ...}`). The button shows the state:
    "Learning: on (GPU job: BladeNet retrain, 12 min)", "on, waiting: Roblox is open", "on, GPU error", or
    "off".
  - **Press again to switch off.** It writes `"on": false`, and the supervisor stops at once: running jobs
    are killed (staged outputs make this safe) and the GPU lease is released. The next switch-on reports
    which jobs were stopped and re-queues them.
  - **Closing the launcher doesn't switch it off.** The loop is its own process, so you can close the
    launcher and leave the PC. Reopening the launcher shows the live state from `heartbeat.json`.
  - **After a reboot it stays off** until you press the button. A reboot isn't a decision to keep
    learning. The launcher then shows "was on when the PC restarted: press to resume".
  - The same switch from a terminal: `python tools/akayuki_always.py --on` / `--off` / `--status`.
  - **No Task Scheduler task and no Windows service.** Nothing starts it but you. (A service also couldn't
    see the Roblox window to yield the GPU.)
- **One instance.** `reports/always/supervisor.lock` holds the pid and process start time. A second copy
  exits, and a second press while it is starting does nothing.
- **Watchdog, two levels:**
  - The supervisor writes `heartbeat.json` every 30 s. Every job prints progress lines. A job silent for
    10 min, or over its kind's time limit, is killed and re-queued. A *GPU* job that won't die after a
    kill is a hung driver: GPU jobs are held (1.5), and the report says to reboot.
  - `--on` is a thin parent process that runs the supervisor as its child. If the child crashes, the
    parent restarts it, up to 3 times in an hour. After that the switch shows "off: crashed 3 times" and
    the report has the tracebacks. The parent imports nothing but the standard library.
- **Sleep.** While a job runs, the supervisor holds `SetThreadExecutionState(ES_CONTINUOUS |
  ES_SYSTEM_REQUIRED)`, so the PC doesn't sleep mid-job. It never keeps the display on, and it releases
  the hold when idle.
- **Disk quota.**
  - **Before every job:** check free space against `--min-free-gb`. Default 10 GB, as night school.
  - **Budget for the loop's own folders:** 30 GB in total, a setting. That covers `debug/always/`, the
    frame cache, `self_*` frames, rejected challengers and `backups/models/`.
  - **When over the budget, prune in this order:**
    1. frame cache;
    2. staging folders of finished jobs;
    3. rejected-challenger weights beyond `KEEP_REJECTED`;
    4. `backups/models/` beyond `KEEP_BACKUPS`.
  - **Your footage is never deleted for space** (your decision 3). Night school's `--keep-videos`
    pruning is not used by the loop. If the disk is still short, jobs stop and the report says what is
    using space.
  - **Only completely unusable footage is removed**, and in two steps. Footage counts as completely
    unusable only if one of these holds:
    - no frame can be decoded at all (`akayuki_videoread.open_video` reads 0 frames);
    - not one sampled frame (every 2 s over the whole video) passes the in-game check that `selftrain`
      uses (no death screen, not grey, the game's HUD bar present): it isn't Akayuki footage.

    Such a video (with its `.times.npy`) is first **moved** to `data/unusable/` and listed in every report.
    It is deleted 14 days later, unless you move it back. The session's `.npz` and `meta.json` are never
    deleted: they are tiny and hold the coach's readings. A video that is only partly bad (cut off, some
    menus) is kept and read up to the cut, as `reread` does now.
- **Morning report.** `reports/always/morning_<date>.md` is written at 07:30 while the loop is on, and a
  run report is written every time you switch it off. Both contain:
  - jobs run, skipped, failed and yielded, with minutes;
  - promotions and rejections with their numbers, CIs and `n`;
  - rollbacks;
  - GPU status: errors, peak temperature, any reboot during a GPU job;
  - disk at start and end;
  - sessions processed, untagged sessions, drift alarms;
  - pseudo precision (audit answers);
  - review-queue size and this week's budget left;
  - footage moved to `data/unusable/`, and the date each will be deleted.

  The launcher shows a one-line status from it. It is a post-session report, so it is fine anywhere
  (CLAUDE.md).
- **Stopping, without global hotkeys.** F7–F10 belong to the coach and the bot. A loop listening to
  F10 would also stop when you stop the coach, so the loop uses no hotkeys. Ways to stop it:
  - the launcher button (press again);
  - `python tools/akayuki_always.py --off`;
  - the file `reports/always/STOP` (for a script or a remote shell).

  All three do the same as the button. Starting Roblox, the coach or the bot is an automatic GPU yield
  (1.5), not a stop.
- **Logs.** Each job gets `reports/always/logs/<job id>.log`, keeping 30 days. The supervisor log rotates
  at 10 MB.

---

## 7. Hard limits

1. **It never sends input to the game.**
   - The supervisor and every job module import no input code: no `pynput`, no `SendInput`,
     `mouse_event` or `keybd_event` wrappers, no `akayuki_agent`.
   - A static test (t50) walks the import graph of `akayuki_always.py` and each job entry point, and fails
     on any of them.
   - The loop never starts Roblox, the coach, the bot or a game window. It only reads files that already
     exist.
   - Coach mode's rule (no input at all) holds trivially.
2. **It learns only from footage you recorded.** The label store and the job builder use an allowlist:
   - `data/sessions/` (legacy and recorder v2);
   - `data/video/session_*`, `data/video/raw_*`;
   - `data/blade_frames/live_*`;
   - the `outbox/` imports.

   **Everything else is refused**, in particular `data/video/ext_*` (other people's videos):
   - **Current gap:** `selftrain()` globs `data/video/*.mp4`, and 107 of today's 815 pseudo labels are
     `self_ext_*` frames from the pro videos.
   - **M1 fix:** the allowlist stops new ones, and these 107 are marked stale, so they are not trained on.
     They are not deleted.
   - **Your 81 hand labels on `ext_*` frames are tested** (your decision 1). They are your own deliberate
     labels, and design 12 allows public videos, so they are not refused like the automatic ones. M4
     trains BladeNet with and without them and keeps them only if they improve the model on held-out
     frames from your own footage (the M4 measurement has the details). Until then they stay as they are.
3. **Bot sessions don't train the coach.** Sessions tagged `source: "sparring bot"` are the bot's own
   play. Training the coach on them would teach it the bot's habits. They are used only to *evaluate* the
   bot.
4. **The bot plays only when you start it**: in private servers or the dojo, with you there, F9 pause and
   F10 stop. The loop never runs it and never schedules play.
5. **Live help stays practice-only.** The loop produces reports and models; it switches nothing on in the
   live coach.

---

## 8. Milestones

**Order of work.** Each milestone is one session. Each leaves everything working and changes nothing
unless its switch is on. Run them in this order:

- **M0–M5** give an always-on version of what night school does today, triggered by new sessions, with
  safe promotion and unattended operation. Before M5 there is no button yet: the supervisor runs only
  as a one-off sweep from a terminal (`--once`).
- **M6–M11** add parallelism, better self-labelling and the review queue.

Test numbers continue after the audit's t41–t47.

**GPU runs.** Milestones that need a GPU run or the game say so. If the session can't run it, it gives
you the exact commands (CLAUDE.md).

### M0. Freeze the held-out set
- **Files:**
  - `tools/akayuki_heldout.py` (new: manifest, hash check, frozen frame list, session-hash assignment);
  - `data/heldout/manifest.json` and `data/heldout/frames_blade.json` (new);
  - `tools/akayuki_bladenet.py`: `split()` gets `SPLIT_MODE = "moving" | "frozen"`, default `"moving"`
    until M4 switches it;
  - `tools/akayuki_range.py`: `_split` reads the frozen list when frozen.
- **Test:** `tests/verify/t48_heldout_frozen.py`. It checks four things:
  - adding 200 fake labelled frames moves no frozen val frame into training;
  - a changed held-out file makes evaluation refuse;
  - no training glob reaches `data/heldout`;
  - the 3 s near-copy rule.
- **Measured by:**
  - the frozen list equals today's val list (same names);
  - `evaluate_like_coach` on the current `blade_net.pt` gives the same F1 as on today's val set (GPU,
    short);
  - with `SPLIT_MODE = "moving"`, `dataset()` and `split()` return exactly what they did before (outputs
    match).
- **Done when:** t48 passes on 3.13 and 3.15, and the manifest exists with hashes.

### M1. Label store, source tags and the footage allowlist
- **Files:**
  - `tools/akayuki_labels.py` (new: `read_all`, `write_pseudo`, lock file, allowlist, held-out refusal);
  - `data/blade_frames/labels_pseudo.json` (new);
  - `tools/akayuki_bladenet.py`: `selftrain` writes through the store; `pseudo_dataset` reads both files
    and skips stale entries;
  - `tools/akayuki_autolabel.py` (writes through the store);
  - `tools/akayuki_label.py` (takes the lock when saving).
- **Test:** `tests/verify/t49_label_store.py`, on a fixture copy of `labels.json`:
  - after a `selftrain` run, the 994 `you` entries are byte-identical;
  - `ext_*` and held-out frames are refused;
  - a labeller save during `write_pseudo` loses nothing;
  - the 107 `self_ext_*` and the T-L2 near-copies are marked stale.
- **Measured by:**
  - `dataset()` returns the same items as before on today's labels;
  - `pseudo_dataset()` differs only by the stale entries, and the count is reported.
- **Done when:** t49 passes on both venvs, and t9, t9b, t9c (autolabel) and t44 still pass.

### M2. Supervisor skeleton, queue and crash-resume (no GPU jobs yet)
- **Files:**
  - `tools/akayuki_always.py` (new: watcher, queue, CPU job runner, `--once` = one sweep then exit,
    `--status`);
  - `tools/akayuki_paths.py` (`ALWAYS = REPORTS / "always"` and its subfolders);
  - `tools/akayuki_night.py` (`--step "<title>"`; no change without it).
- **Test:** `tests/verify/t50_supervisor.py`:
  - a fake closed session queues the pipeline in order;
  - an unfinished session (`.tmp` present, or the npz modified less than 10 min ago) doesn't queue;
  - killing the supervisor mid-job and restarting marks the job `interrupted` and re-queues it once;
  - a second interruption gives `failed`;
  - unchanged fingerprints skip jobs;
  - **no-input guard:** the import graph has no input modules, and `torch` is not in the supervisor's
    `sys.modules`.
- **Measured by:**
  - session-closed to job-queued latency (≤ the 60 s poll interval plus the settle time);
  - t32_night_safety still passes, and night without `--step` gives the same report steps.
- **Done when:** t50 passes on both venvs.

### M3. GPU lease, preemption and the GPU-error hold
- **Files:**
  - `tools/akayuki_always.py` (lease, play detection, kill-and-requeue, the GPU-error hold, `nvidia-smi`
    logging, time limits);
  - `tools/akayuki_night.py` (`--step` exits with code 4 on `is_gpu_error`).
- **Test:** `tests/verify/t51_gpu_lease.py`, with fake GPU jobs and the CUDA device hidden (memory:
  `CUDA_VISIBLE_DEVICES=-1`):
  - two GPU jobs never overlap;
  - a stubbed "Roblox window present" blocks the lease and kills a running GPU job, which is re-queued
    as `yielded`;
  - a job exiting with code 4, or with "CUDA error" in its stderr, writes `gpu_error.json`;
  - after that no GPU job starts in this run, CPU jobs continue, and a fresh run (off, then on) clears
    the hold;
  - a stale lease from a previous boot is reclaimed;
  - a job over its limit is killed.
- **Measured by:** one real supervised run of night's steps, each as a GPU job, on this PC:
  - minutes per step vs the last `reports/night/night_*.md`;
  - identical step results (installed or kept, and the same gate numbers);
  - GPU temperature and power per job logged.

  Needs the GPU. If the session can't run it: `python tools/akayuki_always.py --once --force` on
  `.venv-lab` (one sweep, then exit), then compare the two reports.
- **Done when:** t51 passes, and the real run (yours or the session's) finishes with the same step
  results as night school.

### M4. Champion/challenger, versioned models, history, rollback
- **Files:**
  - `tools/akayuki_promote.py` (new: bootstrap gate, slice guards, bench gate with alternating passes,
    install via `save_model` / `_install`, `models/champions.json`, `metrics_history.jsonl`, rollback);
  - `tools/akayuki_night.py` (`--gate v2` uses promote; the default stays the current gate);
  - `tools/akayuki_bladenet.py` (`train()` saves to `models/blade_net_v<k>/`, with the threshold chosen
    on a training calibration slice when frozen; `SPLIT_MODE` default → `"frozen"` behind `--gate v2`);
  - `tools/akayuki_range.py` and `tools/akayuki_duel.py`: candidates go to version folders.
    `akayuki_duel.py` has another session's uncommitted edits: start this milestone after they land.
- **Test:** `tests/verify/t52_promote.py`:
  - a worse challenger is not installed, and its metrics are recorded;
  - a better one is installed with a backup only when its CI is above 0, its gain is at least
    `MIN_GAIN` and both seeds pass; a gain under `MIN_GAIN`, or one seed failing, keeps the champion;
  - rollback restores the previous champion byte-for-byte;
  - version folders are never rewritten;
  - `active.json` is never touched;
  - a locked pack gets writes in `mine/` only;
  - the bench gate with stubbed timings follows the "≤ larger old p95" rule.
- **Measured by:** a replay of past decisions with real numbers.
  - On `duel_v2` vs `duel_v3` / `duel_v3c` held-out scores (5 seeds, in `bench/duel_v3_compare*.json`),
    the rule must keep v2 as you decided.
  - On today's `blade_net.pt` vs a fresh retrain (GPU), report the bootstrap CI and the decision.
  - **Your 81 `ext_*` hand labels (decision 1):** train BladeNet twice, with and without them. Same
    seeds (2 each), same everything else; the 107 `self_ext_*` pseudo labels are out of both (M1).
    Score both on the frozen held-out frames **from your own footage only**: held-out `ext_*` frames, if
    any, are left out, because the question is whether pro footage helps on your games. If "with" passes
    the promotion rule against "without", the labels stay in training. Otherwise they are switched off
    with a training-set filter: not deleted, still in `labels.json`, and re-tested when the labels grow
    by 25 % (a setting). The decision and its numbers go in `metrics_history.jsonl` and the report.
- **Done when:** t52 passes, the duel replay reproduces "v2 stays", and the `ext_*` decision is made and
  recorded.

### M5. The launcher button, watchdog, disk rules, reports
- **Files:**
  - `tools/akayuki_always.py` (`--on` / `--off` / `--status`, the restarting parent, `switch.json`,
    heartbeat, quota pruning, unusable-footage check and the 14-day `data/unusable/` rule, sleep hold,
    morning and run reports);
  - `akayuki.py` and `akayuki_qt.py` (the "Always-on learning" button and its state line). The launchers
    have the audit's uncommitted edits: add, don't rewrite.
- **Test:** `tests/verify/t53_unattended.py`:
  - on → off ends running fake jobs within 5 s, and the next switch-on reports and re-queues them;
  - closing the launcher (killing its process) leaves the loop running;
  - a fake reboot (new boot time) leaves the switch off and shows "was on when the PC restarted";
  - a supervisor child that crashes is restarted, and after 3 crashes in an hour the switch shows off;
  - the quota prunes in the documented order and never touches footage;
  - unusable-footage check on fixtures: a 0-frame video and an all-desktop video are moved to
    `data/unusable/`; a video cut off halfway, or one with menus and gameplay, is kept; the npz is never
    moved; a moved file is deleted only after 14 days and not if you moved it back;
  - a report built from a fixture history has every section of 6.
- **Measured by:** a 48 h run on this PC, switched on with the button, with at least one recorded
  session. Report:
  - jobs per kind;
  - restarts and yields;
  - any GPU-error hold;
  - GPU temperature and power;
  - disk at start and end;
  - time from session end to the first finished job.

  The real run needs you (press the button, play one session); the session gives the steps.
- **Done when:** t53 passes, and the 48 h run's reports exist with no manual restart needed. From here
  you can leave it on.

### M6. CPU workers in parallel with the GPU slot
- **Files:**
  - `tools/akayuki_always.py` (CPU pool, priorities, play-mode pool size);
  - `tools/hud.py` and `tools/akayuki_clash.py` (one-session CLI entry points only, no logic change);
  - optional frame cache: `tools/akayuki_framecache.py` (new).
- **Test:** `tests/verify/t54_parallel.py`:
  - CPU and GPU fake jobs overlap;
  - `.hud.npz` / clash label hashes from pool runs equal serial runs;
  - the pool shrinks when "playing" is stubbed on.
- **Measured by:**
  - wall time of a full run, serial vs supervised, on the same inputs, with identical outputs;
  - `bench/replay_bench.py` on the held-out video, 4 alternating passes, with the play-mode CPU pool
    running vs idle. p50/p95 per stage. The play-mode pool size is kept only if p95 stays within the
    idle passes' range; otherwise it is 0 while playing (CLAUDE.md speed rule).
- **Done when:** t54 passes and both measurements are in the report.

### M7. Slices by game version and control mode, drift alarms
- **Files:**
  - `tools/akayuki_promote.py` (per-slice metrics and guards, the game-update freeze, drift checks);
  - `tools/akayuki_night.py` (`game_versions()` feeds the slices);
  - `data/sessions/legacy_meta.json` (tags only, no data change);
  - `tools/akayuki_coach.py`: version-aware session selection behind a switch. The coach has sibling
    edits: wait until they land.
- **Test:** `tests/verify/t55_slices_drift.py`:
  - untagged sessions are excluded from training and decisions;
  - a new version tag freezes timing-model promotion;
  - a synthetic input shift raises the drift alarm;
  - a changed frozen score raises the determinism alarm.
- **Measured by:**
  - a per-slice table for the current champions on the held-out data;
  - coach and sword model trained current-version-only vs pooled vs pooled with a version feature,
    compared on held-out with bootstrap CIs (GPU).

  Pick the winner; if none is clearly better, keep the pooled model.
- **Done when:** t55 passes and the comparison table is written.

### M8. Consensus self-labelling (YOLO + BladeNet + tracker), with measured precision
- **Files:**
  - `tools/akayuki_consensus.py` (new);
  - `tools/akayuki_bladenet.py` (`selftrain(mode="consensus")`; the old mode stays the default until
    measured);
  - `tools/akayuki_swordyolo.py` (used as is: torch backend on `.venv-lab`);
  - `tools/akayuki_labels.py` (T2 tag, `made_by`, `gen`).
- **Test:** `tests/verify/t56_consensus.py` on synthetic detections:
  - the agreement, steadiness, tracker and dot rules each reject what they should;
  - disagreements become review candidates, not labels;
  - held-out and `ext_*` frames are refused.
- **Measured by:** the rule run on the frozen held-out hand-labelled frames (eval only, never stored).
  - Report the precision and recall of consensus vs today's single-model rule, at the thresholds chosen
    by 3.4.
  - Then retrain BladeNet three ways (no pseudo, today's pseudo, consensus) and compare held-out F1 with
    bootstrap CIs (GPU).
  - Consensus becomes the default only if its retrain wins under M4's rule.
- **Done when:** t56 passes and the three-way table exists.

### M9. HUD anchors: trust table, vetoes, event-led sampling
- **Files:**
  - `tools/akayuki_anchors.py` (new: event → constraint, trust table);
  - `reports/always/anchor_kinds.json` (new);
  - `tools/akayuki_consensus.py` (vetoes);
  - `tools/hud.py` (read-only use of `read_video` and `check`).
- **Test:** `tests/verify/t57_anchors.py`:
  - kinds below `ANCHOR_MIN_PREC`, or never measured, are unused;
  - a "wound taken with no enemy blade near" fixture vetoes the label into the review queue;
  - a veto never adds a label.
- **Measured by:**
  - `python tools/hud.py check <held-out video> --events <csv>` per event kind. If no hand-checked CSV
    exists for the held-out video, the session gives you the steps to make one (about 30 events).
  - Consensus precision with vs without vetoes on held-out frames.
  - Event-led vs flat 0.4 s sampling: labels per hour of footage and their held-out precision.
- **Done when:** t57 passes and the trust table holds measured values.

### M10. Pseudo share cap, stratification, expiry, generation cap
- **Files:**
  - `tools/akayuki_bladenet.py` (`pseudo_dataset` cap, weight share, per-session limit, stratified by
    version, stale and generation filters, behind settings);
  - `tools/akayuki_labels.py` (marks stale on promotion);
  - `tools/akayuki_promote.py` (calls it).
- **Test:** `tests/verify/t58_pseudo_cap.py`:
  - frame and weight shares stay under their caps;
  - no session exceeds `PER_SESSION_MAX`;
  - labels from a superseded champion are stale after promotion;
  - `gen > 3` is excluded.
- **Measured by:** BladeNet retrains at `PSEUDO_SHARE` 0, 0.25, 0.5 and 1.0, with 2 seeds each, on
  held-out F1 with CIs (GPU). Pick the cap with the best lower bound.
- **Done when:** t58 passes and the cap is set from the table.

### M11. Disagreement review queue
- **Files:**
  - `tools/akayuki_review.py` (new: candidates, ranking, dedupe, budget, audit slot);
  - `reports/always/review_queue.json` (new);
  - `tools/akayuki_label.py` (`--queue` mode, y/n audit mode, time per frame logged);
  - reads recorder v2 `hard_frames/`.
- **Test:** `tests/verify/t59_review_queue.py`:
  - ranking order on fixtures;
  - at most one frame per 3 s and the per-session cap;
  - the budget is respected, with ~10 % audit items;
  - never held-out, never `ext_*`;
  - an Enter in queue mode writes a `you` label through the store.
- **Measured by:** after two weeks of use, the morning report's numbers:
  - queue change rate vs audit change rate;
  - held-out F1 per 100 queue labels vs per 100 labels before;
  - minutes spent (from the labeller log).
- **Done when:** t59 passes and the queue builds from real sessions. The two-week numbers are reported
  later, in the morning report.

---

## 9. Your decisions, and where each is built in

The five open questions were answered on 11 Dec 2026 (table at the top). Where each one lands:

1. **`ext_*` hand labels:** tested in M4, with and without, on held-out frames from your own footage;
   kept only if they improve the model (7.2).
2. **Stricter gate:** 4.2. A real gain (CI above 0) of at least `MIN_GAIN`, two seeds that both pass,
   at least 100 held-out frames, no slice worse, no slower on the replay bench.
3. **Footage:** never deleted for space. Completely unusable footage only, moved first and deleted 14
   days later (section 6, M5).
4. **On/off:** the launcher button only. It stays off after a reboot until you press it (section 6, M5).
5. **GPU connector fixed:** no power cap, cool-down or temperature wait. Jobs are still short, and a
   CUDA error still holds GPU jobs until the next run (1.5, M3).

---

## Progress

| Milestone | Status | Branch / PR | Notes |
| --- | --- | --- | --- |
| M0 | done (12 Dec 2026) | `claude/project-thread-rli839` | notes below |
| M1 | done (12 Dec 2026) | `claude/project-thread-rli839` (PR after 11) | notes below |
| M2 | done (12 Dec 2026) | `claude/project-thread-rli839` (PR after 12) | notes below |
| M3 | done (12 Dec 2026; your real GPU run passed) | `claude/project-thread-rli839` (PR 14) | notes below |
| M4 | code done (12 Dec 2026); the ext_* test and the BladeNet check need your GPU | `claude/project-thread-rli839` (PR after 14) | notes below |

**Checked on your Windows PC (12 Dec):** t48 passes on `.venv-live` 3.13.17 and `.venv-lab` 3.15.2.
GPU `evaluate_like_coach`: F1 0.314 (precision 0.282) in both modes; the cloud CPU run gave 0.312 (one
blade differs between CPU and GPU). Frozen mode first refused there because `core.autocrlf=true` checks
`hud_events.json` out with CRLF; text files are now hashed with CRLF read as LF (t48 covers it).
**For M4:** the installed `blade_net.pt` trained on 46 frames from the held-out session, so scores read
through it on that session (duel v2/v3) are slightly optimistic for every model alike. M4's first fair
baseline is a BladeNet trained in frozen mode.

### M0 notes (12 Dec 2026)

- **What it adds:** `tools/akayuki_heldout.py` (`freeze`, `check`, `status`, `record-new`),
  `data/heldout/frames_blade.json` (151 frozen frames, 133 from your own footage, 18 from `ext_*` pro
  videos) and `data/heldout/manifest.json` (6 files). `akayuki_bladenet.SPLIT_MODE` (default `"moving"`,
  the old behaviour) and the frozen branch of `akayuki_range._split`. Nothing changes until M4 switches
  the default.
- **Hashes are sha256, not sha1:** sha256 is Git LFS's object id, so a clone without the 256 MB video
  can still check it against its pointer. The six values equal the LFS oids.
- **Suite 1 = today's `split()` val frames only.** The design said "plus the names in any existing
  `<model>.heldout.json`". Only `models/range_net.heldout.json` exists, and none of its 53 names is in
  today's val set (the val set moved since 8 Dec). The installed `blade_net.pt` (n_val 151, n_train 828)
  trained on those 53, so adding them would score the champion on its own training frames. They are
  left out; the RangeNet champion did train on part of suite 1, which can only make its first M4
  comparison stricter (biased towards keeping it), never promote a worse model.
- **Frames taken during the held-out session** (129 `live_20261126_01*`, 66
  `self_session_20261126_011156_*`, as `legacy_meta.json` already warned): in frozen mode they never
  train (side `heldout_session`). 17 of them are in suite 1. Adding the other hand-labelled ones to the
  scored set is a deliberate held-out growth (bumps `suite_version`), left for later.
- **New frames go to a side by session:** a session that was training when frozen stays training; a
  new session goes to the held-out side ("pending": not trained on, not scored until you grow the
  held-out set) when `sha1(session key) % 6 == 0`. `live_` frames carry no session id, so their key is
  the hour they were taken (`live_YYYYmmdd_HH`); the 3 s near-copy rule covers the hour boundary.
- **Times are stored clock-face (read as UTC)** so the stored walls are the same on every PC.
- **Measured (cloud, CPU):** frozen list = today's val list (151 names, identical). `SPLIT_MODE
  "moving"`: `dataset()`, `split()`, `pseudo_dataset()` and RangeNet's `_split` return exactly what the
  old code returns on today's labels. `evaluate_like_coach` on the installed `blade_net.pt`: F1 0.312
  (recall 0.355, precision 0.278, 62 blades, 151 frames), identical in both modes. In frozen mode
  BladeNet trains on 777 frames instead of 828 (46 held-out-session frames, 5 near copies), pseudo
  labels 642 instead of 776, RangeNet 2933 samples instead of 3134; the held-out side is unchanged.
- **Tests:** t48 passes on 3.13.18 and 3.15.0b4 (the cloud has only the 3.15 beta); t28, t30, t32,
  t33, t36, t9 unchanged.

### M1 notes (12 Dec 2026)

- **What it adds:** `tools/akayuki_labels.py`, the one write path: `write_pseudo` (refuses your frames,
  Claude's pre-labels, other people's videos, frames not on the allowlist, held-out files / sessions /
  frozen frames / 3 s near copies), `save_hand` (labels.json under a lock, keeps entries another program
  added meanwhile), `mark_stale`, `usable_pseudo`, and the `status` / `mark-stale` CLI. Lock file:
  `data/blade_frames/labels.lock` (O_EXCL; one older than 120 s is a crash and is taken over).
- **Self-labelling** writes only `data/blade_frames/labels_pseudo.json` (with `made_by` = model file +
  sha1, `made_at`, `video`, `frame`, `t`) and skips videos not on the allowlist (`ext_*`). The labeller
  shows its guesses as suggestions and still writes only `labels.json`. `B.save_labels` (labeller,
  auto-labeller) now goes through the store. The auto-labeller leaves frames self-labelling made alone.
- **Stale marks (in `labels_pseudo.json`, nothing deleted, `labels.json` unchanged):** 241 old pseudo
  labels: 107 from pro videos, 63 taken during the held-out session, 53 from the held-out session's
  video, 18 within 3 s of a frozen held-out frame. The design expected 107 + 14 (audit T-L2); the
  held-out-session ones are new, found in M0. `gen` is not recorded yet (M8).
- **Measured on today's labels:** `dataset()` identical (979 items). Pseudo labels that may train:
  776 -> 537, and the 239 removed are exactly the stale ones that had a suggestion.
- **Tests:** t49 passes on 3.13.18 and 3.15.0b4; t9, t9b, t9c, t28, t33, t36, t43, t44, t48 pass on both.
  t48's "moving mode: pseudo as before" check now expects the near copy left out (M1 rule).
  Not run here: the labeller window itself (tkinter; `label_tool_check.py` on your PC).

### M2 notes (12 Dec 2026)

- **What it adds:** `tools/akayuki_always.py` (`--once`, `--watch`, `--status`; `--gpu` lets GPU jobs
  run, off by default because M3's game detection isn't there yet). `akayuki_night.py --step "<title>"
  [--result FILE]`: one step, same fingerprint skip and `state.json` record, exit 0 done / 2 skipped /
  1 failed / 4 GPU error; without `--step` night is unchanged (t32 passes). Paths `P.ALWAYS`,
  `ALWAYS_JOBS`, `ALWAYS_LOGS`, `ALWAYS_STAGE`. Machine-local job state is gitignored.
- **Pipeline per closed session:** tag check (CPU), HUD read if there is a video (CPU), then night's 7
  steps as a chain (each waits for the one before), coalesced while still queued. Changed labels
  (30 min quiet) queue BladeNet retraining then RangeNet. The first sweep after start also queues
  night's chain (catch-up; unchanged steps exit 2 and count as done).
- **Not in M2 yet:** clash relabel (`akayuki_clash.py` isn't on main), the "at least 1 session or 50
  labels" retrain minimum (1.3), parallel CPU pool (M6), GPU lease and game detection (M3).
- **Import guard (t50):** the supervisor imports only the standard library and `akayuki_paths`; at
  runtime no torch / numpy / pynput. The jobs' entry points import nothing that sends input. They do
  reach `pynput` through the coach, which only *listens* for F7-F10: the design's "no pynput in any job"
  would need the coach step to import pynput lazily. Left as is; noted in the test output.
- **Measured (cloud):** first `--once` on this clone queued 14 sessions; tag check + HUD read jobs run
  in about 1 s except a real HUD read: `session_20261130_205123.mp4` (9215 frames) took 95 s at
  ~97 frames/s. Videos that are only LFS pointers now fail their HUD read instead of writing an empty
  output. Closed-to-queued latency: a session counts as closed 10 min after its last write and is
  queued at the next sweep (60 s), checked with a stubbed clock in t50.
- **Found:** 4 sessions are untagged in this clone and on your PC: `session_20261204_194600`,
  `session_20261209_180429` (not in `legacy_meta.json`) and `session_20261130_210506` / `_212108` (video
  only). M2 only reports untagged sessions; holding them out of training comes with M7.
- **Your PC review (PR 13):** a job's pid is checked against its process start time before recovery
  ends it (Windows reuses pids: a bare pid could be Roblox now); time limits end the job's children too
  (own process group / `taskkill /T`). Both are in t50. Until M3, `--gpu` has no GPU-error hold.
- **Tests:** t50 passes on 3.13.18 and 3.15.0b4; t32 passes on both.

### M3 notes (12 Dec 2026)

- **What it adds (all in `akayuki_always.py`):** `reports/always/gpu.lease` (O_EXCL; pid + process
  start time + boot; a dead holder or an earlier boot's lease is taken over). Play detection every 5 s
  while a GPU job runs: a window titled exactly "Roblox" (minimised too), `RobloxPlayerBeta.exe`, and
  windows titled "AKAYUKI Coach" / "AKAYUKI HUD", and every 15 s this project's `akayuki_coach` /
  `akayuki_agent` / `akayuki_duel` command lines and whole night-school runs. While
  playing, GPU jobs don't start; a running one is killed with its children and queued again
  (`yielded`). The first GPU error (exit 4, or a crashed GPU job whose *last* log line has a CUDA word)
  writes `gpu_error.json` and holds GPU jobs for the rest of the run; CPU jobs carry on; the next start
  clears it (kept in `gpu_error_history.jsonl`). One `nvidia-smi` reading (temperature, power) per GPU
  job, 60 s in. GPU jobs now run by default; `--no-gpu` keeps them queued. Night's `--step` already
  exits 4 on a GPU error (M2).
- **Time limit:** GPU jobs default to 3 h, not the design's 30 min: a 30 min limit needs training that
  saves resumable chunks, which no milestone's file list covers yet. A setting (`JOB_LIMIT_S`).
- **Not detected:** "the launcher shows a running tool" has no state file to read; the tools it starts
  (coach, bot, duel) are caught by their command lines.
- **After your PR 14 review:** windows titled "AKAYUKI Coach" / "AKAYUKI HUD" count as playing, so the
  coach is caught within 5 s (window check), not 15 s. The bot, duel, `--train-only` and a whole
  night-school run are still caught by command line within 15 s. A whole night run (by hand or its
  03:30 task) now takes the same `gpu.lease` and skips (exit 2) while the loop holds it; inside a loop
  job (`AKAYUKI_JOB` set) it runs under the job's lease. The launcher's GPU cards are covered by the
  command-line check, not the lease. RangeNet's `samples.json` / `video_samples.json` and the depth
  teacher's file are now written atomically (temp file + `os.replace`).
- **Tests:** t51 passes on 3.13.18 and 3.15.0b4 (fake GPU jobs, `CUDA_VISIBLE_DEVICES=-1`); t50, t32
  and t44 still pass on both.
- **Measured by (needs your GPU; not run here):** one supervised run of night's steps. See the PR for
  the exact commands.
- **Your real run (12 Dec, 20:31-21:58):** all 7 steps done, no GPU error, no yield; GPU peak 70 C /
  188 W in BladeNet training. BladeNet installed (F1 0.40 vs 0.31 on the 151 frozen frames). RangeNet
  kept every time: its own 53-name held-out list has no frame in common with the frozen set (M4 below).

### M4 notes (12 Dec 2026)

- **What it adds:** `tools/akayuki_promote.py`: the promotion rule (paired block bootstrap, 1000
  resamples, two seeds, evidence minimum, slice / guard checks, bench gate), version folders
  `models/<name>_v<k>/` (k counts existing folders such as `duel_v2`, so the next duel is `duel_v3`
  here and `duel_v4` on your PC, where `duel_v3` exists),
  `models/champions.json`, `reports/always/metrics_history.jsonl`, rollback, pruning of rejected
  weights (newest 5 kept, `metrics.json` always kept), and the ext_* decision file
  `data/blade_frames/training_filters.json`. Night school: `--gate v2` runs BladeNet and RangeNet
  through it; the default stays v1 (`akayuki_always.NIGHT_GATE` passes it to the loop's jobs).
- **Training changes (frozen mode only; moving mode is unchanged):** `seed=` on BladeNet and RangeNet
  `train()`; BladeNet picks its best epoch **and its threshold** on a calibration slice of the training
  frames (1 run of 6 in 6, held out of training too), never on the frozen frames. RangeNet keeps its
  last epoch (`CALIB = False`): measured on the 68 swords neither model trained on, last epoch gave
  rank corr 0.785 / 0.794 (2 seeds), the calibration slice 0.753 / 0.761. BladeNet's `exclude=` and
  the ext_* filter leave frames out of training only; they stay in `labels.json` and in the held-out
  scoring.
- **Guards:** BladeNet: your-blade accuracy (rule 4's example) and F1 on each slice (own footage / pro
  video). Sword model: hit AUC. Margin 0.05 for all three: with 96 held-out hits, an *equal* hit AUC
  already gives an upper bound of +0.022, so the first setting (0.02) would block every challenger.
- **Duel replay (`bench/promote_replay_duel.py`, cloud CPU, `.json` next to it):** champion
  `models/duel_v2/duel.pt` (impact AUC 0.721, hit 0.684 on 2514 held-out windows). Challengers, 2 seeds
  each: v2 retrained (gain -0.013 / -0.005), v1 (-0.001 / -0.013), v2drop (+0.008 / +0.009 but CI from
  -0.007 / -0.015, and hit AUC 0.635 / 0.613). All kept: **v2 stays**. `duel_v3` / `duel_v3c` exist
  only on your PC (untracked): `--skip-train --files models/duel_v3/duel.pt models/duel_v3c/duel.pt`
  judges them against v2 as they are (one model each, so rule 2 isn't checked; a file this repo's
  DuelNet can't load is reported as such).
- **PR 15 review fix:** `ext-test`'s "with" run passes `exclude=""` (leave nothing out), not `None`
  (follow `training_filters.json`): after an "off" decision, a re-test would otherwise have compared
  without vs without. An unclear result switches the labels off, and the decision text says so.
- **Your GPU run (14 Dec) and its fixes:** `gate blade --dry-run` kept the current BladeNet (seed 0
  F1 0.350, CI -0.061..+0.121, and the your-blade guard; seed 1 0.415 passed). `ext-test` was a no-op:
  your 81 pro-video hand labels are named `self_ext_*`, so `exclude="ext_"` matched none, and one
  "with" run got 602 self-trained frames instead of 537. Fixed: the filter is now "pro video"
  (`akayuki_heldout.is_own_footage`: `ext_*` and `self_ext_*`; 63 of the 81 are on the training side,
  18 held out); all four runs get one fixed self-trained list; the decision is recorded only if each
  "without" run's checkpoint says it left out exactly those 63, each "with" run left out 0, all used
  the same self-trained count, and neither label file changed during the test (otherwise "invalid" in
  the history, `training_filters.json` untouched). `gate`, `baseline` and `ext-test` now hold the GPU
  lease, so the loop can't run self-labelling or training at the same time (a likely cause of the 602).
  Cloud smoke run at 1 epoch: 63 left out in both "without" runs, 537 self-trained frames in all four.
- **RangeNet's new starting point (cloud CPU, measured):** 104 frozen held-out swords in 78 frames in
  this clone. The old `range_net.pt` scores 0.845 there, but it trained on them. Fair check on the
  old model's own 53 held-out names (68 swords; the new models were trained without them too): old
  0.821, frozen retrains 0.785 / 0.794 (gain -0.035, CI -0.136..+0.045; -0.027, CI -0.115..+0.055).
  Not distinguishable from the old one; `baseline range` installs the better seed and keeps the old
  one in `backups/models/`. 16 samples in `samples.json` point at frames not in this clone (one
  `self_ext_*`), so your PC's numbers will differ a little.
- **Not done here:** the BladeNet `gate blade --dry-run` and the ext_* test train BladeNet 2 and 4
  times (136 s per epoch on cloud CPU): commands in the PR. `akayuki_duel.py` candidates aren't moved
  to version folders yet (its sibling edits haven't landed); the coach / sword model keep night's
  current gate.
- **Tests:** t52 passes on 3.13.18 and 3.15.0b4; t31, t32, t36, t44, t48-t51 still pass on both.
