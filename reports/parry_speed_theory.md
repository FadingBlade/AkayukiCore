# Does blade speed decide parries? Checked against your recordings (10 Dec 2026)

**Verdict: not decidable with the current data.** Nothing in your recordings supports the theory, and
nothing refutes it either. There are too few real blade contacts (12 in 94 minutes), the video is too slow
(30 fps), and the game gives no on-screen signal that tells a parry from a plain clash. A controlled test
that can settle it is at the end.

## The theories, as tests

1. **Speed theory (community):** a parry can happen when the two blades move at nearly the same speed,
   but then the parry window is shorter.
   - (1a) Do clashes and parries happen when the speeds are close? Does the outcome (parry, clash or hit)
     depend on the speed difference?
   - (1b) Is the parry window shorter when the speeds are nearly equal?
2. **Angle and knock-back theory (yours):** the angle the blades meet at decides which way they are
   knocked, like recoil. The knock is limited by the 180° swing range, so wider angles drift further
   toward the edge of the view.
   - Does your blade get knocked further after contact when the blades cross at a wider angle?

## What the game sources already say

`docs/game_notes.md` and design sections 0d–0g (Trello and patch notes up to v1.4.6) only say this:
"Clashing is when two blades touch; it can lead to parrying, and costs poise." Nothing about parry timing,
blade speed, angle or knock-back. "How exactly does a clash become a parry (timing, angle)?" is still an
open question in the game notes.

## What I did

- **Data:** your 11 own recordings that have video. That is 169,024 frames, 93.9 min, all 30 fps:
  - 1.4.2: 2 sessions, including the held-out session
  - 1.4.4: 4 sessions and 4 raw clips
  - 1.4.6: 1 session (9 Dec)
  - The other 7 sessions in `data/sessions/` have no video, and there are no recorder-v2 sessions yet.
    The ext_pro videos are other players' footage and were not used.
- **Sword tracks:** I ran the YOLO sword finder (`models/sword_yolo_v1`, TensorRT FP16, the coach's
  thresholds) on every frame. It gives hilt and tip for your blade and up to 4 enemy blades.
- **Outcomes:** the HUD reader (`tools/hud.py`) read every frame for the blood bar, death screen and kill
  feed.
  - The repo's `.hud.npz` for raw_20261202_191503 and raw_20261204_181428 are Git LFS pointers, not
    data, so I read those two clips again.
- **Contact candidates:** your blade and an enemy blade within 0.025 screen widths, the coach's
  `CLASH_DIST`. Frames less than 0.4 s apart count as one event. Two filters, both checked by eye first:
  - Both blades must be at least 0.04 screen widths long. Shorter blades are far away; on the held-out
    session every shorter one was a far enemy's blade being called yours.
  - An "enemy" blade lying on top of yours at both ends is the same blade read twice, so it is dropped.
- **Speeds:** each blade's peak turn rate (rad/s) over the 5 frames (167 ms) before contact. Turn rate
  doesn't depend on distance or camera pan. Tip speed in blade lengths per second and in screen widths
  per second is in `contacts.json` too.
- **Outcome after contact:**
  - "you were hit": the blood bar stays lower 0.3–0.8 s later, you die within 1 s, or the HUD shows a
    "taken" event.
  - "you landed a hit": your kill-feed line within 1.2 s.
  - "nobody hit": neither.
- **Knock-back:** how far your blade turned in the 4 frames after contact, and the angle between the two
  blades at contact.

## Results

**Eye check: all 60 candidates were checked by eye** (8 frames each, blades drawn on top).

| Eye verdict | Count | What it looked like |
| --- | --- | --- |
| Clear clash | 7 | the blades cross on screen, then a white spark burst 1–3 frames later |
| Likely contact | 5 | the blades meet; the sparks or the moment of contact are hard to see |
| Unclear | 16 | the blades overlap on screen, but they may not touch in depth |
| Fake | 32 | a far blade called yours, one blade read twice, or a death or kill screen |

Only the 12 clear or likely contacts are used below.

**Outcome after the 12 real contacts:**

| | Nobody hit | You landed a hit | You were hit |
| --- | --- | --- | --- |
| 7 clear clashes | 3 | 2 | 2 |
| 5 likely contacts | 4 | 1 | 0 |
| By version (1.4.2 / 1.4.4 / 1.4.6) | 3 / 4 / 5 real contacts in total | | |

**(1a) Speed and outcome: not testable.**
- Both blades' speeds could be measured for only 6 of the 12 contacts. The enemy blade is missing in most
  frames before contact: YOLO finds about 52–70% of enemy blades, and fast blades blur at 30 fps.
- Speed ratio (slower ÷ faster blade):
  - nobody hit: 0.04, 0.13, 0.36, 0.76 (n = 4)
  - you landed a hit: 0.72 (n = 1)
  - you were hit: 0.14 (n = 1)
- 4 of those 6 enemy speeds come from only 1–3 frame pairs. No pattern can be read from 6 points.
- "Parry" vs "clash" can't be told apart either. Every confirmed clash showed the same spark burst, and
  the HUD has no parry signal. So "nobody hit" may be a parry, a clash with no follow-up, or both of you
  stepping back.

**(1b) Parry window: not testable from passive recordings.**
- A window is the range of timings in which a parry still works. Each recorded contact shows one attempt
  at one timing, so a window can't be measured.
- Even the swing start couldn't be timed: it was found for only 3 of 12 contacts, and in all 3 it
  matched the contact frame (0 ms). The enemy blade isn't tracked through the swing at 30 fps.

**(2) Angle and knock-back: no relation seen (n = 12), and the test can't separate knock-back from your
own mouse movement.**
- Crossing angles ranged from 0° to 80°. Your blade turned 0.18–2.9 rad in the 4 frames after contact.
- Spearman rho between the two is 0.26 (p 0.42): no relation.
- Your own mouse movement is mixed in. The legacy sessions log the mouse only 4 times a second, and there
  are no recorder-v2 sessions with raw mouse counts yet.
- In 2 contacts your blade tip reached the screen edge within 4 frames (6312, 47900), so the "border"
  part of your theory is plausible. But 2 cases with an unknown mouse input don't show a limit.

![Speeds before contact and crossing angle vs knock-back](parry_speed_theory.png)

*(a) Both blades' peak turn rate before contact, log axes; on the dashed line the speeds are equal.
(b) Crossing angle vs how far your blade turned in the next 4 frames. Same markers as (a).*

## Parry vs clash, using your definitions (added 10 Dec)

Your definitions:
- **Clash:** both swings are active and meet at about the same moment. Both blades bounce off.
- **Parry:** a defensive input just before the strike lands. It stops the attacker's follow-through and
  leaves them open to a punish.

These are general fighting-game definitions, not from the Akayuki Trello or patch notes. Akayuki has no
parry key (keybinds, design 0d), so the "defensive input" here means holding your blade in the strike's
path.

**Labels from what the recordings show:**
- **Stagger:** *corrected 11 Dec, see "Update: blade contacts stagger" below.* The HUD pass read
  stagger from a full poise bar only. Your "Staggered" text does appear after most real contacts.
- **Opponent's poise:** readable in only 4 of 12 contacts, because the poise line under the name tag only
  shows while you're locked on.
- **Blade speeds:** these can label the 6 contacts where both blades' speeds were measured. "Swinging"
  means over the coach's 3 rad/s turn threshold.

| Type (by your definition) | Contacts | Speed ratio (slower ÷ faster) | Outcome |
| --- | --- | --- | --- |
| Clash: both blades swinging | 3 (47900, 49265, 3321) | 0.76, 0.36, 0.04 | nobody hit, all 3 |
| Parry-type: one blade held, the other swinging | 2 (6312, 3253) | 0.14, 0.13 | 6312: you swung into a held blade, then were hit (a punish, as a parry would give). 3253: they swung into your held blade, nobody hit |
| Neither blade swinging | 1 (2583) | 0.72 | you landed a hit |

- Both parry-type contacts had very unequal speeds (ratio about 0.13), which is what a parry looks like:
  one blade still, one moving.
- The clashes all ended with nobody hit, which fits "trading a brief stalemate".
- But 6 cases can't show whether near-equal speeds ever turn a clash into a parry, or change its window.
  The verdict stays **not decidable**.
- In the controlled test (below), mark a parry (F8) only when the attacker's follow-through stops or
  they're left open, and a clash (F9) when both blades bounce. That makes the labels match these
  definitions.

## Update: blade contacts stagger (11 Dec)

The section above said the game shows nothing that marks a contact. That was wrong. `hud_read.py` read
stagger only from a full poise bar. Reading your status text ("Staggered", above the poise bar) on every
frame from 0.5 s before to 1 s after each candidate (`bench/parry_theory/stagger_check.py`, the vision's
own templates and thresholds) gives:

| Candidates (eye check) | "Staggered" starts within 0.17 s and lasts 0.3 s or more | How long |
| --- | --- | --- |
| Real: clash or contact (12) | **8** | 0.30 to 0.73 s |
| Fake (32) | **0** | |
| Unclear (16) | 2 | 0.37, 0.40 s |

- So a blade contact usually staggers someone for about half a second, without a full poise bar.
  That is the on-screen signal this study was missing, and it can label clashes in future sessions
  far better than blade distance (which gave the mostly fake parry labels).
- Who gets staggered varies. In contact 6312 you swung into a held blade and were staggered (then hit).
  In contact 3253 they swung into your held blade and you weren't. In the user's 11 Dec clip a player
  holding a still guard against an iai draw-cut was staggered for 0.45 s but took no damage and struck
  first. 12 contacts can't say what decides it (speed, angle, or blade type).
- The 4 real contacts without a stagger: 2583, 15712 (already staggered before), 3253, and 49265 (only
  0.07 s).
- Results per contact: `bench/parry_theory/stagger.json`.

## Side findings

- **Most "clashes" in your recordings are misreads.** 48 of 60 candidates were fake or unclear, even with
  YOLO and the two filters. Don't use the coach's clash and parry counts from these sessions as data.
  - The coach's own "parry" is also a guess: a clash with no hit 0.35–0.6 s later.
  - The worst case is when your sword is sheathed: a far enemy's blade gets called yours. This is already
    known in `DEVELOPMENT_NOTES.md`.
- **White spark bursts aren't a clean clash marker.** They also appear on hits, and snow particles look
  similar.
- **HUD file problem:** the `red` column of `.hud.npz` is a colour difference (death tint > 25), not 0–1.
  Single-frame blood misreads (20 → 19 → 20) are common, so read the blood bar with a median, not
  frame by frame.

## Controlled test you can run

**Labels:** use the definitions in "Parry vs clash" above.
- **Parry:** the attacker's follow-through stops, or they're left open.
- **Clash:** both swinging blades bounce off each other.

If there's also a distinct sound, the recorder would need audio, which it doesn't capture now.

### Setup

- **Where:** a private server with bots off, with a friend who knows it's a test. Both of you use Katana
  (same length). Game version 1.4.6.
- **Settings:** your fixed settings from `CLAUDE.md`.
- **Recording:**
  - Record with recorder v2 at the full grab rate, so blades aren't missed at 30 fps and raw mouse counts
    are logged:
    ```powershell
    .venv-live\Scripts\python.exe tools\akayuki_coach.py --rec-v2 --control-mode free --clip-rate capture
    ```
  - If Windows HDR is on, the capture backend is `dxcam-hdr`.
  - Pick a free or lock-on control mode and keep it for the whole test. It goes in `meta.json`.
- **Logging each exchange:** your friend attacks and you defend. Press F8 right after each exchange you
  saw as a parry and F9 after each clash with no parry. Those manual marks are your parry labels, so be
  consistent.

### Test A: speed (theory 1a)

- **Speeds:** your friend swings at 3 speeds: slow, medium and fast. Use the same swipe length each time,
  timed to a metronome at 60, 90 and 120 bpm, one swipe per beat. You defend at the same 3 speeds.
- **Cells and sample size:** that gives 9 speed pairs. Get about 40 exchanges per pair, about 360 in all.
  40 per pair is enough to tell a 50% parry rate from 80% (two-proportion test, 5% false alarms, 80%
  power). Smaller differences need more.
- **Analysis:** run the analysis in `bench/parry_theory/` on the session, then check every contact by eye
  as I did here.
  - The theory predicts the parry rate is highest on the diagonal (equal speeds).
  - It also predicts that some parries happen at near-equal speeds where they otherwise wouldn't.

### Test B: parry window (theory 1b)

- **What changes:** the attacker swings at one fixed speed. You start your parry at different delays
  after the attacker's swing starts.
- **Covering the delays:** a person can't hit 10 ms steps, so spread your timing on purpose (early, on
  time, late) and let the recorder measure the real delay. At the full grab rate (about 120 fps) the delay
  is good to about ±8 ms.
- **Measuring the window:** for each speed pair, fit parry yes/no against delay. The window is the range
  of delays where the parry rate is above 50%.
- **The theory predicts** a narrower window when your speed matches the attacker's.

### Test C: angle and knock-back (your theory 2)

- **What changes:** the attacker swings from 4 fixed directions: horizontal, 45° up, 45° down and
  vertical.
- **You hold the mouse still** from just before contact. Recorder v2 logs your raw mouse counts, so any
  blade movement after contact with zero mouse counts is knock-back.
- **What to measure:** your blade's turn and direction in the 4–8 frames after contact, against the
  crossing angle, and whether the turn stops at the same screen position (the border).
- **Size:** about 20 contacts per direction.

### A scripted swing (optional)

Test A is much cleaner with exact, repeatable swing speeds. That needs a small new tool, not in the repo:
hold left click and move the mouse N pixels in T ms. Both inputs are on the whitelist (design 9). It would
run only in this private server, with F9 to pause and F10 to stop and release everything. The bot as it
is can't swing at a set speed. This would be a separate task.

## Files

- `reports/parry_speed_theory.png`: the plot.
- `bench/parry_theory/`:
  - Scripts: `swords_track.py` (sword tracks, .venv-live, GPU), `hud_read.py`, `contacts.py`,
    `sheets.py` (eye-check sheets) and `stats.py` (numbers and plot, .venv-lab).
  - `out/`: per-frame sword tracks and HUD rows for the 11 videos.
  - `contacts.json`: all 60 candidates with speeds, geometry and outcome.
  - `eye.json`: my eye verdict for each candidate.
- Re-run the analysis without the GPU (sword tracks cached):
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; .venv-live\Scripts\python.exe bench\parry_theory\contacts.py bench\parry_theory
  ```
  ```powershell
  .venv-lab\Scripts\python.exe bench\parry_theory\stats.py bench\parry_theory reports\parry_speed_theory.png
  ```
- New tracks for a new video take about 4 min per 50k frames on the RTX 4070 SUPER, plus the HUD read at
  about 105 fps (14 fps for full 2552-wide clips).
