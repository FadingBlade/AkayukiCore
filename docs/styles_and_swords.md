# Play styles and swords

Written 8 Dec 2026. Code: `anticip/blades.py`, labeller 3, `anticip/train.py --cond`, test 32.

## The problem

You play three styles, and each one needs a different game plan. Opponents bring six different
blades (Katana, Dual blades, Iai, Tachi, Tachi One Hand, Tanto; `docs/game_notes.md`). A Tanto is
short and quick, a Tachi is long and slow and can't draw-cut, and an Iai fighter keeps the blade
sheathed and draws for every cut. So the same pull-back can lead to a different cut, at a different
time, from a different range.

None of the models knew which sword was in play:

| Model | What it learns | What mixing does to it |
| --- | --- | --- |
| Anticipation net (`anticip/`) | the opponent's zone, time to contact, miss | it learns the **average** tell of all six blades: right for the common blade, wrong for the rare ones |
| Duel model (`tools/akayuki_duel.py`) | best sword move, your "style" head | it learns the **average of your three styles**: advice that fits none of them |
| Bot policy (`tools/akayuki_agent.py`) | your moves, by imitation | the classic imitation-learning blur: halfway between two good moves is often a bad one |
| Labeller summary / report | counts of bleed starts, killed outright, misses | one total hides that you die to Tachis and beat Tantos |

## The approach (recommended)

1. **Tag your own style, don't guess it.** You know what you picked. The recorder writes
   `own_blade` into `meta.json` (`--blade iai` on the coach, or `own_blade` in
   `assets/recorder_profile.json`). If you switch mid-session, tag the parts:
   `python -m anticip.blades tag <session> --own katana --from-s 60`.
2. **Guess the opponent's sword, and let tags win.** `anticip/blades.py` looks at the 3c pose over
   each stretch with one opponent (split at deaths and at gaps with no opponent): the blade's length
   against the body tells the family (Tanto short, Katana middle, Tachi long), and a blade that is
   sheathed between most cuts leans Iai. It's a probability, never certain, and the rest stays on
   "unknown". A hand tag (`--opp tachi --from-s 0 --to-s 45`) overrides it. Dual blades and Tachi
   One Hand can't be told apart by length; a learned sword classifier on the crops (trained from
   your tags) is the follow-up for those.
   **The guess is off until it's measured.** The game notes give Katana 2.9-3.1 studs and Tachi
   3.20-3.45 studs (a Tachi is only 3-19% longer), and nothing documents the Tanto's length, so the
   thresholds can't be taken from the wiki. Tag the opponent's sword on some sessions, then
   `python -m anticip.blades measure` shows the length ratio per tagged sword, and `measure --write`
   saves thresholds to `assets/blade_guess.json`, only for swords that really separate (3+ tagged
   stretches each side, no overlap). Until then every untagged stretch is "unknown", which the
   `--cond` net is trained to handle. Katana vs Tachi may never separate by length; that's what the
   learned classifier is for.
3. **One shared net, told the sword, with a head per sword** (`--cond --cond-heads`), instead of
   one net per sword. It was the clear winner on the synthetic proof below. A small embedding
   of [your style, opponent's sword] scales and shifts the GRU's input (FiLM) and goes to the heads.
   With `--cond-heads` the zone, path, time-to-contact and miss outputs have one head per
   opponent sword, mixed by the sword's probability ("unknown" has its own head).
   The net still shares everything it learns about bodies, blades and range across all swords, so a
   rare sword (Tanto) borrows from the common ones. 15% of training windows are shown as "sword
   unknown", so it still works in the first seconds before the sword is known; `metrics.json`
   scores that case too (`sword_unknown`). `--balance-blades` samples clips evenly across swords.
4. **Score every sword separately.** `metrics.json` now has `by_opp_blade` and `by_own_blade` for
   every model, so a blur shows up as one sword far below the others, even when the total looks fine.
5. **Split the stats.** `swings.json` puts `own_blade` and `opp_blade` on every swing and death,
   and `summary.by_opp_blade` / `by_own_blade` split swings, misses, bleed starts, killed outright,
   clashes and deaths per sword. Prompt 7's report and Prompt 8's tells library read these.

Separate model packs per style (the launcher's model picker) stay possible, and `--only-blade`
trains that baseline, but each pack then sees only a third (or a sixth) of the data. Use packs only
if the shared `--cond --cond-heads` net is clearly worse on one sword's held-out row (on the
synthetic proof it was better than the separate models on every sword).

## Not changed yet (next steps, in order)

- **Duel model and bot policy: condition on your style.** Same idea (your style one-hot added to the
  input, behind a switch so the old `duel.pt` / agent keep working). This needs tagged sessions
  first: none of the existing sessions say which style you played. Tag the old ones you remember
  (add `own_blade` per session in `data/sessions/legacy_meta.json`; nothing reads it until this
  change lands) and record new ones with `--blade`.
- **A learned sword classifier** on the opponent crops, trained from your tags, to replace the
  length rule and to tell Dual / One Hand apart.
- **Measure the length thresholds** on tagged real sessions: `python -m anticip.blades measure --write`
  (the guess stays off until then; see step 2 above).

## Synthetic proof (8 Dec 2026, cloud CPU, Python 3.13, torch 2.15)

`python -m anticip.synth --blades` makes sessions with four opponents in a row (Katana, Tachi,
Tanto, Iai), different blade lengths (Tanto 0.6, Katana 1.2, Tachi 1.55 body heights: the Tachi is
29% longer than the Katana here, more than the game's 3-19%) and timing per sword, Iai sheathed between cuts, and, **on
purpose**, the same pull-back meaning a different zone per sword. That last part is a stress test,
not a game fact: it's the case where a mixed model has to blur. Training sessions are tagged with
your three styles (one per session).

| Model | Zone acc (all) | Katana | Tachi | Tanto | Iai | TTI median (ms) | False misses | Sword unknown: zone acc | Latency p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed (no sword info), seed 0 | 0.46 | 0.47 | 0.66 | 0.48 | 0.31 | 47 | 0.00 | – | 0.87 / 1.13 |
| Mixed, seed 1 | 0.41 | 0.29 | 0.70 | 0.47 | 0.28 | 54 | 0.07 | – | 0.90 / 1.33 |
| `--cond`, seed 0 | 0.48 | 0.59 | 0.78 | 0.52 | 0.22 | 39 | 0.04 | 0.47 | 0.90 / 1.10 |
| `--cond`, seed 1 | 0.54 | 0.55 | 0.86 | 0.56 | 0.35 | 43 | 0.00 | 0.51 | 0.89 / 1.01 |
| `--cond --cond-heads`, seed 0 | 0.66 | 0.86 | 0.87 | 0.67 | 0.41 | 53 | 0.05 | 0.34 | 1.58 / 2.01 |
| One model per sword (`--only-blade`, 1000 steps each), each on its own sword | – | 0.77 | 0.85 | 0.53 | 0.25 | – | – | – | – |

Setup: 3 training sessions + 1 held-out (80 swings each, 20 per opponent sword), CNN encoder, batch 16,
windows up to 12 frames, 4000 steps (~10 min each on 4 CPU threads). Zone accuracy = attack frames with a
zone. Miss recall was 1.00 in every run. Latency: one frame, batch 1, eager, **cloud CPU** (no GPU here),
so it only ranks the variants; the GPU numbers come from the desktop.

What it shows:
- Told the sword, the net does better on both seeds (zone 0.46 / 0.41 -> 0.48 / 0.54).
- A **head per sword** does much better: 0.66, and higher than the mixed model on every sword. It also
  beats one separate model per sword on every sword, because the body and the GRU are shared.
- Costs of the head-per-sword model: when the sword is NOT known it drops to 0.34 (worse than mixed),
  its TTI error is higher (53 ms vs 39-47), Katana false misses rose to 0.21, and CPU latency went
  0.90 -> 1.58 ms p50. One seed only. So the opponent-sword guess has to be in place before it goes live,
  and the desktop run must confirm the trade.
- Iai stays the hardest in every variant: its blade is hidden until the cut, so the tell is only the arm.


These are flat drawings, a small CNN and a short CPU budget: the numbers only show whether the
conditioning works, not how the real game will score. Real numbers come from the desktop GPU once
3c and 4 have written pose and HUD files for tagged sessions.

## Commands (desktop, `.venv-lab`)

```powershell
# tag what you played (once per session; new recordings: coach --rec-v2 --blade iai)
.venv-lab\Scripts\python -m anticip.blades tag data/sessions/<date>_<n> --own iai
.venv-lab\Scripts\python -m anticip.blades show data/sessions/<date>_<n>
# label (adds own_blade / opp_blade) and train the sword-aware net next to the old one
.venv-lab\Scripts\python -m anticip.labeller --all
.venv-lab\Scripts\python -m anticip.train --compare --pretrained --cond --cond-heads --out models/anticip_v1_cond
# synthetic check of the same thing (a few minutes on the GPU)
.venv-lab\Scripts\python -m anticip.synth --blades --out debug/anticip_synth_blades --swings 80
.venv-lab\Scripts\python -m anticip.train --synth --synth-dir debug/anticip_synth_blades --cond --cond-heads --out models/anticip_v0_synth_cond
```

Train the same data three ways (no flag, `--cond`, `--cond --cond-heads`), compare `heldout.by_opp_blade`,
`sword_unknown` and the latency, and keep a sword-aware model only if the total improves, no sword's row
gets worse, and the live p95 latency stays in budget (CLAUDE.md).
