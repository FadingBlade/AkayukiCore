# How you die, how sure it is, and countering their swing direction

Written 9 Dec 2026 from the Discord feedback (items 1-3 of the list in the project notes). Code:
`tools/akayuki_deaths.py`, called from the coach report (`tools/akayuki_coach.py` write_report).
Test: `python tests/verify/t34_how_you_die.py`. Part of Prompt 7; the rest of Prompt 7 (HTML report,
poise timeline, reaction times, clips) is still open.

## What the report now says

**How you die.** Every death in your labelled sessions:
- killed outright or bled out, and the zone of the cut (for a bled-out death: the bleed start it came from,
  which the labeller links up to 120 s back);
- what you did in the 1.5 s before that cut: dashed, wiped your blade (R, looked for 3 s back, since the
  wipe animation is long), were staggered, had poise nearly full (0.85+), had no dash left (only when the
  HUD file has dash pills), swung, kicked, jumped, or none of these;
- ranked, most common first, and split by your style and by the opponent's sword (labeller 3's
  `own_blade` / `opp_blade`).

For a bled-out death the lead-up is taken before the **bleed start**, not before the death screen: what you
did while already bleeding didn't cause it.

**How sure.** Every line says how many deaths or swings it rests on and is marked **early sign** (fewer
than 10) or **pattern** (10 or more). A cause seen in 2 of 40 deaths is an early sign even though 40 is
a lot. Under 10 minutes of actual fighting (opponent in sight, safe zone left out, gaps under 2 s
closed) the report adds the recording guide below.

**Countering their swing direction.** For each opponent swing (from `swings.json`), the direction their
blade tip moved during the cut (the 0.2 s pull-back before it is skipped, it goes the other way) and the
direction of your fastest tip movement from 0.1 s before their swing to the contact:
- **opposite**: within 60 deg of exactly opposite on screen,
- **same**: within 60 deg of the same direction,
- **across**: in between,
- **didn't swing**: your tip never moved faster than 0.8 screen heights per second.

Per opponent sword it shows the share of opposite swings and what happened after each kind (clash, cut
you, killed outright, their miss). The drill line picks the sword you counter least often (3+ read
swings). Tips come from `pose.npz` when it's there, else from the vision row (`own_tip_x/y`,
`en_tip_x/y`).

**Coach export.** `reports/coach_export_<stamp>.md` is a plain summary a human coach can read without
the tools (terms explained, game version and control mode, every death with session, time, zone,
swords and lead-up), and the `.csv` next to it has the same death list for a spreadsheet. The coach
writes both with every report once labelled sessions exist.

## Recording guide (shown under 10 min of fighting)

1. Record at least **10 minutes of actual fighting**, in one or several sessions. Menus, walking and the
   safe zone don't count. Two minutes shows almost nothing; ten starts to show patterns.
2. Fight the swords you want advice on: the per-sword lines need 10 swings or deaths each.
3. Keep the recording settings fixed (CLAUDE.md) and tag your style: `coach --rec-v2 --blade katana`.
4. Then label (below). The report reads the 10 newest labelled sessions.

## Getting from a recording to this section (desktop)

```powershell
.venv-live\Scripts\python tools\akayuki_coach.py --rec-v2 --blade katana --control-mode lock-on
# after the session: HUD file (Prompt 4 reader over the session video), then the labeller
.venv-lab\Scripts\python -m anticip.interfaces hud data\sessions\<date>_<n>
.venv-lab\Scripts\python -m anticip.labeller data\sessions\<date>_<n>          # add --no-pose until 3c
# the section on its own, over the 10 newest labelled sessions, with the coach export
.venv-lab\Scripts\python tools\akayuki_deaths.py --recent 10 --export
```

A session recorded just now isn't labelled yet when its own report is written, so it joins the
"how you die" section from the next report (or run `akayuki_deaths.py` after labelling).

## What is a guess (check on real footage)

Nothing here has run on a real labelled session: none exists in the repo yet (needs Prompt 4's
`hud.npz`; zones need 3c's `pose.npz`). The numbers that are guesses, all at the top of
`tools/akayuki_deaths.py`:

| Setting | Value | Why it's a guess |
| --- | --- | --- |
| `PATTERN_N` | 10 | a round number, not a statistical test |
| `LEAD_S` / `WIPE_LEAD_S` | 1.5 s / 3 s | the wipe animation's length isn't documented |
| `POISE_HIGH` | 0.85 | stagger comes at full poise; how close counts is a choice |
| `OWN_SWING_SPEED` | 0.8 screen heights / s | not measured on real swings |
| `OPPOSITE_COS` | -0.5 (60 deg) | **"swing the opposite way" read as opposite on-screen tip movement**: the Discord advice didn't define it |

The one to check first: pick 10 exchanges in a labelled session, step through the footage, and write
down which way each blade moved. If `counter_records()` disagrees on more than 1, the definition or the
speed threshold needs changing before the drill advice means anything. "No dash left" needs dash pills
in `hud.npz` (not in the current file layout), so it stays silent until Prompt 4 adds them.
