# HUD readers (Prompt 4, `tools/hud.py`)

Coach-safe: these only read frames and send nothing to the game. Every position is a fraction of the game area,
measured on the native 2552x1377 clips and checked on the 960x518 session videos.

## What is read, and where

| Reader | Live / offline | Where (fractions) | How |
| --- | --- | --- | --- |
| Blood bar (20 segments) | live | x 0.336-0.664, y 0.939-0.959 | 12 samples per segment, vectorised; full segment = flat RGB (30,26,28); level = best "full on the left, empty on the right" split |
| Own poise + stagger | live | y 0.928, bar width, fills from the middle | orange (232,186,110) thin centred line; poise >= 0.97 = staggered (also the "Staggered" status text from akayuki_vision) |
| Opponent poise + stagger | live | y 0.063, x 0.440-0.560 (under the locked name) | orange (217,143,88), same rules |
| Dash pills | live | y 0.913, x 0.40-0.60 | white thin runs; >= 0.6 pill long = full, shorter = recharging (`dash_partial`) |
| Ping | live (every 15th frame) | bottom right | green glyphs, digit templates `assets/templates/hud/digits_any.*` |
| Own rating | offline | "Rating: 1046" bottom right | same templates |
| 1v1 score | offline (every 15th frame) | banner "YOU a : b NAME", y 0.19-0.24 | finds the colon, reads the digit each side (`digits_white.*`) |
| Name-tag rating | offline | under enemy names | **not working yet** (see below) |
| Game frame | live | Roblox logo button, top left (2 layouts) | the logo's inner square (`BUTTONS_CORE`) from `roblox_buttons*.png`, matched in a small area placed by the frame WIDTH; or the bar readable. Fixed 6 Dec: on the 2552x1432 snowy clip the whole-button match gave 0.43-0.59 (dark sky around the button, rows placed by height), so its death screen counted as "not the game" and the death at 102.3 s was missed |
| Mirrored / cut / text size | offline, per video | logo top-left vs flipped top-right; gaps in `.times.npy`; ping text height | `footage_check()` |
| Event feed | offline | right side | gold "+NXP" anchors your own lines; word templates (`feed_words.npz`) found by matchTemplate in a line band scaled to the text size; votes over up to 6 frames per line |

Bar locating (ported from the e661f7a version, 5 Dec): on the first frame of each size, and again after 30 frames
with no bar, `HudReader.locate()` scans rows within 2% of the height for the bar pattern. The bar, poise line and
dash pills are moved by that offset (`out["bar_dy"]`, px). This handles captures cropped to another height, such
as the 511 / 516 px screenshots in `assets/calib`, where the HUD sits ~4 px off. A changed offset needs 3 finds in
a row, because death-screen buttons can look like a bar. On your 518 / 1377 recordings the offset stays 0 and the
outputs are unchanged.

Templates were cut from your own frames: digits from the ping, the rating, the gold timer and money (native clips;
every digit 0-9) and the 1v1 banner (960-wide session 4 Dec, digits 0-2 only so far). Feed words: Killed, Severed,
Wounded, Assist, on, left, right, arm, leg, body (native and 960-wide copies).

## Events (for the labeller, Prompt 6)

```python
import hud                                   # tools/ on sys.path
res = hud.read_video("data/heldout/session_20261126_011156.mp4")   # also writes <stem>.hud.npz / .hud_events.json
res["rows"]      # one row per frame: t, game, blood (-1 = no bar), poise, poise_opp (NaN = none), dashes,
                 # staggered, opp_staggered, ping, score_you, score_them, grey, red
res["events"]    # [{"t": s from the video start, "t_abs": recorder clock, "kind", "side", ...}]
hud.hits(res["events"], "taken")   # bleed_start + killed_outright
hud.hits(res["events"], "dealt")   # kill / sever / wound / stab ... (your feed lines; assists excluded)
```

Live: `akayuki_vision.FrameReader.read()` now adds `out["hud"]` (switch: `HUD_READERS` in akayuki_vision.py);
feed it to `hud.BloodEvents().update(t, out["hud"])` for the events.

Blood events (docs/game_notes.md "Wounds and bleeding"): never one event per lost segment.
- `bleed_start`: the steady bar starts falling (wound 1). Its time is when the right-most full segment started to
  fade. While bleeding, a lost-segment interval shorter than half the median of the earlier ones = another wound.
- `killed_outright`: the bar vanishes (with the grey 1.4.4 / red 1.4.2 death look) above 2 segments.
- `bled_out`: the bar vanishes or empties at 2 segments or less.
- 3-4 frame flashes (white or empty bar) are ignored (the bar must be gone 0.4 s). The white one is the kill
  ink-splash effect.
- Blood only goes back up through a death and respawn (bar >= 15), or a rise held 3 s (menu / teleport / rest).
  On 960-wide video an EMPTY segment is see-through and over a dark background looks full, so short rises are noise
  (this made repeated bleed starts on the held-out session before the rule).
- Bar readings on death-look frames (grey / red) are ignored: the death screen shows ghost segments.
- `hud.events_from_rows(rows)` re-runs the blood events on a stored `.hud.npz` without decoding the video.

## Hand check and accuracy

    python tools/hud_handcheck.py data/heldout/session_20261126_011156.mp4     # writes <stem>_events.csv
    python tools/hud.py check data/heldout/session_20261126_011156.mp4         # table + <stem>.hud_check.json

Keys in the helper: t hit taken, k killed outright, b bled out, d hit dealt, x kill dealt, o opponent bled out
(not a hit), u undo, space play/pause, , . frame step, j l 5 s, [ ] speed, s save, q quit.
Matching: hits taken within +/-0.5 s. Hits dealt from 0.5 s before to 10 s after your mark (`--feed-lag`),
because the 1.4.2 feed posts a victim's Wounded / Severed lines together when they die (held-out frames 4613-4616:
four lines appear at once after the kill splash). Every "Killed X" line counts as a hit dealt; if X bled out from an
earlier cut (your 'o' key) that line will show up as a false event.

## Measured on your footage

- Drain rates differ a lot, so nothing assumes one: held-out session ~1.8 segments/s (19 -> 7 in ~6.5 s);
  raw_20261202 ~0.2 segments/s (20 -> 17 in ~15 s); raw_20261204 one segment, then steady ~8 s until a
  head/chest kill at 19. Per-bleed rates are written to `.hud_events.json` (`drain_rates_seg_per_s`).
- XP per feed line differs by game version: 1.4.2 wound +8, sever +25, kill +50/60/100, assist +50;
  1.4.4 wound +16, sever +50, kill +200..400, quests +300. Kinds come from the verb, not the XP.
- Text size: the ping digits are 14 px tall at 1377 px = TEXT SIZE 100% (both native clips measure 100%).

## Not working yet / limits

- Name-tag ratings: the only native example (raw_20261202_191503 frame 600, at night) has 9 px dim text that
  breaks into fragments. Record a 1v1 at 2560x1440 and cut tag templates from it. On 960-wide video the tag text
  is ~4 px: unreadable.
- Ping, rating and tag text are too small to read on the 960-wide videos (ping returns None there).
- The 1v1 banner misses frames over bright sky (white text on light background); offline it holds the last value.
- Blood bar over a bright red blade (calib `day_armour_close`): the see-through segments turn red and read as not full.
- Charged dash pills are white (>= 200). Empty or recharging pills are dim grey and are not counted. The e661f7a
  test counted the two dim pills in `night_arrow` / `night_feed_blade` as charged; the held-out video shows a
  grey and a white pill side by side, which says they are empty.
- Death-screen score ("YOU 0 : 2 THEM", thin dark font) has no templates yet.
