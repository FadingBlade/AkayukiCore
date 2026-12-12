# Pose label cleanup, 12 Dec 2026

Scope: every label file in `data/pose/frames/` (573 frames; 466 had labels, 799 label groups).
Checked by rules, then by eye on zoomed crops and full frames with the labels drawn on.
Nothing was cleared on a rule alone. Nothing was moved to a guessed position: bad points and boxes were
deleted. In this format a deleted point is how the labeller stores "not labelled".

**Result: 21 groups cleared in 21 files.** 9 frames now have no labels left. One of the 21 is a frame you marked done.

Backups of all 21 files, plus `prelabel.json` as it was before, are in `data/pose/frames_backup_20261212/`.
To undo one, copy it back.

## How it was checked

1. **Format.** LabelMe JSON. Each fighter is one `group_id` with a `fighter_*` rectangle and up to 7
   point shapes: head, chest, hips, left_hand, right_hand, hilt, tip. Group 99 is your own fighter and
   blade. "Done" means top-level `"checked": true`.
2. **Rule scan** (`common.reviewed()` and the R15 geometry ranges from `pose/prelabel.py` SANE):
   - points outside their own box (body points by more than 15% of box height, blade points by more than 90%)
   - head below hips
   - head–chest or chest–hips distance outside the range you labelled yourself
   - hand too far from the chest
   - hilt far from both hands
   - blade length near zero, or more than 1.6× box height
   - points off the image
   - boxes that are tiny, huge or very thin
   - boxes with no points
3. **By eye.** I looked at a zoomed crop of every group with a box (332), every enemy blade without a box (153)
   and 120 of your own blades. Your own blades are the glowing red line, so for the other 194 I measured how
   red the pixels along the hilt→tip line were. I looked at the 9 that weren't mostly red. The remaining
   185 own blades were checked only by that redness measure, not one by one. All 29 rule-flagged files and
   all 33 candidate frames were then checked again on the full frame before anything was cleared.

### Counts per rule (before cleanup)

| rule | hits | cleared |
|---|---|---|
| point_outside_box | 5 | 0 (all on the fighter, or a hidden point you placed) |
| head_chest_len | 5 | 0 (small distant fighters, points are on the body) |
| chest_hips_len | 4 | 0 |
| hand_reach | 4 | 0 |
| point_off_image | 4 | 0 (your blade tip past the screen edge, correct direction) |
| box_aspect | 3 | 1 (bf_rec1125_s02983, 11 px wide box on a tree) |
| head_below_hips | 3 | 2 (ext_pro_yt3 001562, 002860; the third is a dead fighter's parts in a done frame, left) |
| box_no_points | 2 | 1 (same s02983 box; the other is a real distant fighter) |
| hilt_far_from_hands | 2 | 0 |
| blade_length | 2 | 0 |
| **found by eye only** (box/points on scenery, blade on overlay or scenery, chest/hips order) | — | 18 |

29 files had rule hits, and after cleanup 26 still do: all of those were checked and left alone.
The rules missed most of the real junk. The pose model draws its box on a tree, a lantern or HUD text and
puts its points inside that box, so the geometry looks fine.

## What was cleared, per file

"Reviewed" means `common.reviewed()` was already True, so the frame was in the training set.

| file | group | removed | why | status before |
|---|---|---|---|---|
| ext_pro_yt3_360p_001562 | g1 | head, hips | head on the legs, hips on the head (swapped) | pre-label |
| ext_pro_yt3_360p_002860 | g1 | head, hips | hips on the head, head at the waist | pre-label |
| ext_pro_yt3_360p_002486 | g1 | head, hips | head at the waist, hips at the shoulder | pre-label |
| ext_pro_yt2_360p_003520 | g1 | chest, hips | hips above the chest, chest on the legs | reviewed |
| ext_pro_yt2_360p_006886 | g1 | chest, hips | hips above the chest | pre-label |
| ext_pro_yt1_360p_003780 | g1 | box + left_hand | on scenery behind the scoreboard overlay, no fighter | reviewed |
| ext_pro_yt2_360p_003388 | g1 | box + chest, hips | on a tree at the right edge | reviewed |
| ext_pro_yt2_360p_003696 | g1 | box + head, chest, hips | on trees and HUD text at the top | reviewed |
| session_20261125_195556_024630 | g1 | box + 5 body points | on a stone lantern (death screen) | pre-label |
| ext_pro_yt2_360p_009196 | g1 | box + chest, hips | dark screen edge, no fighter | pre-label |
| ext_pro_yt3_360p_000550 | g1 | box + chest, hips | distant scenery, no fighter | pre-label |
| ext_pro_yt3_360p_000814 | g1 | box + chest, hips, right_hand | on the kill-feed text | pre-label |
| ext_pro_yt3_360p_004950 | g1 | box + chest, hips, left_hand | trees and sky, top-left corner | pre-label |
| ext_pro_yt3_360p_007370 | g1 | box + chest, hips | dark right screen edge | pre-label |
| bf_rec1125_s02983 | g2 | box (no points) | 11 px wide box on a tree at the left edge (pose model 0.33) | **done** |
| ext_pro_yt0_360p_002340 | g1 | hilt, tip | on the edge of the VICTORY scoreboard overlay (BladeNet 0.61) | reviewed |
| session_20261125_195556_017280 | g2 | hilt, tip | along a wall edge at the right edge of the screen (BladeNet 0.62) | pre-label |
| session_20261130_205123_001170 | g3 | hilt, tip | on a signpost pole (BladeNet 0.66) | pre-label |
| session_20261130_205123_002130 | g2 | hilt, tip | in tree foliage, top-right corner (BladeNet 0.50) | pre-label |
| session_20261130_210506_002460 | g99 | hilt, tip | your blade drawn on the scoreboard overlay; your sword is elsewhere | pre-label |
| ext_pro_yt1_360p_003480 | g99 | hilt, tip | your blade in the sky / on a building, no blade there | reviewed |

Where they came from: all 21 were written by a machine (pose model, BladeNet or BladeNet-own). None came
from the "claude" / "claude 90%" passes, and none were your own clicks.

### Frames you marked done that were changed

- `bf_rec1125_s02983`: I removed only box g2. It came from the pose model (0.33), had no points, was
  11 px wide at x = 0–11, and holds only a tree. I checked it at full resolution. Your 11 other shapes are untouched.

### Training set and `prelabel.json`

Any edit changes a file's timestamp, and `common.reviewed()` would then count an edited pre-label frame as
reviewed by you. To stop that, I updated the `hash` and `mtime_ns` entries in `data/pose/prelabel.json` for
the 14 edited frames that were not yet reviewed, and added a `cleanup_20261212` note to each. They stay out
of training until you check them, as before. The 7 edited frames that were already reviewed (6, plus the
done frame) stay reviewed.
`build_dataset` still counts 207 reviewed frames, the same as before.

## Checked and left alone (worth a look when you label)

These look wrong, but either they're your own labels or I'm not sure enough to delete them:

- `bf_live_20261125_200542_2` g1 (your `labels.json` blade): the tip is on empty snow straight below
  the hand, but the visible red blade points up.
- `bf_live_20261125_200723_8` g1 (yours): the tip is far up in the sky and no blade is visible there.
  It may be a motion-blurred swing.
- `ext_pro_yt2_360p_007348` g1 (done): points on the scattered blocks of a dead or dismembered fighter.
- `bf_rec1124_w00283` g1, `ext_pro_yt0_360p_001260` g1: the box is too tight (it cuts off the head or hips),
  but the points are on the body.
- `bf_rec1124_w00046` g1: points shifted down one part (chest on the face, hips on the shins).
- `ext_pro_yt1_360p_000720`, `002160`, `002250`, `002580`, `003540` g1: the pro player's own avatar seen
  from behind, with the box covering only the hair and upper back, and "hips" on the shoulders.
- `session_20261125_195556_024630` g2: BladeNet blade (0.59) on the grey death screen, unclear.
- `ext_pro_medal_20261130_720p60_000540` g1, g2: blade tips run into the VICTORY text.
- `raw_20261202_191503__crf14_002280` g99, `session_20261130_212108_004230` g99: "own blade" that is tiny,
  or sitting on the enemy's sword.
- `session_20261125_195556_002970` g1: box at the left screen edge, but a name tag is there, so it's
  probably a fighter mostly off screen. Kept.

## Checks after the change

- `tests/verify/label_tool_check.py`: **OK** on 3.13. It runs on a copy of `data/pose_trial`.
- I opened each of the 21 changed files in `pose/label_tool.py` itself (`Labeller(..., start=<file>)`,
  offscreen Qt). All 21 opened and showed the right frame, and opening them wrote no files.
- `pose/build_dataset.py` on `data/pose`, output to a scratch folder: 207 labelled frames, 366 not reviewed, no errors.
- `tests/verify/t25_labeller.py` tests the anticipation labeller (`anticip/labeller.py`), not the pose
  labeller, so it doesn't apply here and I didn't run it.
- No retrain was run and no model files were touched. The pose model will see the cleaner labels the next
  time you run Label & train → Pose model: train.

Nothing is committed.
