# Claude pose labelling (9 Dec 2026): progress

- Order: pose.label_tool.Labeller('data/pose/frames') names (attention order) at the start, saved as
  order.json in the scratchpad; the 8 frames with the user's uncommitted edits are left out.
- Helper: scratchpad pl.py (show = grid view with shapes, apply = edit via Frame.save +
  prelabel.json hash/mtime update, so frames stay unreviewed). Every applied edit is logged in
  applied.jsonl (scratchpad). A copy of both files lives in this folder (pl.py, applied.jsonl).
- Backups: pose_json_backup_20261209/ (all 573 frame JSONs + prelabel.json.bak).
- Conventions used: own = g99, class fighter_tachi_onehand in the user's own sessions;
  pro clips yt0/yt1 own = fighter_katana (as the user labelled yt1_002790); yt2/yt3 own = unknown.
  The red stick at the pro's right hip (yt1) is left as BladeNet had it (scabbard or blade held low: unsure).

## Frames (index in order.json: name: what was done)
0 bf_rec1124_w00762: g1 chest moved, enemy blade g2 attached to g1; own blade (labels.json, yours) left; g3 kept
1 ext_pro_yt1_360p_001830: removed false pose box g1 (tree); own katana + chest, right_hand(hidden); centre opponent behind lantern skipped
2 ext_pro_yt1_360p_002730: own katana chest/hips; g2 chest/hips; new g3 crouching fighter right
3 ext_pro_yt1_360p_002970: own katana chest/hips; g2 chest/hips
4 ext_pro_yt1_360p_003120: own katana chest/hips; g2 chest/hips; far-left small blurred pair skipped
5 ext_pro_yt2_360p_007348: pose box g1 = own -> g99, fixed box/head/chest; removed g2 (tree in fog) and BladeNet g3 (fence line)
6 ext_pro_yt3_360p_005742: removed ghost box g1 + trail blade g3; g2 box/head/chest fixed
7 session_20261125_195556_005610: removed BladeNet g1 (blood on ground) and g2 (4 px); g3 head moved + chest/hips; centre fighter over own ghost skipped
8 session_20261130_210506_002880: pose box g1 = own -> g99 tachi_onehand, box/head/chest/hips fixed, right_hand hidden; g3 chest/hips
9 bf_rec1125_s02963: g2 hips; g1 (Oda Hanzo merged with own ghost) left for you
10 ext_pro_yt0_360p_000660: g1 box widened, head, pose left_hand removed (side unsure); own katana head/hips
11 ext_pro_yt2_360p_004906: removed BladeNet g1,g2 (fence line); own chest/hips
12 raw_20261201_193435_000570: Musashi g1 box + head, BladeNet g3 attached; Nakajima new g4 box+5 pts with BladeNet g2 blade (tip moved to blade end); Hojo (behind) skipped
13 raw_20261202_190229__crf14_003000: removed BladeNet g1 (kill feed) and g2 (ground ring); "your blade" g99 is Kamiizumi's raised blade -> g3, tip moved; g3 head/chest/hips/left_hand
14 raw_20261202_191503__crf14_000120: removed BladeNet g1 (hair edge); Shibata g2 head/chest/hips; own ghost blade g99 left
15 session_20261125_195556_035040: removed BladeNet g1 (4 px), g99 (red sash on Shimazu), pose right_hand g1; Iizasa g1 chest moved; Shimazu g3 head moved + chest/hips/right_hand/hilt/tip; new g4 Inoue box+head/chest/hips
16 session_20261130_205123_001110: removed BladeNet g1 (along own arm) and g2 (kill feed); own tachi_onehand chest/hips/left_hand; new g1 Raijin box+head
17 bf_live_20261125_200744_0: removed pose box g1 (own ghost)
18 ext_pro_yt2_360p_007898: removed BladeNet g1 (fence), g2 (empty snow); own chest/hips
19 ext_pro_yt3_360p_004488: removed BladeNet g1, g2 (arena edge line); own head moved + chest/hips
20 raw_20261202_190229__crf14_002400: removed BladeNet g1 (on Kawakami's head); Fujin g2 chest/hips/right_hand; new g1 Kawakami box+head/chest/hips
21 ext_pro_yt0_360p_001140: pose box g1 was own's hair -> removed; own katana box+head/chest/right_hand; new g3 right enemy box+head/chest/hips

20-frame check (build_dataset --include-unreviewed): the only warnings on these frames are
"hilt/tip without a box" for blades I left on purpose (own blade on a ghosted own body, your own
labels.json clicks, one unsure BladeNet blade). None come from shapes I added.

NOTE 15:44: the user is labelling in the labeller at the same time, top of the same list
(bf_rec1124_w00762 was re-saved and checked by the user after my edit; my shapes kept).
From here: pl.py refuses to write any frame the user has saved/reviewed, and I work from the END
of order.json backwards (index 541 down) to stay out of the user's way.
541 session_20261130_212108_004230: own ghost + close cut fighter, skipped
540 session_20261130_212108_002880: new g1 Raijin box+head/chest/hips
539, 537, 536, 535, 528, 526, 525, 521, 519, 518: own ghost overlap, skipped
538 session_20261130_212108_000360: far fighter tiny, own cut at edge, skipped
534 session_20261130_205123_002130: Sasaki behind own ghost, skipped
533 session_20261130_205123_000090: NOT GAMEPLAY (desktop app window over the game) -> X X
532 session_20261125_195556_037470: victory + own ghost, skipped
531 session_20261125_195556_036450: own top-down box+head
530 session_20261125_195556_036330: own ghost, far fighter small, skipped
529 session_20261125_195556_034500: own box+head/chest/hips/left_hand
527 session_20261125_195556_027480: own box+head/chest/hips
524 session_20261125_195556_013680: colour-inverted hit flash, skipped
523 session_20261125_195556_005880: NOT DONE YET (fighter at left 75-123 x 247-300 to label)
522 session_20261125_195556_005670: NOT DONE YET (Sato Nanami 272-306 x 253-302, Fujita ~436-472)
520 raw_20261202_191503__crf14_003060: NOT LOOKED AT YET
PAUSED 9 Dec at the user's request: wait for the "pose-prefill-90" session's background task.
Resume: walk order.json downwards from 523, and later upwards from 22 (the user works from the top).

## Resume 2 (9 Dec), paused again by the user at order index 253
Done (order index, frame): 390 s25_005220, 387 s25_004530, 370 raw1915_001380, 369 raw1915_000990, 351 raw1934_002850,
350 raw1934_002730 (own), 337 yt3_000924, 323 yt1_002010 (own katana, wrong blade pts deleted), 315 bf_s01611 (own),
310 bf_s01061, 308 bf_w02687, 280 s30_210506_005460, 278 s30_210506_002790, 281 s30_212108_000900,
274 s30_205123_001710 (blade regrouped 99->1), 273 s25_031920 (own), 270 s25_023670, 269 s25_018510,
264 s25_005730, 263 raw1915_002640, 262 raw1902_001020.
Skipped as ghost/blur/ambiguous: the rest of 391..254.
NEXT: 253 yt1_003270 (own katana, clear), 252 yt0_001530 (own), 251 medal_000360 (Masamune), 248 bf_w02116; then 247 down to ~22.

## Resume 3 (9-10 Dec): 253 down to 22 - DONE
Labelled: 253 yt1_003270 (own katana), 252 yt0_001530 (own, blade regrouped), 251 medal_000360, 246 w00690, 241 w00342,
240 w00213, 238/236/235/234 bf_live, 233 chest/hips fix, 231 s25_036630, 226 s25_023790 (straw hat), 221 s25_017880,
220 s25_006270, 217 yt3_004356 (own).
From ~216 down (tiers 5-13 = pose-model pre-labels) I checked every frame on box-centred sheets (pl.py bsheet) and fixed:
- own fighter tagged as g1 -> g99 (+tachi_onehand in your sessions, katana in yt0/yt1, unknown in yt2/yt3/render):
  s25_035880, s25_013170, s25_013110, s25_017340, s25_002130, s30_210506_000600/003330/006780, s30_205123_001170,
  raw1915_001890/000630, yt1_003540/002580/002250/002160/000720/000300/001590, yt0_000990/001260,
  yt3_001562/008294/007568/002486/002926/002860/000374/004950, yt2_006886/003520/007722/003696
- pose boxes that only covered the hair of the yt1/yt0 pro: box redrawn to the whole body, head/chest/hips moved
- upside-down / jumbled pose points on see-through yt2/yt3 own fighters: points deleted, box kept as g99
- pose boxes on your dash ghost or empty snow/trees deleted: s25_035220, s30_210506_005820, s25_023100, s25_002970,
  yt1_003780, yt2_003696 (tree box)
- BladeNet points on the road edge, HUD bar, slash trails, red flash, snow: yt3_000462/000308/002112/001958/002552,
  yt2_005478/006886/004158, s25_012330 (all), yt1_000390, s30_210506_006780
- swapped hands: raw1902_003450 (left->right), yt3_001562
- opponent's red blade tagged as yours -> opponent group: s30_205123_001710, s25_035730
- Fujin Goro box (raw1902_000360) shrunk off the ghost, head/chest/hips/hand moved
Left alone: frames 25-22 (already classed labels), and the claude 90% labels from the pre-fill session.
Extra non-gameplay / overlay: ext_pro_yt3_360p_000308 (leaderboard), ext_pro_yt1_360p_003780 (leaderboard),
session_20261130_205123_000030 (Windows start menu over the game), session_20261125_195556_017940 + _012330 (red flash).
Build check (--include-unreviewed): 573 frames -> 714 train / 213 val; only "blade without a box" warnings (428).
