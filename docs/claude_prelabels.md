# Claude's blade pre-labels (8 Dec 2026)

Claude went through every frame in `data/blade_frames` that you hadn't confirmed (833 frames)
and pre-labelled the ones it was sure about. **None of them are confirmed.** BladeNet still
trains only on the frames you confirm. Checked: `dataset()` gives the same 661 frames and
`pseudo_dataset()` the same 377 before and after.

## Where they are
- In `labels.json`, each pre-labelled frame has a `"claude"` entry:
  `blades`, `own`, `own_checked`, `enemy_checked` (`"all"`, `"some"` or false) and `note`.
- Nothing else in any entry was changed. Your 661 confirmed frames weren't touched.
- Backup of the file before the write: `data/blade_frames/labels_backup_20261208_173935_before_claude.json`.
- In the labeller (`python tools/akayuki_label.py`):
  - Claude's guess shows as the dashed suggestions.
  - An orange note under "Accept suggestions" says what Claude checked, plus its note.
  - Press A to accept, fix anything wrong, then Confirm. Confirm makes the frame yours.
  - Where Claude didn't check the enemy swords, the dashed enemy lines are BladeNet's, as before.

## Counts
| | frames |
|---|---|
| already confirmed by you | 661 |
| pre-labelled by Claude | 600 |
| skipped (listed below) | 233 |

The 600 pre-labelled frames break down like this:
- **By content:**
  - 463 have only your sword.
  - 28 have your sword and enemy swords.
  - 14 have enemy swords only.
  - 95 have no sword visible: death screens, menus, or frames where Claude saw neither blade.
- **Your sword, Claude vs BladeNet:**
  - Where BladeNet's guess for your sword was right, Claude kept it.
  - Where it was short, offset, or ran into the scabbard, Claude drew its own line.
  - The frames where Claude drew its own line say so in the note.
- **Enemy swords:**
  - In most self_* frames, Claude didn't check enemy swords ("enemy swords not checked").
  - Claude dropped BladeNet's false enemy guesses: lanterns, a campfire, a straw hat, arms,
    nameplates, kill-feed portraits, trails, and copies of your own blade.

## Please check these first (Claude wasn't fully sure)

- `live_20261126_011454_4.jpg`: third-person view: the glowing red blade held by the solid dark-armoured figure, taken as yours - please check
- `live_20261126_011720_0.jpg`: third-person view: the glowing red blade held by the solid dark-armoured figure, taken as yours - please check
- `live_20261126_011724_3.jpg`: third-person view: the glowing red blade held by the solid dark-armoured figure, taken as yours - please check; e0 rejected
- `live_20261130_212143_5.jpg`: own blade passes in front of Raijin; glowing, taken as yours - please check
- `live_20261204_194730_0.jpg`: third-person view: the glowing red blade held by your armoured character, taken as yours - please check; BladeNet enemy guess in the sky rejected
- `live_20261204_194851_2.jpg`: blade's hilt is next to Date; glowing, taken as yours - please check
- `live_20261204_195153_6.jpg`: glowing blade lying low along the fallen enemy, taken as yours - please check
- `live_20261204_195314_0.jpg`: third-person view: the glowing blade held by your armoured character, taken as yours - please check
- `live_20261204_195415_0.jpg`: third-person view: the glowing blade held by your armoured character, taken as yours - please check
- `live_20261204_195447_5.jpg`: third-person view: the glowing blade held by your armoured character, taken as yours - please check
- `live_20261204_195618_5.jpg`: third-person view: the glowing blade held by your armoured character, taken as yours - please check
- `self_session_20261125_195556_017748.jpg`: own: please check, this red blade is in front of the enemy and might be theirs
- `self_session_20261125_195556_034140.jpg`: own: overhead swing, glowing; enemy: dark blade in the enemy's hand, please check
- `self_session_20261125_195556_035016.jpg`: enemy: pale blade in the left enemy's hands, please check the hilt end
- `self_session_20261125_195556_036000.jpg`: own: my tip (BladeNet's ran onto the enemy); enemy: thin grey blade in the white-shirt enemy's hand, please check
- `self_session_20261126_011156_003768.jpg`: enemy: grey blade in the outlined enemy's hands, please check

## Skipped (left alone, no Claude label)

| frame | reason |
|---|---|
| `live_20261125_195635_5.jpg` | trail: own sword swing trail only (white arc), no blade |
| `live_20261125_195700_5.jpg` | unclear: drawn blade or scabbard, can't tell |
| `live_20261125_195716_9.jpg` | unclear: close dark enemy, only a red sliver |
| `live_20261125_195749_0.jpg` | unclear: own blade hidden behind body |
| `live_20261125_195805_1.jpg` | unclear: own blade edge-on, tiny |
| `live_20261125_195841_9.jpg` | unclear: red blade in front of enemy, can't tell whose |
| `live_20261125_195854_0.jpg` | unclear: short red blade in front of enemy, can't tell whose |
| `live_20261125_195902_1.jpg` | unclear: red blade on the close enemy's body, can't tell whose |
| `live_20261125_195910_1.jpg` | unclear: red blade in front of enemy; e0 is a blue scabbard |
| `live_20261125_195958_8.jpg` | unclear: no drawn own blade visible, blue line on enemy may be a scabbard |
| `live_20261125_200207_5.jpg` | unclear: own blade not visible (own guess was killfeed text) |
| `live_20261125_200225_1.jpg` | unclear: own sword partly off-screen |
| `live_20261125_200233_2.jpg` | no blade clearly visible |
| `live_20261125_200258_7.jpg` | unclear: red-wrapped scabbard/hilt only, protected from combat |
| `live_20261125_200306_5.jpg` | unclear: hilt only (take hold of the sword) |
| `live_20261125_200359_2.jpg` | unclear: no own sword or ghost visible |
| `live_20261125_200434_8.jpg` | unclear: own blade not visible |
| `live_20261125_200442_9.jpg` | unclear: safe zone, held red scabbard |
| `live_20261125_200614_7.jpg` | unclear: red patch on the close enemy, not clearly my blade |
| `live_20261125_200620_2.jpg` | unclear: hilt / scabbard only (take hold of the sword) |
| `live_20261125_200624_2.jpg` | unclear: own guess was on the enemy's chest; enemy guesses were snow / a sheathed hilt |
| `live_20261125_200707_7.jpg` | unclear: own guess on an enemy's arm, own blade not visible |
| `live_20261125_200801_4.jpg` | unclear: own blade not visible |
| `live_20261125_200932_5.jpg` | unclear: own blade not visible; enemy guesses were hair / an item |
| `live_20261125_201106_4.jpg` | unclear: tiny red sliver |
| `live_20261125_201110_5.jpg` | unclear: own blade not visible |
| `live_20261125_201114_6.jpg` | unclear: own blade not visible |
| `live_20261125_201231_3.jpg` | unclear: own blade not visible; enemy blade too short to be sure |
| `live_20261125_201315_7.jpg` | unclear: tiny red sliver |
| `live_20261125_201440_4.jpg` | unclear: own character seen from behind, no blade visible |
| `live_20261125_201625_2.jpg` | unclear: tall red object, can't tell blade or scabbard |
| `live_20261125_201636_5.jpg` | unclear: own blade and an enemy blade overlap |
| `live_20261125_201652_8.jpg` | unclear: own blade not visible |
| `live_20261125_201701_1.jpg` | unclear: own blade not visible; far enemy blade hilt end unclear |
| `live_20261125_201714_7.jpg` | unclear: own blade barely visible |
| `live_20261125_201729_7.jpg` | unclear: tiny red sliver |
| `live_20261125_201733_7.jpg` | unclear: own blade not visible |
| `live_20261125_201746_2.jpg` | unclear: own blade not visible |
| `live_20261125_201830_7.jpg` | unclear: tiny red sliver |
| `live_20261125_201834_8.jpg` | unclear: tiny red sliver |
| `live_20261125_201847_0.jpg` | unclear: dark greyscale frame, own blade not visible |
| `live_20261125_201855_9.jpg` | unclear: own character in view from behind, no blade visible |
| `live_20261125_201900_8.jpg` | unclear: tiny red sliver |
| `live_20261125_201942_5.jpg` | unclear: blade between two dark ends (picking up the sword), hilt end unclear |
| `live_20261125_202002_7.jpg` | unclear: tiny red sliver |
| `live_20261125_202026_9.jpg` | unclear: own character in view from behind, no blade visible |
| `live_20261125_202031_0.jpg` | unclear: tiny red sliver |
| `live_20261125_202051_1.jpg` | unclear: hilt only (take hold of the sword) |
| `live_20261125_202055_1.jpg` | unclear: own character in view from behind |
| `live_20261125_202059_3.jpg` | unclear: own character in view from behind |
| `live_20261125_202103_3.jpg` | unclear: no drawn blade visible |
| `live_20261125_202123_5.jpg` | unclear: greyscale close fight, can't tell whose blade |
| `live_20261125_202152_6.jpg` | unclear: tiny red sliver |
| `live_20261125_202156_6.jpg` | unclear: red blade on an enemy, can't tell whose |
| `live_20261125_202217_7.jpg` | unclear: own character in view from behind |
| `live_20261125_202233_4.jpg` | unclear: own character in view from behind (safe zone) |
| `live_20261126_011206_5.jpg` | unclear: own character in view from behind (safe zone) |
| `live_20261126_011222_6.jpg` | unclear: solid dark-armoured figure in front of the camera (you in third person or an enemy?) |
| `live_20261126_011230_7.jpg` | unclear: tiny red sliver |
| `live_20261126_011234_9.jpg` | unclear: blade held by the solid dark-armoured figure (you in third person or an enemy?) |
| `live_20261126_011251_4.jpg` | unclear: solid dark-armoured figure in front of the camera |
| `live_20261126_011255_4.jpg` | unclear: solid dark-armoured figure in front of the camera |
| `live_20261126_011303_5.jpg` | unclear: blade held by the solid dark-armoured figure |
| `live_20261126_011323_6.jpg` | unclear: own blade not visible |
| `live_20261126_011342_5.jpg` | unclear: tiny red sliver |
| `live_20261126_011414_6.jpg` | unclear: tiny red sliver |
| `live_20261126_011418_6.jpg` | unclear: own blade not visible |
| `live_20261126_011422_6.jpg` | unclear: tiny red sliver |
| `live_20261126_011426_6.jpg` | unclear: tiny red sliver |
| `live_20261126_011438_3.jpg` | unclear: own blade not visible |
| `live_20261126_011450_4.jpg` | unclear: own blade and scabbard overlap, staggered |
| `live_20261126_011458_5.jpg` | unclear: tiny red sliver |
| `live_20261126_011518_6.jpg` | unclear: tiny red sliver |
| `live_20261126_011526_7.jpg` | unclear: tiny red sliver |
| `live_20261126_011538_7.jpg` | unclear: tiny red sliver; e0 was killfeed text |
| `live_20261126_011555_4.jpg` | unclear: tiny red sliver |
| `live_20261126_011603_4.jpg` | unclear: tiny red sliver |
| `live_20261126_011615_5.jpg` | unclear: own blade not visible |
| `live_20261126_011619_5.jpg` | unclear: tiny red sliver |
| `live_20261126_011631_6.jpg` | unclear: own blade not visible; close enemy's blue item may be a scabbard |
| `live_20261126_011635_7.jpg` | unclear: tiny red sliver |
| `live_20261126_011643_7.jpg` | unclear: tiny red sliver |
| `live_20261126_011647_7.jpg` | unclear: solid dark-armoured figure in front of the camera |
| `live_20261126_011651_7.jpg` | unclear: tiny red sliver |
| `live_20261126_011703_8.jpg` | unclear: tiny red sliver |
| `live_20261126_011711_8.jpg` | unclear: tiny red sliver |
| `live_20261126_011800_6.jpg` | unclear: tiny red sliver |
| `live_20261126_011812_5.jpg` | unclear: own blade not visible |
| `live_20261126_011845_0.jpg` | unclear: tiny red sliver |
| `live_20261126_011940_5.jpg` | short red sliver near the aim dot, unsure |
| `live_20261126_012013_2.jpg` | own: tiny red mark only, unsure |
| `live_20261126_012034_4.jpg` | third-person armoured figure, no clear blade |
| `live_20261126_012038_4.jpg` | third-person armoured figure; red object looks like the scabbard |
| `live_20261126_012102_6.jpg` | third-person armoured figure, no clear blade |
| `live_20261126_012140_2.jpg` | own not visible; dark weapon near enemy unclear |
| `live_20261126_012144_2.jpg` | BladeNet enemy guesses rejected; own: short red sliver, unsure |
| `live_20261126_012158_0.jpg` | own: tiny red mark only, unsure |
| `live_20261126_012202_0.jpg` | no clear blade (Bokuden close, blade hidden) |
| `live_20261126_012210_0.jpg` | own: small dark-red mark, unsure |
| `live_20261126_012226_0.jpg` | third-person armoured figure, no clear blade |
| `live_20261126_012230_0.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205126_3.jpg` | third-person armoured figure; BladeNet enemy guess was a nameplate |
| `live_20261130_205130_2.jpg` | a desktop window covers the game view |
| `live_20261130_205135_3.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205139_3.jpg` | own: tiny red mark only, unsure |
| `live_20261130_205143_5.jpg` | third-person armoured figure; short red blade too small to place |
| `live_20261130_205147_5.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205159_6.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205203_6.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205207_8.jpg` | third-person armoured figure; red object may be the scabbard |
| `live_20261130_205211_8.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_205224_1.jpg` | no blade clearly visible |
| `live_20261130_205254_5.jpg` | own: dark blade in a very dark frame, unsure |
| `live_20261130_205258_5.jpg` | own: dark blade in a very dark frame, unsure |
| `live_20261130_205302_7.jpg` | own: dark blade in a very dark frame, unsure |
| `live_20261130_205319_8.jpg` | staggered; dark curved object at left unclear |
| `live_20261130_205349_0.jpg` | BladeNet enemy guess was a nameplate; own: tiny red mark only |
| `live_20261130_205353_1.jpg` | own: tiny red mark only |
| `live_20261130_205420_3.jpg` | two blades near Kojiro (red-glow one at right, pale one at left); unsure which is yours |
| `live_20261130_205509_6.jpg` | own: tiny red mark only |
| `live_20261130_205548_6.jpg` | own: only a clipped red edge at the left border |
| `live_20261130_205607_0.jpg` | own: tiny red mark only |
| `live_20261130_205619_2.jpg` | BladeNet enemy guess rejected; own: tiny red mark only |
| `live_20261130_205638_8.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_210509_1.jpg` | main menu with a desktop window over it |
| `live_20261130_210519_5.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_210523_5.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_210527_6.jpg` | pause menu, third-person armoured figure |
| `live_20261130_210536_1.jpg` | tiny vertical mark near Asakura, unsure whose |
| `live_20261130_210548_1.jpg` | BladeNet own guess was the red scabbard; own blade not clearly visible |
| `live_20261130_210556_1.jpg` | red swing trail near Tokugawa, not a clear blade |
| `live_20261130_210604_2.jpg` | own: tiny mark only |
| `live_20261130_210629_3.jpg` | third-person view in safe zone; BladeNet enemy guess rejected |
| `live_20261130_210633_4.jpg` | scoreboard covers the view |
| `live_20261130_210637_4.jpg` | own: tiny mark only |
| `live_20261130_210641_4.jpg` | own: tiny red mark only |
| `live_20261130_210645_5.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_210649_7.jpg` | own: only the hilt in hand visible |
| `live_20261130_210701_7.jpg` | third-person armoured figure; BladeNet enemy guess was the torii |
| `live_20261130_210705_8.jpg` | own: tiny red mark only |
| `live_20261130_210714_4.jpg` | main menu; distant figures too small |
| `live_20261130_210718_5.jpg` | main menu with red damage overlay |
| `live_20261130_210723_7.jpg` | third-person view in safe zone; red bar is the scabbard |
| `live_20261130_210741_0.jpg` | main menu; distant figures too small |
| `live_20261130_210745_0.jpg` | main menu; distant figures too small |
| `live_20261130_210755_2.jpg` | own: tiny red mark only |
| `live_20261130_210759_2.jpg` | no clear blade |
| `live_20261130_210807_3.jpg` | third-person armoured figure, no clear blade |
| `live_20261130_210811_3.jpg` | own blade blurred inside a swing trail |
| `live_20261130_210835_4.jpg` | own: tiny mark only |
| `live_20261130_210843_5.jpg` | own: tiny mark only; Katakura's long weapon not labelled |
| `live_20261130_210853_6.jpg` | third-person armoured figure; BladeNet guess was in the sky |
| `live_20261130_210905_8.jpg` | own blade blurred inside a swing trail |
| `live_20261130_210925_3.jpg` | own: tiny mark only |
| `live_20261130_212110_6.jpg` | safe zone, sword sheathed (red bar is the scabbard) |
| `live_20261130_212135_4.jpg` | own blade not visible |
| `live_20261130_212147_8.jpg` | own: tiny mark only |
| `live_20261130_212151_8.jpg` | thin blade at Raijin's hand, unsure whose |
| `live_20261130_212155_8.jpg` | blade starting at Raijin's hand, unsure whose |
| `live_20261130_212208_4.jpg` | own: tiny mark only |
| `live_20261130_212220_5.jpg` | own blade not visible |
| `live_20261130_212224_6.jpg` | own blade not visible |
| `live_20261130_212228_7.jpg` | own: tiny mark only |
| `live_20261130_212253_4.jpg` | own: small red mark only |
| `live_20261130_212305_5.jpg` | vertical dark bar over Musashi unclear; own not visible |
| `live_20261130_212314_7.jpg` | own: tiny mark only |
| `live_20261130_212411_4.jpg` | own blade not visible |
| `live_20261204_194603_0.jpg` | main menu with the launcher window over it |
| `live_20261204_194606_9.jpg` | main menu with the launcher window over it |
| `live_20261204_194652_6.jpg` | own: tiny mark only |
| `live_20261204_194721_9.jpg` | launcher window covers the view |
| `live_20261204_194726_0.jpg` | launcher window covers the view |
| `live_20261204_194742_1.jpg` | own: tiny mark only |
| `live_20261204_194758_2.jpg` | own: small pink mark, unsure |
| `live_20261204_194847_1.jpg` | third-person armoured figure; BladeNet guess was on the helmet |
| `live_20261204_194855_2.jpg` | third-person armoured figure, no clear blade |
| `live_20261204_194903_5.jpg` | victory screen, sword sheathed |
| `live_20261204_195023_6.jpg` | own blade not visible |
| `live_20261204_195027_7.jpg` | own: tiny mark only |
| `live_20261204_195031_7.jpg` | "take hold of the sword": hilt only; BladeNet enemy guess was a nameplate |
| `live_20261204_195035_7.jpg` | third-person view in safe zone |
| `live_20261204_195040_9.jpg` | sword sheathed (scabbard only) |
| `live_20261204_195045_0.jpg` | own blade not visible |
| `live_20261204_195048_9.jpg` | own blade not visible |
| `live_20261204_195053_0.jpg` | "take hold of the sword": hilt only |
| `live_20261204_195057_0.jpg` | "take hold of the sword": hilt only |
| `live_20261204_195103_4.jpg` | third-person dark view; BladeNet enemy guess was a string light |
| `live_20261204_195107_4.jpg` | own blade not visible |
| `live_20261204_195111_4.jpg` | BladeNet enemy guess was a lantern; pale object at bottom right unclear |
| `live_20261204_195115_4.jpg` | "take hold of the sword": hilt only |
| `live_20261204_195119_5.jpg` | "take hold of the sword": hilt only |
| `live_20261204_195123_5.jpg` | own blade not visible |
| `live_20261204_195136_0.jpg` | own blade not visible |
| `live_20261204_195145_6.jpg` | own blade not visible |
| `live_20261204_195149_6.jpg` | blurry: blue trail and short red mark, unsure |
| `live_20261204_195157_6.jpg` | BladeNet enemy guess rejected; own blade not clear |
| `live_20261204_195229_3.jpg` | own blade not visible |
| `live_20261204_195235_7.jpg` | blue trail only, no clear blade |
| `live_20261204_195251_4.jpg` | own blade not visible |
| `live_20261204_195305_0.jpg` | own: small faint mark only |
| `live_20261204_195318_1.jpg` | own: faint short mark only |
| `live_20261204_195342_1.jpg` | own: faint short red mark only |
| `live_20261204_195402_8.jpg` | own blade not visible |
| `live_20261204_195411_0.jpg` | ghosted third-person view, no blade |
| `live_20261204_195419_0.jpg` | own: short dark-red mark only |
| `live_20261204_195435_1.jpg` | dark long object looks sheathed (calm draw) |
| `live_20261204_195519_6.jpg` | own: small mark only |
| `live_20261204_195527_9.jpg` | "take hold of the sword"; short red mark and BladeNet enemy guess unclear |
| `live_20261204_195532_1.jpg` | third-person view; thin line held downward unclear |
| `live_20261204_195610_4.jpg` | own blade not visible |
| `live_20261204_195626_5.jpg` | own: small red mark only |
| `live_20261204_195630_5.jpg` | third-person dark view, no clear blade |
| `live_20261204_195647_0.jpg` | own: tiny mark only |
| `live_20261204_195652_2.jpg` | grey frame, own blade not visible |
| `live_20261204_195701_1.jpg` | own: tiny mark only; BladeNet enemy guess was a nameplate |
| `live_20261204_195710_6.jpg` | own: very faint line only |
| `live_20261204_195819_9.jpg` | own: very faint line only |
| `live_20261204_195823_9.jpg` | own blade not visible |
| `live_20261204_195827_9.jpg` | third-person dark view, no clear blade |
| `live_20261204_195832_0.jpg` | own: faint short line only |
| `live_20261204_195840_5.jpg` | "take hold of the sword": hilt only; BladeNet enemy guess was a blue trail |
| `live_20261204_195916_2.jpg` | own: tiny mark only |
| `live_20261204_195930_5.jpg` | third-person dark view, no clear blade |
| `rec1124_w00488.jpg` | own: glowing blade top and the hilt are separated by a gap (behind trees?); hilt position unsure |
| `self_session_20261125_195556_002760.jpg` | own: tiny mark only |
| `self_session_20261125_195556_003480.jpg` | tiny marks near Uchida, unsure |
| `self_session_20261125_195556_004044.jpg` | own: tiny pale mark only |
| `self_session_20261125_195556_005676.jpg` | BladeNet enemy guess (blue streak at Fujita) unclear |
| `self_session_20261125_195556_005796.jpg` | BladeNet enemy guess (dark line near Uchida) unclear |
| `self_session_20261125_195556_006552.jpg` | own: thin pale line going into the scabbard (drawing), unsure |
| `self_session_20261125_195556_006588.jpg` | own: thin pale line going into the scabbard (drawing), unsure |
| `self_session_20261125_195556_006624.jpg` | own: thin pale line going into the scabbard (drawing), unsure |
| `self_session_20261126_011156_002304.jpg` | own guess was the health bar; a red blade lies far left on the ground, not clearly mine |
