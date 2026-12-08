# Fighter pose model: labelling guide and plan for the full set (Prompt 3, tasks 3a and 3b)

Written 1 Dec 2026. The scripts are in `pose/`. Training on your labels, the held-out evaluation
and the comparison with BladeNet are task 3c, in a later session.

## What the model learns

YOLO26n-pose with 9 box classes and 7 keypoints (design 4.2, 0d, 0e and 0f):

| Box class | What it is | Keypoints used |
| --- | --- | --- |
| `fighter_katana`, `fighter_katana_dual`, `fighter_katana_iai`, `fighter_tachi`, `fighter_tachi_onehand`, `fighter_tanto` | a fighter (player or NPC, you included), labelled by the blade they hold. This is the 6-way blade-type classifier | all 7 |
| `fighter_unknown` | a fighter whose blade you can't see or can't name, or who is unarmed (after a tanto throw, unequipped, death animation) | all 7 |
| `thrown_tanto` | a tanto in flight (TANTO OUTLINE on) | hilt, tip |
| `landed_tanto` | a tanto lying on the ground | hilt, tip |

Keypoints, in this order: `head`, `chest`, `hips`, `left_hand`, `right_hand`, `hilt`, `tip`.
`left_hand` and `right_hand` are the character's own left and right hands, not the left or right
side of the screen. For someone facing you, their right hand is on your left. `flip_idx [0,1,2,4,3,5,6]`
depends on this.

### Outfits, head items and blade skins (game notes, "Cosmetics")
- **Class = blade type, never colour.** Skins make a katana red, green, purple, orange, dark blue or striped,
  and a tachi silver, red or a pine branch (Evergreen). Tell the type from length, curve, one or two hands, two
  blades (dual) or the short tanto. If only the colour tells you, use `fighter_unknown`.
- **Evergreen** (pine branch): label it like a blade. `hilt` = where the hand holds it, `tip` = the far end.
- **Candy Cane** (striped stick): the same. `tip` = the end of the stick.
- **Box:** hats, helmets, crests, horns, ears and a pumpkin head are part of the head, so they go inside the box.
  The blade still stays out.
- **`head` point:** the centre of the head itself, not the top of a hat, crest or horns. On a wide straw hat
  it sits under the hat's middle; on a pumpkin head, at the pumpkin's centre.
- **Armour:** shoulder guards and the plated skirt are inside the box. `chest` and `hips` stay on the body's
  centre line, not on a shoulder guard.
- A red blade is not proof that it's yours: many enemy skins are red too.

## Is a COCO pose model any use on Roblox R15 bodies? Mostly not

I checked this on 1 Dec 2026 with `yolo26x-pose.pt`, the largest COCO pose model, at confidence 0.15:

- **Raw 1.4.4 clip** (`raw_20261201_193435.mkv`), 11 gameplay frames spread over the clip,
  each with 1 to 4 fighters in view: **3 detections in total.** One was your own character
  (conf 0.65); the other two were small, upright fighters (conf 0.20 and 0.29).
- **960-wide frames** (`data/blade_frames`), 24 frames from 6 sources (rec1124, rec1125, live
  25/11, live 30/11, self_session, clip): **5 detections**, all on upright fighters at mid
  distance (conf 0.22 to 0.68). No fighter in a fight pose, close up, dark or ghosted was found.
- On the 20-frame trial below, the pre-labeller got 4 fighter boxes from it.

Where it does fire, the body points it gives (head, shoulders, hips, wrists) sit roughly in the
right places. So `prelabel.py` keeps it as a hint, but **you label body points by hand on almost
every fighter.** The drawings are in `debug/pose_prelabel/pose_trial/`.

## What is pre-filled, and how good it is

| Keypoint | Pre-filled from | Expect |
| --- | --- | --- |
| hilt, tip | frames copied from `data/blade_frames`: **your own clicks** in `labels.json` | correct; add the box and body points |
| hilt, tip | all other frames: BladeNet, read like the coach does (whole frame plus close-ups at name tags), your own blade included (group 99) | sparse on raw 1.4.4 footage: in the final trial, 2 enemy blades and 4 of your blades in 6 raw frames. BladeNet was trained on 960-wide 1.4.2 frames. On legacy video: 3 enemy blades and 8 of yours in 10 frames |
| head, chest, hips, hands, box | COCO pose model, where it fires | rare (see above) |

Every pre-labelled box is `fighter_unknown`; you set the blade type. Blades with no box around
them get a group of their own, so you draw that fighter's box in the same group.

## Labelling with label_tool (recommended)

**`pose\label_tool.bat`** (or `pose\label_tool.bat data\pose_trial\frames`, or the **Pose labeller**
card under Label & train in the launcher, `akayuki.py`) opens
`pose/label_tool.py`, a small labeller made for this dataset (PySide6, runs on `.venv-live` or
`.venv-lab`). It reads and writes the same `.json` files as X-AnyLabeling, so you can switch
between the two at any time. It works one fighter at a time and always shows the next step in
big text at the top. The panel on the right lists the fighters in the frame and which points each
one has. What to label (which fighters, where each point goes) is the same as in the
X-AnyLabeling section below.

![label_tool on a real frame](img/label_tool_window.png)

For each fighter:
1. **Drag a box** around the whole body and head, **not** the blade.
2. **Pick the class** with a number key (table below).
3. **Click the points** in the order asked: head, chest, hips, left hand, right hand, hilt, tip
   (left and right are the character's own). Pre-labelled points show a yellow ring: Enter or S
   keeps them, a click puts the point where you clicked, and dragging adjusts it.
4. **N** goes to the next fighter. **Enter** marks the frame done and opens the next one.

Group IDs are set for you: new fighters get 1, 2, 3...; **M** makes the fighter yours (group 99,
the group your pre-labelled blade is already in). A pre-labelled blade with no box around it
shows a red **"needs a box"** ring. N highlights it, and the next box you draw goes to that blade's
group. A box drawn around a pre-labelled hilt joins that blade's group automatically. Right
after drawing, G moves the box to another group.

| Key | What it does |
| --- | --- |
| drag | box around a fighter (whole body + head, not the blade) |
| 1 2 3 4 5 6 7 | `fighter_katana`, `_katana_dual`, `_katana_iai`, `_tachi`, `_tachi_onehand`, `_tanto`, `_unknown` |
| T / L | `thrown_tanto` / `landed_tanto` (then only hilt + tip) |
| click | place the point asked for; **Shift+click** = hidden (saved as `difficult`, drawn hollow) |
| H | hidden: the next click places the point as hidden (or marks the ringed point hidden) |
| S / Enter | keep the ringed pre-labelled point, or skip a point you can't place (left out) |
| Backspace | undo the last step |
| Esc | stop this fighter (a box with no class keeps `fighter_unknown`) |
| M | this fighter is me (group 99) / not me |
| G | right after drawing: move the box to another group |
| N | next fighter (goes to a blade that needs a box first) |
| click a shape, drag | select; move a point; resize a box by an edge or corner; Ctrl+drag moves a whole box |
| 1-7 / T / L on a selected box | set its class and walk its points again |
| Delete / Shift+Delete | remove the selected shape / the whole fighter |
| Ctrl+Z | undo |
| **Enter** | **frame done**: saves and marks it checked, then the next frame |
| PgDn / PgUp | next / previous frame (saves changes, doesn't mark the frame done) |
| J | jump to the next frame that still needs you |
| A | show / hide the frames that are properly labelled (hidden by default) |
| X X | not gameplay: moves the `.jpg` and `.json` to `frames_skipped/` |
| wheel, right drag, F | zoom at the cursor, pan, fit |
| V | magnifier around the cursor on / off |
| F1 | all keys |

The tool writes a `.json` only when you changed something, or when you press Enter on a frame
that isn't done yet. A frame with nothing to fix becomes done with Enter (top-level
`"checked": true`), and flipping through frames with PgDn writes nothing. The bottom line shows
"18 / 600 properly labelled". If a blade still has no
box, the first Enter warns you; press Enter again to finish anyway (those points stay out of
the dataset). Rectangles are saved as 2 corners, or as 4 if the file came from X-AnyLabeling;
both build the same labels (checked with `tests/verify/label_tool_check.py`, which labels a copy
of the trial set with scripted clicks and keys).

**Which frames you see, and in what order.** Frames that are properly labelled are hidden: marked
done (Enter, or saved after pre-labelling, the way `build_dataset.py` counts them) and with no
errors. The rest come most-attention-first, and the side panel says why each frame is there:
1. a `.json` that can't be read (for example zero bytes after a crash; restore it with
   `git checkout -- <file>`);
2. frames marked done that still have an error: a blade or points without a box (left out of the
   dataset), two boxes or two of the same point in one group, an unknown label, a box with no size
   or outside the image, a tanto with body points;
3. frames not done yet, most work first: each fighter box counts 3 plus 1 per point still missing
   (unchecked pre-fills such as the "claude 90%" box + head rank high), a blade without a box 2, an
   unsure BladeNet blade (below 0.70) 1, and a frame with nothing pre-labelled 0.5.

The order is worked out when the tool opens; frames you finish stay where they are until the next
start. A shows everything (properly labelled frames last); `--all` and `--by-name` do the same
from the command line. Each save is flushed to disk before it replaces the old file, so a freeze
right after a save can't leave a zero-byte `.json` (that happened once, on 7 Dec 2026).

## Labelling by hand

**Tool: X-AnyLabeling 4.3.4** (free, runs locally, reads and writes the LabelMe JSON that
`prelabel.py` writes). Installed 2 Dec 2026: the Windows **CPU** build
(`X-AnyLabeling-v4.3.4-Windows-CPU-Setup.exe`, SHA-256 checked against the release's
SHA256SUMS.txt), per user, no admin, in `%LOCALAPPDATA%\Programs\X-AnyLabeling`, outside both
venvs. CPU because our pre-labels come from `prelabel.py`; the CUDA builds only speed up
X-AnyLabeling's own auto-label models. Uninstall: Windows Settings > Apps > X-AnyLabeling.
Checked here on the 20 trial frames: the pre-labels open, and its save format (rectangles as 4
corners, a top-level `"checked"`) builds the same YOLO labels as the pre-label files.

1. Open it with **`pose\label.bat`** (or `pose\label.bat data\pose_trial\frames`): it opens
   `data/pose/frames` with `pose/labels.txt` as the label list (names are picked, not typed; other
   names are refused), doesn't copy images into the `.json` (`--nodata`) and doesn't update
   itself. Each image opens with its `.json` pre-labels. Opening and flipping through frames saves
   nothing; auto-save (on by default) only saves a frame you changed.
   A worked example on a real frame: [img/pose_label_example.png](img/pose_label_example.png).
2. For **every fighter whose body is at least about half visible**, you included:
   - a **rectangle** around the whole body including the head, without the blade, labelled with
     the blade type (`fighter_katana` ... `fighter_unknown`);
   - **points** `head` (centre of the head), `chest` (centre of the torso between the shoulders),
     `hips` (centre of the pelvis), `left_hand`, `right_hand` (centre of each hand), `hilt`
     (where the blade meets the guard) and `tip` (end of the steel, **not** the trail);
   - put the **same Group ID** on the rectangle and all of its points (the label dialog has a
     Group ID field). Each fighter gets its own number; your own blade's pre-label uses 99;
   - a point that is hidden but whose place you can judge (behind the body, inside a blur):
     place it and tick **difficult**. If you can't judge it, leave the point out.
   - Dual wield: hilt and tip of the blade in the **right** hand only.
3. Tantos: a `thrown_tanto` or `landed_tanto` rectangle with `hilt` and `tip` points in the same group.
4. **Save every frame with Ctrl+S, even when you changed nothing**, or set its Status (bottom
   left) to **Passed** (Ctrl+Alt+K toggles it). A frame counts as labelled once its `.json` has
   been saved after pre-labelling or is marked Passed. Ctrl+Shift+D jumps to the next frame that
   isn't marked yet. After the first 5 frames, run
   `.venv-lab\Scripts\python pose\build_dataset.py` and check that it reports 5 labelled frames,
   the boxes you drew and no warnings.
5. A frame that isn't gameplay (menu, desktop, loading screen, white flash): move its `.jpg` and
   `.json` to `data/pose/frames_skipped/`. The sampler already drops death screens, white
   flashes and the M menu. The menu check is a template of its AKAYUKI logo
   (`assets/templates/menu_logo.png`): on the raw clip it scored 1.0 on the menu frames
   (3180-3450) and at most 0.26 elsewhere. It has never seen a menu in 960-wide legacy video,
   so look out for menus there.
6. Skip fighters smaller than about 20 pixels tall (2560-wide frames). They are too small to label
   reliably, and the live detector reads them through the crop around the opponent anyway.

**How long:** this is an estimate, not a measurement. A fighter with a box and 7 points takes
about 30 to 60 s, and most frames have 2 to 3 fighters (you plus an opponent, and bystanders in
the main arena). That is roughly 1.5 to 2 minutes per frame, or **15 to 20 hours for 600 frames**:
several evenings, as the gap report expected. Time your first 20 frames and rescale.

## Plan for the full set (600 frames)

1. **Record raw footage** with `bench/record_raw.py` (native resolution, game 1.4.4,
   fixed settings in `meta.json`). Cover: the main arena, the beginners arena and the PvE arena;
   day, night and fog; many outfits; **Christmas skins (only until 25 Dec)**; all 6 blades, with
   tanto throws and landed tantos; lock-on and free mode. Add tags to each clip's `meta.json`,
   e.g. `"tags": ["christmas", "main arena", "day", "tanto"]`. `record_raw.py --tags` writes
   them for you.
   Disk: a lossless 2-minute clip is about 8-10 GB, and 67 GB is free. For labelling footage, let
   the recorder shrink it straight away:
   `.venv-live\Scripts\python bench\record_raw.py --shrink crf14 --drop-raw --tags christmas night`
   keeps only a near-lossless copy, measured at 1.95 GB for 2 minutes and about 100 s of CPU
   encoding after you stop. The lossless original is deleted only if the copy has the same frame
   count and decodes. Leave out `--drop-raw` for clips meant for the replay bench, which needs
   lossless footage.
2. **Sample:** `.venv-lab\Scripts\python pose\sample_frames.py --n 600 --blade-frames 100 --want christmas=80 tanto=40`
   (frames: about 0.66 MB each at 2552x1432, so about 0.4 GB). The held-out session
   `20261126_011156` and its BladeNet frames are always left out. Legacy 960-wide session videos
   are scanned too; leave them out once you have enough raw footage with
   `--videos "data/video/raw_*.mkv" "data/video/ext_*.mp4"` (quotes keep the `*` for the script,
   which expands it itself, so it works in PowerShell). The pro clips (`data\video\ext_*`) are in
   the default set and upscaled to 2560 wide; `--no-external` leaves them out. Sampling again
   over an existing set needs `--force`, which replaces it: only do that before you label.
3. **Pre-label:** `.venv-lab\Scripts\python pose\prelabel.py` (about 0.2 s per frame), then look
   at `debug/pose_prelabel/pose/_contact_sheet.jpg`.
4. **Label** as described above.
5. **Task 3c (next session):** `pose\train.py` (lab) → `models/fighter_v1/`;
   `pose\export.py onnx` (lab) and `pose\export.py engine` (live) → FP16 engine; evaluate on
   `data/heldout` against BladeNet (tip within 10 px), with a config switch so BladeNet stays the
   default unless the new model wins.

## Other people's footage

Any `.mp4` or `.mkv` works: unedited gameplay, HUD visible, not mirrored, ideally 1080p or more
from the original file (not a YouTube download). Put it in `data\video\ext_<who>_<what>.mp4`
with a `.meta.json` next to it (`game_version`, `control_mode`, `tags`, or "unknown"). The
sampler then takes it by default (a clip without `.meta.json` is skipped with a note) and
Lanczos-upscales its saved frames to 2560 wide (`--upscale-external`, 0 = off), so fighters have
their live size in the 640 crops. Checked 2 Dec on all 6 pro clips: the gameplay check reads them
(4-23 menu/death frames dropped per YouTube clip), and 24 sampled 640x360 frames came out 2560x1440.
AI super-resolution is not used, because it invents blade edges.

Added 2 Dec 2026 (a pro's clips, shared with permission; settings unknown; the render and Medal
clips are game 1.4.3):

| File | Size | Use |
| --- | --- | --- |
| `ext_pro_render_1080p60.mp4` | 1920x1080, 60 fps, 15 Mbit/s, 23 s | good; exported from an editor (94 near-repeated frames and a doubled name tag): skip frames where blades look doubled |
| `ext_pro_medal_20261130_720p60.mp4` | 1280x720, 60 fps, 10 Mbit/s, 9 s | good |
| `ext_pro_yt0..3_360p.mp4` | 640x360, 22.5-30 fps, 0.24-0.5 Mbit/s, 1-7 min; yt0 "Katana vs Iai 2" and yt1 "KATANA vs IAI 1" = game 1.4.0, yt2 "Ya" and yt3 "Ya 2" = game 1.4.1 | YouTube downloads: day/fog/pink maps and new outfits (good variety), but blades are a few pixels wide. Body points are fine; label blade tips only where you can see them. Ask the pro for the original files if they have them |

Take frames from the two good clips with
`--want 1920x1080=8 1280x720=4`: they are short, so the variety rule otherwise prefers the long
YouTube clips. The gameplay check lets Roblox's own Esc menu through (seen once in yt0): skip
such frames when labelling.

## Scripts

| Script | Env | What it does |
| --- | --- | --- |
| `pose/sample_frames.py` | lab | picks varied gameplay frames → `data/pose/frames/`, `sample.json` |
| `pose/prelabel.py` | lab | BladeNet / `labels.json` hilt+tip, COCO pose hints → `<frame>.json`, drawings in `debug/pose_prelabel/` |
| `pose/build_dataset.py` | lab | your labels → YOLO pose dataset: whole frames plus native 640 crops around fighters (design 4.3), val = 1 in 5 recording blocks of 20 s |
| `pose/dataset.yaml` | | `kpt_shape [7,3]`, `flip_idx [0,1,2,4,3,5,6]`, the 9 classes |
| `pose/train.py` | lab | fine-tunes `weights/yolo26n-pose.pt` at 640 → a new `models/fighter_v<k>/` (never overwrites) |
| `pose/export.py onnx` | lab | `.pt` → ONNX with the NMS-free head (`[1, 300, 27]`), plus PyTorch reference outputs |
| `pose/export.py engine` | live | ONNX → FP16 TensorRT engine, compared with PyTorch, latency p50/p95 |

## The 20-frame dry run (1 Dec 2026)

`data/pose_trial/` (71 MB): 20 frames (6 raw 1.4.4, 10 from `session_20261130_212108.mp4`,
4 labelled BladeNet frames) → pre-labels → dataset with pre-labels as if checked (22 train /
2 val images) → 1 training epoch (7 s, lab) → FP16 ONNX (lab) → TensorRT engine (live). The
mAP of this run is 0 and means nothing: there are only 4 pre-labelled boxes.

What the export check showed (TensorRT 11.5.0.63, RTX 4070 SUPER, Python 3.13):
- **TensorRT 11 has no FP16 builder flag** (weak typing is gone). The engine is built from an
  FP16 ONNX as a strongly typed network: input `images [1,3,640,640]` float16, output
  `output0 [1,300,27]` float32. Engine 47 MB, about 1.5 to 2.5 minutes to build.
- **Engine vs PyTorch**, checked with the trained COCO `yolo26n-pose.pt` (the 1-epoch model gives
  no detection above 0.1): 3 of 3 detections above 0.1 matched, boxes within 6.1 px, keypoints
  within 4.1 px (640 input pixels), scores within 0.10. An FP32 TensorRT engine was off by the
  same amounts (score 0.105, keypoints 4.06 px), so that gap is PyTorch vs TensorRT, not FP16.
  Re-check it on `fighter_v1` in task 3c, since a 0.10 score shift matters near the 0.30 threshold.
- **Bug found and fixed:** copying the input on PyTorch's stream while TensorRT ran on another
  one made the engine read the previous frame's input. Both now run on one stream.
- **Latency** at batch 1 (copy in, run, sync, from Python; not the replay bench): p50 1.5 to
  4.6 ms, p95 2.3 to 6.5 ms over 8 runs of 300 (fighter and COCO engines). It varies with what else is using the GPU. Measure it
  on the replay bench in task 3c / Prompt 10 before relying on it.

Ultralytics is kept from auto-installing packages and from sending usage analytics in all of
these scripts. That is set in the process only; your Ultralytics `settings.json` is unchanged.
