# Studio recreation: checklist (design section 13, Prompt 9)

Work top to bottom. Each step says what "done" looks like. Commands run from the project folder.
Everything in `studio/` runs on `.venv-live` (3.13) and `.venv-lab` (3.15); training needs `.venv-lab`.

Files: `studio/lua/*.lua` (the Luau, the source of truth), `studio/framecode.py` (barcode v2),
`studio/synth_capture.py`, `studio/overlay_check.py`, `studio/synth_dataset.py`,
`studio/make_swing_library.py`, `studio/compare_abcd.py`. Tests: `tests/verify/framecode.py` (test 20,
v2), `tests/verify/t22_synth_pipeline.py`.

Rules that stay on: private place, never published; no Akayuki assets copied or extracted (generic
look-alikes only); synthetic frames are for pretraining only.

---

## 0. Already done in your open Studio place ("Place1", 2 Dec 2026)

Claude built these through Studio MCP. Nothing else in the place was touched (it was the empty
Baseplate template):

| What | Where |
| --- | --- |
| Barcode encoder (v2) | `ReplicatedStorage.SynthCode` (ModuleScript) |
| Seed swing library (300 rows, marked SEED) | `ReplicatedStorage.SwingLibrary` (ModuleScript) |
| 6 generic blade models | `ReplicatedStorage.Blades`: Katana, KatanaDual, KatanaIai, Tachi, TachiOneHand, Tanto (rebuilt 4 Dec evening in the "detailed" style) |
| Duel clothing (4 Dec evening) | `ReplicatedStorage.DuelOutfit` (ModuleScript); test-hook attributes Claude set were cleared again |
| Outfit builder (reviewed) | `ServerScriptService.OutfitBuilder` (Script) |
| Synth driver (reviewed) | `StarterPlayer.StarterPlayerScripts.SynthDriver` (LocalScript) |
| ~~Plain test arena~~ | `Arena0_Test` / `Weather.TestSnow`: removed 4 Dec, replaced by the 4 arenas below |
| Lighting | added `Atmosphere` and `ColorCorrectionEffect` (there were none) |
| Settings | `Players.CharacterAutoLoads = false`, `Workspace.StreamingEnabled = false` |

Added 4 Dec (duel trainer and training grounds, section 12 below):

| What | Where |
| --- | --- |
| 4 arenas with scenery (rebuilt 4 Dec, second pass, to match your footage) | `Workspace.Arenas.Arena1_Plain`, `Arena2_PlainNight`, `Arena3_Shrine`, `Arena4_Orchard` (x = 700, 1100, 1500, 1900, ground at y = 2 above your template Baseplate, which is untouched), snow terrain around each, a frozen pond in the orchard |
| Snow | `Workspace.Weather.Snow_Plain`, `Snow_PlainNight`, `Snow_Shrine`, `Snow_Orchard` |
| Lighting | added a `Sky` and `Terrain.Clouds`; Atmosphere / ColorCorrection set to an overcast look |
| Label kit (shared by SynthDriver and the trainer) | `ReplicatedStorage.LabelKit` |
| Duel trainer | `ReplicatedStorage.DuelConfig`, `DuelFighter`, `DuelCombat`, `DuelBot`, `DuelHud` (ModuleScripts), `StarterPlayerScripts.DuelClient` (LocalScript), `ServerScriptService.ModeServer` (Script) |
| Settings | `StarterPlayer.EnableMouseLockOption = false` (Shift is the dash); workspace attribute `AkaMode = "Duel"` |

Checked in Studio: the Luau encoder gives the same 576 bits as Python for 61 of 61 labels; Play mode
runs with no errors (48 outfits built); the live barcode decodes in Python; over 1200 frames / 29 clips
the labels go idle -> pull-back -> arc, tti falls one frame per frame and ends at 0, no frame gaps.
**Not** checked (the MCP screenshot shows no 3D in Play mode): how anything looks on screen. That is
steps 6-8 below.

- [ ] **Save the place now** (it is unsaved): File > Save to File As... e.g.
      `data\synth\AkayukiSynth.rbxl` (`data/` stays out of git). Never "Publish to Roblox".
- [ ] To reinstall the scripts later from the repo (after `make_swing_library.py` or an edit):
      run `.venv-lab\Scripts\python studio\serve_lua.py`, then paste `studio\lua\InstallFromDisk.lua`
      into View > Command Bar. Done when Output prints `InstallFromDisk: ...` with 14 scripts (Cosmetics added 7 Dec).
      (Tested through Studio MCP; not tested from the Command Bar itself. If it says HTTP requests are
      not allowed, ask Claude to install through MCP instead.)

## 1. GPU (before any long run)

The 3 hard-freezes on 30 Nov ("GPU is lost") were a **loose GPU power connector** (found by you,
4 Dec), not the NVIDIA driver. No driver rollback needed.

- [ ] Power connector on the GPU seated firmly (done, 4 Dec).
- [ ] Optional: a GPU log while the long runs go, in case anything happens again:

```powershell
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,memory.used,pstate,clocks_throttle_reasons.active --format=csv -l 1 -f debug\gpu_log.csv
```

## 2. Arenas (13.1 step 1, 2-3 h)

Built 4 Dec by `studio/lua/WorldBuilder.lua` (original shapes in the footage's style: open snowy
plain, tumbled-cube trees, castle and halls, faceted mountains; re-run it to rebuild, fixed seed).
What is left for you: compare with your footage and adjust.

- [ ] 3-4 flat arenas in `Workspace.Arenas` (snow terrain, torii-like gates, stone lanterns, blocky
      cherry trees, fences), each a Model or Folder with two parts **named `SpawnA` and `SpawnB`**.
      Up to 8 arenas (the arena id is 3 bits). Generic shapes only.
- [ ] Make SpawnA / SpawnB and any other invisible helper parts `Transparency = 1` and
      **`CanQuery = false`** (otherwise they hide keypoints from the visibility ray).
- [ ] Snow `ParticleEmitter`s under `Workspace.Weather` (their parts `CanQuery = false`).
- [x] Delete `Workspace.Arenas.Arena0_Test` and `Workspace.Weather.TestSnow` when yours exist (done by WorldBuilder).
- [ ] Done when: a Play-mode screenshot next to a real 1.4.4 screenshot is hard to tell apart at a glance.

## 3. Blades: all 6 types (13.1 step 2, 30 min)

13.1 lists only a katana; the game has 6 blades and the detector's class is the blade type
(`fighter_katana` ... `fighter_tanto`, pose/dataset.yaml). `ReplicatedStorage.Blades` has one generic
model each (`studio/lua/BladeBuilder.lua`; re-run it to rebuild).

- [ ] Compare each with your footage and adjust by eye: sizes from game_notes where known (katana 3.0,
      tachi 3.35 studs); **guesses** you must check: tanto length (1.1), the guard sizes, the red trail
      colour and length, the tanto outline colour (white). Dual blades: two katanas, labels use the
      right-hand blade only (your labelling guide). Iai: currently a katana with the same look.
- [ ] Keep in every model: `PrimaryPart = Handle`, pivot at the right-hand grip, blade along -Z,
      attachments `Hilt` (where the blade meets the guard), `Tip` (end of the steel, not the trail),
      `LeftGrip`, `TrailA`/`TrailB`, attributes `BladeId`, `TwoHanded`, `Dual`, `Length`.
- [ ] Done when: in Play mode the hilt / tip rings in the overlay (step 7) sit on the guard and the end
      of the steel for all 6 blades, and the trail looks like the real one.

## 4. Outfits (13.1 step 3, 30 min)

- [ ] Fill `SHIRTS`, `PANTS`, `HAIR`, `HATS`, `FACE` in `studio/lua/OutfitBuilder.lua` with catalog
      IDs you pick (kimonos, armour, plain clothes, masks; some Christmas items until 25 Dec), then
      reinstall (step 0). With empty lists the 48 rigs differ only in skin and clothes colour.
- [ ] Body proportions: `BODY = "classic"` (4 Dec, matched to your recording) gives every rig the
      blocky proportions, in Synth mode too (no scale variety any more). For more variety in the
      synthetic data set `BODY = "varied"` (the earlier body type and scales).
- [ ] Done when: Output says `OutfitBuilder: 48 outfits ..., 0 failed` and 40+ look distinct.

## 5. SwingLibrary (13.1 step 4)

- [ ] Now: the seed (arcs 50-170 ms from test 15, pull-backs 100-200 ms) is installed and marked SEED.
- [ ] When Prompt 6 writes your measured swings to `data\labels\swings.jsonl`:

```powershell
.venv-lab\Scripts\python studio\make_swing_library.py
```

      then reinstall (step 0). Done when `make_swing_library.py --check` says "from your labels" and its
      pull-back / arc ranges match your measured distribution.

## 6. Capture settings (13.1)

- [ ] Windows display scaling 100% (one GUI pixel = one screen pixel).
- [ ] Studio: File > Studio Settings > Rendering > Framerate cap 60; window maximised on the main monitor.
- [ ] **No other window over the Studio viewport** while capturing (the capture is a screen grab: a test
      run on 4 Dec caught the Claude window in its frames and was deleted).
- [ ] Nothing over the bottom-left corner of the 3D viewport (the barcode is there; the top-left corner
      is covered by Roblox's menu buttons in Play mode, so the design's top-left spot was moved).
- [ ] Workspace attributes (Properties panel > Attributes > +): `SynthTestPattern` (boolean),
      `SynthPaused` (boolean), `SynthSeed` (number, optional), `SynthCodeCorner` (string, optional "BL"/"TL").

## 7. The 13.7 checks before trusting the labels

- [ ] **Barcode round trip.** Set `SynthTestPattern = true`, press Play, then:

```powershell
.venv-live\Scripts\python studio\synth_capture.py --locate
```

      Done when it prints `60 of 60 grabs decoded to the known label exactly` and saves where the
      viewport is (`data\synth\capture.json`). Set `SynthTestPattern = false` afterwards.
      (The Luau-vs-Python half is already done: `tests\verify\framecode.py` checks 61 Studio-made
      vectors bit for bit.)
- [ ] **Short capture** (Play mode, test pattern off; Ctrl+C after ~1 minute):

```powershell
.venv-live\Scripts\python studio\synth_capture.py --target 3000
```

- [ ] **Overlay check on 50 frames** (design: within 2 px; boxes tight):

```powershell
.venv-live\Scripts\python studio\overlay_check.py data\synth\<run> --prev
```

      Open `debug\synth_overlay\<run>\contact_sheet.jpg` and a few single frames. Done when: in the
      6x close-up strip under each frame, the rings sit on the hands, the hilt (where the blade meets the
      guard) and the tip (end of the steel) **within 2 px** (the ring radius is 2 px); boxes fit the
      whole body + head, not the blade (your labelling rule). If the drawn hands sit where the grey
      crosses (previous frame) are, the hands lag one frame: build the dataset with `--shift-hands 1`.
      Check all 6 blade types appear (the script prints the counts).
- [ ] **Timing check.** The label side is automatic (overlay_check prints `0 problems`: phases
      idle -> pull-back -> arc, tti falls 16-17 ms per frame, ends at 0). The screen side is yours:

```powershell
.venv-live\Scripts\python studio\overlay_check.py data\synth\<run> --clip 12 --prev
```

      Done when, frame by frame through clip 12, `phase arc` appears on the first frame the blade
      starts its arc on screen, and `tti 0` is the frame the tip reaches the zone. (SynthDriver delays
      phase/tti by one frame because IK solves after the render step; this check confirms it.)
- [ ] **CRC rejection under 1%**: overlay_check prints the rate (clip switches are counted apart, they
      are deliberate). If it is higher: display scaling, a Studio overlay or tooltip over the corner,
      HDR, or a capture region off by a pixel (run `--locate` again).
- [ ] **Visibility sanity**: overlay_check prints how often the opponent's hand, hilt and tip are
      visible. If the opponent is mostly hidden behind your own fighter, compare the camera with a real
      screenshot and adjust `camOffset` in SynthDriver (x -0.5..1.5, height 2..3.5, back 7..11 studs).

## 8. Things only you can judge (review notes)

- [ ] Your fighter holds a guard; once this works, drive it with your recorded block motions (13.3).
- [ ] No name tags / HUD in the synthetic frames (the real ones have them); fine for pretraining,
      watch for it in run B's mistakes.
- [ ] Thrown / landed tantos (classes 7, 8) are not generated yet.
- [ ] Night clock times (ClockTime 0-24) give dark frames; drop them if the game has no night.

## 9. Generate 50,000 frames (13.1 step 7, ~15 min at 60 fps)

- [ ] GPU power connector seated (step 1); GPU log optional.
- [ ] Free disk space: look at the size of the 3000-frame test run's `raw` folder and multiply by ~17.
- [ ] Run (Studio in Play mode, test pattern off):

```powershell
.venv-live\Scripts\python studio\synth_capture.py --target 50000
```

- [ ] Done when: overlay_check on the run shows CRC rejection < 1% and 0 timing problems.

## 10. Build the dataset (same layout as pose/)

```powershell
.venv-lab\Scripts\python studio\synth_dataset.py data\synth\<run>
```

- [ ] Done when it prints the train / val image counts and box counts for all 6 blade classes;
      output in `data\synth\<run>\yolo\` (`kpt_shape [7, 3]`, `flip_idx [0, 1, 2, 4, 3, 5, 6]`).

## 11. Train and compare A/B/C/D (13.6, one evening)

- [ ] Hand-label the test set: 200 real frames from raw sessions (not the montage) in
      `data\pose_test\frames\` with the same labelling tool and format as `data\pose`. Never train on it.
- [ ] At least 400 reviewed real frames in `data\pose` (A uses 300, D 400).
- [ ] Check the inputs:

```powershell
.venv-lab\Scripts\python studio\compare_abcd.py --plan
```

- [ ] Then (GPU log optional):

```powershell
.venv-lab\Scripts\python studio\compare_abcd.py --synth data\synth\<run>\yolo
```

- [ ] Done when `models\synth_compare_v<k>\report.md` gives the verdict: keep the recreation only if
      **C beats A by at least 5 points of blade-tip accuracy within 10 px**. If not, look at run B's
      mistakes (lighting, outfits, blade look), fix those, and try again.
- [ ] The anticipation-net half of 13.6 waits for the Prompt 6 trainer (the synthetic clips are ready
      in `labels.jsonl`: zone, phase, tti_ms and keypoints per frame).

## 12. Duel trainer: fight the bot yourself (4 Dec)

A sparring trainer in the same place, built from the mechanics in docs/game_notes.md (6 blades,
mouse-steered cuts, slash / graze / stab, 20-segment blood bar, bleeding, poise and stagger, dashes,
kick, lock-on, wipe, Iai draw-cuts). It is a private practice tool in Studio; it sends nothing to the
real game. Everything runs on your client (bot, blades, hits).

**Second pass, matched to your footage** (`data/video/raw_20261202_190229__crf14.mkv` and the pro
render), after "this doesn't feel like the game at all":

| In the footage | Now in the trainer |
| --- | --- |
| The mouse moves an aim dot over the screen; the blade points at it; the camera turns only when the dot nears the edge (measured: dot moved 960 -> 1570 px with the view still; fast turn with the dot at 89 % of the width) | Cursor hidden and locked, aim dot (`DuelConfig.VIEW`), edge turn, lock-on turns the camera to the bot |
| Camera close behind you, your own body see-through | Camera 8.5 studs back (mouse wheel 4-16), body at 60 % transparency |
| Long reach, wide bright-red trail, scabbard on the hip | Arm reach 1.85, longer red trail, a scabbard on each blade's hip |
| Red blood mist; "Wounded / Severed / Killed X +XP" feed; limbs come off | Blood mist and drops; the same feed words (+8 / +25 / +200 XP, cosmetic); slashed limbs fall off, a lost right arm drops the blade |
| HUD: 20 dark squares, orange poise line, white dash bars, opponent name at the top, STREAK / BEST, red name tag | Same layout, own plain look |
| Open snowy plain, tumbled-cube trees (pink and snow-laden), multi-tier castle and halls, grey faceted mountains, overcast day / deep-blue night, pink petals in the air | WorldBuilder arenas above, lighting per arena (attribute `Look`), petals round the camera |

**Third pass, 4 Dec evening** (from `data/video/raw_20261204_181428__crf14.mkv`, 2 min, plus a key log
of the same 2 minutes: W/A/S/D, Shift x19, R x9, RMB x7, LMB x7, F x4, X x2, Q x2, Space x2, **E x0**):

| In the recording | Now in the trainer |
| --- | --- |
| Prompts over the blood bar: "Q lock on to draw" (sheathed, nothing locked), "E take hold of the sword", "calm draw" (X); at the top "Lock-on: looking for an opponent" / "Q lock on" (blade out, no lock), else the target's name | Same prompts and places (`DuelClient` ctx / top text) |
| You fought for 2 minutes without pressing E; X drew with no E before it | E is optional (hand on the hilt); a draw-cut or X needs lock-on, as the prompt says |
| Death: the world goes grey, KILLED BY name, YOU a : b THEM | Grey screen (ColorCorrection), plain text card; no copy of the game's brush artwork |
| Feed: "X is on a 5 streak", "Y ended X's 9 streak" | "You are on a N streak" (3+), "Bot ended your N streak" |
| Fighters: classic blocky bodies (square torso, 1-stud limbs, default head), dark flat clothes | `OutfitBuilder` BODY = "classic" (BodyTypeScale 0, ProportionScale 0, scales 1; "varied" = before), `DuelOutfit` near-flush kimono, collar, obi, hakama, hair / headband / hood |

Also new:
- **Keys:** E grab / let go / sheathe, Z unequip, K hip swap (one-handed blades: sword hand and scabbard side
  swap), L front view, G bow (both bow each round; starts a match from the menu), Tab board (while held),
  P next arena, H hide the HUD (dot and menu stay). R wipe raises the blade first, then lowers it.
- **Blades:** `BladeBuilder.lua` STYLE = "detailed" (curved steel in segments, light edge line, habaki,
  iron tsuba, wrapped grip, pommel; "plain" = before). Same attachments and attributes: SynthDriver
  and the labels are unchanged. Re-run it in Edit mode after changing it. Scabbards have a mouth ring,
  end cap and cord.
- **Animation (code, no uploaded animations, `DuelConfig.ANIM`):** low stance with the blade out, torso
  turns with the blade, leans into swings and dashes, kick leg, flinch when hit, stagger wobble,
  breathing, bow, a falling death. The outfit rigs use AnimationConstraint joints: the trainer moves
  their Attachment0 (same as a Motor6D's C0).
- **Fluid blade (`DuelConfig.STEER`):** the blade speeds up and slows down instead of turning at one
  constant rate, and its edge leads the cut.
- **Clean cuts:** a limb comes off at the part hit (forearm or whole arm), red caps on stump and piece,
  the stump spurts for 2.5 s, a cut line stays on the body, a bright streak flashes along a slash, the
  view shakes a little when a cut lands.

Checked in Studio on 4 Dec: everything compiles; bot vs bot and you vs bot run with no errors (kills,
severs, parries, prompts on screen); 7 joints animated per rig; screen grabs of the side view. **Not**
checked: the feel with your mouse and keys (the MCP cannot press them), so E / Z / K / L / Tab / P / H
are tested only as code paths, not by hand. The ANIM and STEER numbers are first guesses.

**Fixes, 4 Dec late** ("the game broke", "the sword combat does not feel right"):
- **The break:** a severed sword arm drops the blade; the detailed blade's parts were not joined, the thin
  Handle fell out of the world, Roblox deleted it, and every frame then errored ("Handle is not a valid
  member of TachiOneHand"). Now every blade part is welded to the Handle (it falls as one piece), a blade
  that lost its Handle is rebuilt on the spot, and Z hides the blade instead of moving it below the map.
  Checked: 45 s of Hard bot vs bot with dropped blades, and the Handle deleted by hand 3 times: no errors.
- **The blade tip goes onto the aim dot.** In the 4 Dec recording a settled swing leaves the tip on the dot
  (frame strips at 25.0-25.4 s); the trainer aimed at a point 3 studs out, so the tip overshot by a
  different amount per blade. Now the aim point is where the dot's line of sight is (reach + blade length)
  from the shoulder. Checked: tip within 38 px of the dot on a 2092 px wide view (standing still).
- **No more wobble:** the aim pivot is a fixed point on the body, not the animated arm (the torso twist
  that follows the blade was moving the pivot and feeding back into the aim).
- Blade lag kept: the recording's blade hilt follows the dot about 67 ms later (best correlation, from a
  noisy 15 Hz track of the dot and the red blade); the steering's time constant is 1 / gain = 71 ms.

**Arms and weight, 4 Dec later** ("impossible hand movements and angles", "too jittery", "swings dont
have the weight they do like in the game"):
- **Hands close in front of the chest; the blade does the pointing.** In the recording (fighters at 28 s
  and 36 s) the hilt stays in front of the chest in both hands. The trainer put the hand 1.85 studs
  out along the aim, so it went above the head, behind the body or out to the side, with the elbows up.
  Now the grip follows the blade inside a small region in front of the torso (`DuelConfig.ARM`): high
  guard = hands at the forehead, low guard = at the belt. The blade never points more than ~20 deg
  behind you. Elbow poles keep the elbows down and out.
- **The rigs' ragdoll joint limits are off on the arms.** Shoulder cone 110 deg, elbow 20 deg and wrist
  30 deg: IKControl obeys them, and they stopped the hand ~0.4 studs short of a grip in front of the chest.
- **Weighted blade:** the blade direction is a spring with momentum (`DuelConfig.STEER`), not a capped
  turn rate. It winds up over 0.07 s, carries ~6% past a 90 deg cut and can't reverse instantly. A slash
  keeps 70% of its speed, a graze 85%; a clash bounces both blades back; being parried knocks your blade
  back (it no longer jumps).
  Simulated (katana): a 90 deg cut reaches 90% in ~0.13 s; a moving dot is followed ~55 ms behind
  (recording: ~67 ms). The tachi is heavier: ~80 ms behind.
- **Jitter sources removed:**
  - The blade roll used to switch to "edge leads" above a set turn speed and flicked back. Now the edge
    turns into a cut smoothly.
  - The sword was placed on the last frame's solved hand, one frame late and shaking with the arm. Now it
    sits on the planned grip.
  - Elbows had no pole and could flip.
- The aim dot: the tip is one blade length from the grip, so the client aims from the grip. The bot uses
  the grip too, and keeps its distance with the new, shorter reach (`ARM.fwd` + blade length).
- Measured (Studio, bot vs bot, 25 s each, Heartbeat 60 Hz, same measuring script before / after):

  | | before | after |
  |---|---|---|
  | elbow raised above the shoulder–hand line | 81% of frames | 0% |
  | blade roll shake (RMS from the 5-frame mean) | 7.1–8.2 deg | 2.6–3.0 deg |
  | hand above head | up to 1.2% | 0% |
  | hand overreaching | up to 1.9% | 0–0.3% |
  | tip shake | 0.30–0.31 studs | 0.30–0.34 studs (includes the follow-through) |
  | hits + clashes | 8 | 12 |

  - Hand on the grip: median 0.00 studs, p95 0.36–0.47 while swinging (one frame of IK lag at 60 Hz;
    smaller at 180 fps).
  - Tip on the dot (you mode, standing): median 27 px (was 38).
  - Katana, tachi, tanto and dual katanas: no errors.
  - **Not** checked: the feel with your own mouse.
- [ ] Tune by feel: `STEER.freq` (lower = heavier and laggier), `STEER.damping` (lower = more
      follow-through), `STEER.accel` (higher = slower wind-up), and `ARM` (where the hands sit).

**Switch mode:** select Workspace, Properties > Attributes > `AkaMode`: `Duel` = the trainer (set now),
`Synth` = SynthDriver films bot clips (sections 6-9). Then press Play.

**Controls** (game notes): mouse moves the aim dot, the blade follows it, push the dot to the screen edge
to turn; Q or right click lock-on (needed to draw); hold LMB + swipe = draw-cut from the sheath; LMB
click with the blade out = thrust; E take hold of the hilt / let go / sheathe; X calm draw (no poise
cost); Z unequip; K hip swap; R wipe; Shift dash; F kick; Space jump; L front view; Tab board; P next
arena; H hide UI; mouse wheel zoom; G bow / start; M menu (frees the cursor).

**Menu (M):** your blade, the bot's blade (or random), difficulty Easy / Normal / Hard, first to
1 / 3 / 5 / 10, You vs bot or Bot vs bot (watch), arena (or random), bot cue (where the bot's next cut
comes from: live help, off by default) and Record labels.

**Record labels:** draws the barcode, so `synth_capture.py` can save your fights with exact labels
(opp = the bot, me = you; zone / phase / tti from the bot's swing; each round is a clip). The hint line
and event feed are hidden while recording. The duel runs in real time, so tti falls by the real frame
time: overlay_check's "tti fell 16.7 ms per frame" check only holds when Studio renders at 60 fps.
`--locate` works in Duel mode too (`SynthTestPattern` on).

Checked through Studio MCP and screen grabs on 4 Dec: bot vs bot and you vs bot matches with no errors,
the new view (ghost body, dot, trails, severed limbs, feed, night lighting) on screen; Synth mode on the
new arenas: barcode round trip 19/19, 300 frames, 0 CRC rejections, 7/7 complete clips timed right.
**Not** checked: how it feels with your mouse (the MCP cannot move it). The dot speed, edge zone and turn
speed are fitted from one recording by eye.

- [ ] Play a few rounds against Easy, then Normal; tell Claude what still feels wrong (dot speed? turn
      speed? camera distance? swing speed?). The numbers are in `studio/lua/DuelConfig.lua` (`VIEW`).
- [ ] Set `VIEW.dotColor` to your own aim dot's colour.
- [ ] Tune the numbers marked **GUESS** in `DuelConfig` (turn rates, slash / graze speeds, bleed rates,
      poise costs, dash, kick, parry, bot presets). Blade speed counts relative to your body.
- [ ] Known limits: the left blade of the dual katanas only guards (it never cuts); hits are local
      raycasts, not the game's hitboxes; outfits are plain colours (the footage has dark clothes, masks,
      hair: now generic kimono / hakama / hair parts, Duel mode only; Synth outfits stay bare); the bot's
      swings come from the SEED SwingLibrary until your Prompt 6 labels exist. No tanto throw (key unknown).
- [ ] Test hook (for Claude's checks): workspace attributes `DuelAuto` = `you` / `watch` start a match
      without the menu; `DuelMyBlade`, `DuelBotBlade`, `DuelFirstTo`, `DuelRecord`, `DuelArena`,
      `DuelDifficulty`, `DuelDebug` (prints hit speeds), `DuelWatchCam` = `side` (watch mode from the
      side). Leave them unset for normal play (Claude cleared the ones it set).

---

## Review of the Luau scripts: what was wrong and what changed

Design versions are kept in `reference_code/studio/`; the reviewed ones are `studio/lua/`.

SynthDriver:
1. Barcode v2: 11-bit coordinates clipped x at 2047, and your screen is 2560 wide. Now 12-bit, plus
   the blade type per fighter, clip and arena ids, a format version and 2-bit visibility.
   `studio/framecode.py` and test 20 were updated with it; v1 frames are rejected, never misread.
2. The barcode sat top-left, under Roblox's menu buttons in Play mode (seen in Studio): now bottom-left.
3. Outfits are built by the server at Play; the driver could pick from an empty folder. It now waits.
4. IKControl smooths by 0.05 s by default: the hand trailed the planned swing by about 3 frames.
   SmoothTime is now 0.
5. IK solves after the render step, so the rendered hand follows the previous frame's target:
   keypoints are read from the parts (what is drawn) and phase / tti are delayed one frame.
6. Fighters stood with their root part at the spawn's centre, legs in the ground: lifted by hip height.
7. Your guard target was relative to your own hand and crept forward every frame: now fixed.
8. The blade pointed from the hand to the IK target, which collapses when the hand arrives (blade
   flips). It now continues the shoulder -> hand line, and the arc aims so the **tip** reaches the zone.
9. A keypoint hidden by the fighter's own body counted as visible. Now visible only if the ray reaches
   that part (hair / hat count for the head) or ends within 0.35 studs of the point.
10. Boxes included the blade; your guide boxes the body + head only.
11. On the frame a new clip spawns, the old barcode stayed up over the new scene. It is now all black
    (counted as a clip switch), and the new fighters' IK targets are set before their first render.
12. The contact frame (tti 0) was never drawn; it is now.
13. A missing `Workspace.Weather` errored; weather parts are excluded from the visibility rays.
14. Found in Studio: new places have `StreamingEnabled` on, so the client never received the arena and
    the driver failed on SpawnA. The place now has it off and the driver says so if it is on.
15. Two-handed blades get a left-hand IK onto the grip; dual blades a second katana in the left hand.

OutfitBuilder: with empty ID lists it set `HairAccessory = "0"`, `Shirt = 0`, which can make every
build fail inside the pcall, leaving Outfits empty (it built 48 / 0 failed after the fix). The folder is
now parented once, complete, with a `Ready` attribute; failures are printed; name tags are off.

SwingLibrary: generated by `make_swing_library.py` (seed now, your labels later); a `blade` field
lets you give tachi swings their own timings once you have them.
