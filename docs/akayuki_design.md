# Akayuki Duel Coach AI – Optimisation & Pipelining Guide

Nov 28, 2026 · @astra

## Summary

The AI's first job is to coach you; playing for you comes second. Both share one perception stack. A fast vision layer finds the opponent. An anticipation network reads each attack and predicts its swing direction and when it will land. **Coach mode** uses these to measure your reactions, timing and choices, and to show you where you lose exchanges. It only watches the screen and never sends input to the game. **Auto-play mode** adds a decision layer on top: defence timed to compensate for ping, plus a GRU that learned movement and attacks from your recordings. The coaching side is built first, because it improves your play directly, and its data and models then train the auto-play side.

What simulations of the bot's logic showed (section 10 has the full results):

- **Parry timing needs ping compensation.** In a simulated duel, per-attack parry delays without compensation fell from 96% success at 10 ms ping to 24% at 110 ms. With compensation they stayed near 90% at every ping tested. A single fixed delay for all attacks managed only 22–36%.
- **Never let frames queue up.** When detection was slower than capture, a normal queue made the bot act on frames about 970 ms old. The newest-frame mailbox kept frame age at about 4 ms.
- **Shift the labels by your reaction time.** Without the shift, the trained model copied the human's \~180 ms reaction delay. With it, the model fired about 17 ms after a windup started.
- **Aim at where the enemy will be.** Delay-aware aiming with a velocity lead halved the median aim error in the camera simulation, from 16.7 px to 8.0 px. My earlier PD suggestion did not help, so it is replaced here.
- **Storage is small.** 30 minutes of state and action data fits in 2.7 MB. Enemy crops saved only around attacks take roughly 170 MB per 30 minutes.
- **Research-backed method choices (section 0c).** Predict mouse movement as 20 bins per axis: in a test, regression produced 0.4% realistic moves and bins 82.5%. Train the anticipation net on other players' raw recordings too, labelled through the HUD. Capture at 120–144 fps, because swings in your footage lasted 50–167 ms.

These simulations check the logic and the arithmetic, not the game. Section 10 lists the tests to run on your PC, with pass criteria, before you trust any of this in a duel.

Where each mode belongs: reviewing your own recordings after a session is fine anywhere, because it is just analysis. Live practice cues and auto-play are real-time help, so keep them to the dojo, private servers, or friends who know about them. A camera lock, timed defence or a live cue used against real opponents in public matches counts as cheating under Roblox's rules.

## 0. How well this matches the game (checked against the Akayuki wiki)

The architecture holds up, but the defence and attack layers assumed a light/heavy/parry game, and the wiki doesn't describe one. Akayuki attacks are mouse gestures: for the horizontal cut you move the mouse left, hold left click and swipe right ([Controls](https://akayuki-wiki.wiki/en/guide/akayuki-controls/)). The game has its own lock-on, kick and dash keys. Fights involve wounds and lost limbs rather than a described health bar ([PvP guide](https://akayuki-wiki.wiki/en/guide/akayuki-pvp-guide/)). The wiki is thin and community-sourced: its own controls page says nothing about block, parry, stamina, injuries or timings, and lists every input as a community report, not a developer one.

| Doc assumption | What the wiki says | Status | Change made |
| --- | --- | --- | --- |
| Movement on W/A/S/D | W/A/S/D | Confirmed | none |
| Dash is an action | Dash on Shift; side-dashes are recommended to change angle | Confirmed | Shift bound to dash |
| Light and heavy attacks on keys | Swing = mouse gesture with left click held: horizontal cut by swiping, a downward cut after a dash | **Wrong** | Attack is now a swing *direction* executed as a mouse gesture (7.2) |
| Kick | Kick on F; dash, kick, then attack is a practised opener (not a guaranteed combo) | Missing from the doc | Kick added to the actions (7.2) |
| One equip key | Wiki: E or Z, unresolved. You confirmed: E sheathes the sword and keeps a grip on it (and draws it again); Z sheathes it and lets go completely | Confirmed by you | The bot uses only E, to draw at round start; Z is blocked (7.2, section 9) |
| Bot steers the camera to the enemy | Lock-on on Q | Mostly redundant | Use Q lock-on first; lead aim is only the fallback (section 6) |
| Timed parry / block key | Not documented on any wiki page | **Unconfirmed** | Section 7.1 is kept as a *timed defence scheduler*. The action it fires depends on how defence actually works in the game |
| Windup glow, light/heavy/special classes, feints | Not documented | **Unconfirmed** | Detector and anticipation classes become swing directions (+ kick); add feint only if it exists |
| Health and stamina bars to read | Stamina exists (step back to recover it); bars, wounds, limb loss and bleeding out are mentioned, but no health bar is described | **Partly wrong** | Impact label = you take a wound, not "health bar drops" (5.2) |
| Practice against the dojo dummy | Dojo with a practice target; a beginner area, then the main arena; a bow before 1v1 | Confirmed (dojo) | none |
| Win condition | Not explained; a wounded opponent may keep fighting | Unknown | Policy reward uses wounds dealt and taken, and a round only ends on the game's result screen |
| Rules on bots and macros | None on the wiki | n/a | Roblox's own rules still apply (Summary) |

**What this means for the design.** Three parts keep their test results unchanged: perception, the newest-frame pipeline, and the timing logic in tests 4 and 11–13, since any timed defensive action has the same ping problem. The anticipation network still fits too: it now predicts the opponent's swing direction (or kick) and the time to impact, instead of light/heavy. The parts that need game knowledge the wiki doesn't have are the defence mechanic itself and how swings are executed. Before building section 7, record one clip of each swing and each defensive move you know of, and check the open questions below.

**Open questions to settle in-game before step 6 of the build order:**

- **Block or parry input?** No key. Blades that touch *clash*, and a clash can lead to a *parry* (Trello, 0d). Defence = placing your blade in the path.
- **Do swings clash?** Yes, and each clash costs poise (0d).
- **Mouse while locked on?** The mouse steers the blade (Keybinds card). *Still open:* whether the camera also turns while locked on.
- **Swing types?** Draw-cuts (hold left click and swipe, from the sheath) and thrusts (left click with the blade out), steered continuously by the mouse.
- **How are wounds shown?** The event feed lists hits you land; the 20-segment bar shows hits you take; the orange line above it is poise.
- **Feints?** Not mentioned on the board. A *miss* label replaces *feint*.

## 0b. What your gameplay footage shows

The footage confirms the overall design but changes the core of perception and defence. Combat is blade physics steered by your mouse, not animations triggered by keys. The HUD shows most of what the labels need, so far less has to be detected by a model. Source: `akayukimontage1.mp4`, 84 s of 1080p60 montage, 21 cuts, with some clips mirrored by the edit. It's good for understanding the game, but not usable as training data.

| What the footage shows | Where (time in the video) | What it changes |
| --- | --- | --- |
| A red dot on screen is your **sword cursor**: the blade swings toward it, and how fast you move the mouse sets how fast the sword moves (players in chat mention "faster dpi" and needing "a good area to swing your mouse") | 14.6–15.8 s, 22.3–23.5 s | Swings are continuous mouse movement, not a direction class. Auto-play must output cursor movement; coaching can measure your cursor path |
| A full swing arc takes roughly **0.1–0.25 s** (about 6–15 frames at 60 fps), shorter than a typical human reaction | 64.6–65.3 s | Reacting to a swing that has started is too late. The tell is the opponent's blade position and pull-back *before* the arc. Capture at 120–144 fps if your monitor allows |
| Blocking exists and depends on where your blade is (chat: "you blocked ALL of that", "im bad at protecting my torso", "i almost always go for legs") | 32.5 s, 34.0 s | Defence = putting your blade across the predicted path, aimed at the threatened body zone. No parry key |
| Event feed, right side: "Wounded X's body +8XP", "Severed X's left arm +25XP", "Killed X +100XP", "Won the 1v1 against X" | throughout | Free labels for every hit **you land**, including the body part. Read the text; no detector class needed |
| Score banner at top: "YOU 1 : 0 NAME · 1V1 · FIRST TO 3 KILLS", then "VICTORY" | throughout | Rounds and match results read straight from the HUD; win condition is first to 3 kills |
| 20-segment bar at bottom (red or black, depending on the clip) that loses segments as you are hit | 11.5 s (16/20), 33.5 s (9/20) | Hits **you take** come from bar drops. The reader is verified (test 14), but needs a persistence filter |
| 3 small pills above that bar | 0.5 s, 22 s | Almost certainly **dash charges** (chat asks "does it have 3 dash?"); a state feature |
| A centred gold meter above your bar, and the same meter under the opponent's name at the top | 0.5 s, 31 s, 50 s | Confirmed by the Trello (0d): this is poise, which fills with every action and staggers you when full. Readable for **both** fighters; a state feature |
| Ping in the bottom-right corner (e.g. "56 ms") | throughout | Read it live for the defence timer; no need to set it in the config |
| Your own character fills the bottom-centre of the screen. The opponent is often off-centre, with other duels going on in the same arena | most clips | The 640×640 centre crop in 4.3 is wrong: it is mostly your own back. Track a crop around the locked opponent instead, and tell the opponent apart from bystanders by the name in the score banner |
| Large variety: night, day, fog and pink-tinted maps; custom avatars; blade trails in red, white or blue | throughout | Train the detector on many outfits and maps. Never rely on trail colour |
| "Lock-on: looking for an opponent" appears between rounds; "R: wipe the blade" after kills; "Protected from combat 5s" after a win | throughout | The round-state machine can be read from these prompts. R is cosmetic, so keep it off the key whitelist |

**How well the doc holds up after the footage:**

- **Still right:** the newest-frame pipeline, the recorder and storage, the label shift by reaction time, the timing logic that subtracts ping, the safeguards, putting coaching first, and the session-report idea.
- **Needs to change:** what the detector looks for (blade pose, not windup glows), what the anticipation network predicts (blade path and threatened zone, not light/heavy), where the labels come from (HUD reading), and the defence action (positioning the blade, not a key press). These changes are written into sections 4.2, 4.3, 5, 5.2 and 7.1 below.
- **Harder than the doc assumed:** auto-play. Precise, continuous mouse control of a physics blade against 0.1–0.25 s swings is a much harder control problem than pressing keys on time. Coaching gets *more* valuable, because the report can show exactly where your blade was when you got hit.

## 0c. Best method for each part, checked against research and tests

Published work on AI that learns games from human play, plus four new tests (15–18), settle the open method choices. The two biggest changes: predict mouse movement as a choice between bins, not as a single number, and train on other players' recordings as well as your own.

| Part | Best choice | Evidence from published work | Our test | Change to the design |
| --- | --- | --- | --- | --- |
| Mouse / sword-cursor output | **Split each axis into 20 bins and pick one (classification), sampling at run time.** A diffusion policy is the upgrade path | In the Counter-Strike agent, splitting mouse movement into bins and treating it as classification worked better than regression ([Pearce & Zhu](https://arxiv.org/abs/2104.04258)). Diffusion policies model mixed human choices better again ([Pearce et al., 2023](https://arxiv.org/abs/2301.10677)) | Test 17: when players either block or counter-swing, regression averaged the two into almost no movement: 0.4% realistic moves, 5.8 px/frame against a human 35.9. 20 bins: 82.5% realistic, 36.2 px/frame | 7.2: the policy outputs bins for dx and dy |
| Getting more data | **Label other players' videos with the HUD and a small inverse-dynamics model (IDM)** | VPT trained an IDM on a little labelled data, used it to label a large set of online videos, then trained on those ([VPT](https://arxiv.org/abs/2206.11795)). The IDM can use past and future frames, so it's easier to train than a policy | Test 16: offline reading of the event feed found 13 of 15 events, 11 of 15 with the body part | New step 2b in the build order: the anticipation net trains on any raw Akayuki recording; the IDM recovers mouse movement for policy pretraining |
| Image encoder for the anticipation net | **A small CNN trained from scratch on 96–128 px crops**, with a frozen DINOv2-S encoder as a one-off comparison | Across three games, 128×128 images were enough, and a from-scratch ResNet beat pretrained encoders in Counter-Strike. DINOv2 was the strongest pretrained encoder in visually varied games, and precomputing its embeddings cut training time by over 98% ([Visual encoders study](https://arxiv.org/abs/2312.02312)) | — | 5.1 unchanged. Run the DINOv2 comparison once on your validation session and keep the winner |
| Reading attacks from body and blade | **Keypoint sequences into a small temporal model (GRU or temporal convolution)**, trained to answer from partial sequences | Skeleton-based pipelines with temporal convolutions or transformers are the standard for fencing analysis ([FenceNet](https://arxiv.org/abs/2204.09434), [FERA](https://arxiv.org/abs/2509.18527)) | Test 18: predicting the blade tip 100 ms ahead, a learned model was off by 19.9 px versus 51.0 px for straight-line extrapolation | 5: confirmed. Train with clips cut short, so the net learns to answer early |
| Frame rate | **120–144 fps capture** | — | Test 18: at 60 fps the zone became readable only after about 67 ms of pull-back; at 120 fps it was partly readable from about 33 ms. Test 15: the red-trail swings in your footage lasted 50, 150 and 167 ms | 4.1: `fps=144` stays; recommend a 120 Hz+ monitor |
| Live HUD reading (ping, score) | **Template-matched digits in the game's fixed font**, not general OCR | — | Test 16: generic OCR (Tesseract) on live HUD crops parsed the ping in only 2 of 24 frames and the score in 4 of 24, at about 140 ms per read | 4.2: digits by template live; the event feed by offline OCR with voting across frames |
| Running the models fast | **TensorRT FP16 engines, with CUDA graphs for the small networks** | YOLO26n runs in about 1.7 ms on a T4 GPU with TensorRT FP16 ([YOLO26](https://docs.ultralytics.com/models/yolo26/)). At batch size 1 the framework overhead dominates, and CUDA graphs remove most of the kernel-launch overhead ([Torch-TensorRT CUDA graphs](https://docs.pytorch.org/TensorRT/tutorials/runtime_opt/cuda_graphs.html)) | Test 8: the GRU's maths is 15 µs; overhead is what matters | 5.4: export the anticipation net and the policy together, with CUDA graphs |
| Improving beyond imitation | **Implicit Q-Learning (IQL), optional and gated** | IQL never evaluates actions outside the dataset and ends in advantage-weighted behaviour cloning ([IQL](https://arxiv.org/abs/2110.06169)) | — | 8.4 unchanged |
| What a human can react to | **Coach the pull-back read, not the reaction** | Simple visual reaction time averages about 190–220 ms, and recognition reactions about 384 ms ([Kosinski review](https://is.muni.cz/el/fsps/jaro2020/bp4017/um/Factors-Affecting-Reaction-Time1.pdf), [BioNumbers](https://bionumbers.hms.harvard.edu/bionumber.aspx?id=110799)) | Tests 15 and 18: arcs last 50–170 ms, so only the pull-back leaves time to react | 8.5: the session report measures how early in the opponent's pull-back you start defending |

**What this means for your training as a player.** In the synthetic swings of test 18, the attack became readable about two-thirds of the way through a 100 ms pull-back. From that point to contact there are roughly 100–300 ms, which is about one human reaction time. So the coach's main job is to make you read the pull-back earlier, and the tells library and practice cues (section 1) are built for exactly that.

**Limits of these tests.** Tests 17 and 18 use synthetic data shaped like your footage, and their exact numbers will shift with real data. What they establish is the *direction* of each choice: bins beat regression, and a learned predictor beats extrapolation. Tests 15 and 16 used your real footage, but it is a short, edited montage. Repeat both on raw recordings.

## 0d. What the official Trello confirms (game version 1.4.2)

The official [Akayuki Trello board](https://trello.com/b/MI7oM9YQ/akayuki-steel-blossoms-red-trello) settles most of the open questions from sections 0 and 0b. The biggest finding: **poise** (the developers also call it exhaustion) is the central resource. Every swing, draw-cut, dash, jump and kick fills the poise bar, and a full bar staggers you. That makes poise management one of the most valuable things the coach can teach.

**Combat mechanics, as the board describes them:**

| Mechanic | What the Trello says | What it changes in this design |
| --- | --- | --- |
| Attacks | Left click: hold and swipe to **draw** (a draw-cut from the sheath). With the blade already out, left click is a **thrust**. The mouse steers the blade | Two attack types, not one: draw-cut and thrust. Add `thrust` to the policy outputs (7.2) and a thrust class to swing labelling (5.2) |
| Calm draw | X draws with no poise cost | A defensive option the coach should track, and the policy can use (whitelisted) |
| Clashing → parrying | Clashing is when two blades touch; it can lead to parrying, and costs poise | Confirms blade-position defence (7.1). Contact labels must separate *clash* (blades touched) from *hit* (bar drops) |
| Poise | Filled by jumping, dashing, draw-cuts, swinging, kicking (and possibly parrying). Lowered by wiping the blade, waiting, or poise passives | The orange line above the 20-segment bar in your footage is the poise bar; read it every frame as a core state feature |
| Stagger | A full poise bar staggers you: much slower walk, shorter dash, no jumping, limited screen visibility, weapon briefly stuck | A punish window. Add `stagger` (own and opponent's) to the state, and teach "punish staggered opponents" and "don't get staggered" |
| Weapon wipe (R) | Lowers poise and cleans the blade, but plays an unstoppable animation that leaves you stunned | Keep R off the bot's whitelist in fights. The coach flags wipes done near an opponent as a mistake |
| Dashes | 1–3 dashes stored depending on blade and upgrades (Katana rank 2: 2 dashes, rank 7: 3; Tachi Shirogane: 2; Tachi Ikazuchi: 3) | Confirms the 3 pills are dash charges. Their count varies per player, so read it, don't assume 3 |
| Blade length | Katana 2.9–3.1 studs by rank; Tachi 3.20–3.45 studs | Reach differs per opponent. The anticipation net takes blade length (measured from hilt-to-tip keypoints) as an input |
| Blade types | Katana (default), Katana Dual blades (two blades, more poise use), Katana Iai (draw-cuts only, cuts through blades, a miss can be parried, 35% longer dash), Tachi (longer, heavier, slower, more bleed, cannot draw-cut), Tachi One Hand (quicker, longer dash) | Add a `blade_type` classifier (6 classes with the 1.4.3 Tanto, see 0e) to the detector; timing and threat differ by type. The Studio recreation (13) needs all 6, including the Tanto (0e) |
| Hitboxes | Since 1.4.2, hitboxes follow the body, so hits on running and dashing players count; fast swings miss less | Recordings from before 1.4.2 behave differently: tag every session with the game version (8.1) |
| Names | Rolled names grant buffs, e.g. Legendary names give +5% walk speed, +10% dash recharge, poise toughness or recovery, shorter stagger | Opponents differ in poise and stagger; the per-opponent profile (12, idea 6) should learn these |
| Arena | Below level 10: Beginners Arena (1–2 NPCs). From level 10: Main Arena, with more NPCs whose rarer names are harder | NPC fights are useful extra training data; the detector must tell NPCs from players |
| Private servers | 1.4.2 added a setting to turn BOTS off | Use private servers with bots off for clean sparring and recording |
| Bow (G) | Both players bow to start a 1v1 | Marks the start of a duel for the round-state machine |

**Keybinds confirmed (PC):** E grab or sheathe; Z unequip; left click draw-cut or thrust; X calm draw (no poise cost); R wipe; K hip swap; Q lock on/off; right click cycle lock target; F kick; Shift dash; Space jump; L front view; G bow; Tab leaderboard; M menu; P skip to the arena (dojo); H hide UI; mouse steers the blade; WASD move.

**New coaching features this enables:** a poise timeline per round (how often you hit the red zone, which actions filled it, whether you wiped at a safe distance); stagger punish rate (how often you hit a staggered opponent within the window); and calm-draw usage under pressure.

**Source:** the board's General Info, Mechanics and Blade cards (Keybinds, Clashing, Poise, Stagger, Weapon wipe, The Arena, Katana, Katana Dual blades, Katana Iai, Tachi, Tachi One Hand, Katana and Tachi Upgrades, Legendary names, Latest Update 1.4.2), read on 28 Nov 2026. It's a community-maintained board, so numbers can change with updates.

## 0e. Update 1.4.3: what changes for the AI

The design still holds, but 1.4.3 adds a thrown weapon, a much better place to practise, and two settings that affect HUD reading. Record new sessions on 1.4.3 and tag them with the version: the hit and lock-on fixes mean 1.4.2 recordings behave slightly differently.

| 1.4.3 change | What it changes in this design |
| --- | --- |
| **Tanto:** a short one-handed blade you can throw, then pick up again | 6 blade types now, not 5. Add `tanto` to the blade-type classifier, and a `thrown_tanto` detector class for the blade in flight. A thrown tanto is a ranged threat, so the anticipation net needs a short projectile track (the blade's path over the last few frames), not only the opponent's body. Coach: flag throws you didn't dodge, and opponents left unarmed after a miss. The throw key isn't documented, so the bot does not throw until it is confirmed and added to the whitelist |
| **PvE arena:** a ring for fighting bots only, south of the forest | The best place for sparring, recording and dojo-style tests: no other players, repeatable opponents. Use it for the 5.5, 7.1 and section 10 checks |
| **Smarter bots:** they answer attacks, *show where the next cut comes from*, dodge draw-cuts, and walk round obstacles | The cut indicator is a free, exact label for which zone is threatened. Record it in PvE sessions to train the zone head (5.1) and check the session report's reaction times. Bots aren't players, so keep a real-player held-out session as the final test |
| **1v1 rating** from level 20, shown on name tags; top 10 in the records garden | A coaching metric: track your rating per session next to reaction time and poise. Opponent rating is a useful input for opponent profiles (12, idea 6) |
| **Control mode:** swing without lock-on (mouse and keys) | Lock-on is optional now. Record which mode you play in (`meta.json`); the lead-aim fallback (section 6) matters more in this mode |
| **1v1 changes:** other players pass through the two fighters; safe zones no longer count | Bystanders can overlap your opponent on screen. Keep name matching (4.2) to pick the right fighter, and expect more overlap in the main arena |
| **Text size** setting now 70–200%; chat bubbles above name tags | Fix text size at 100% for recording and live use, because the HUD readers and event-feed OCR are tuned to one size. Turn chat bubbles off if you can, so they don't cover name tags |
| In-game NEWS and a STATS page | NEWS shows the current version for `meta.json`; STATS may help cross-check the session report |

Not relevant to the AI: double kill rewards, forest and temple XP, the wandering shrine, rename spins and hair colours.

Source: the 1.4.2 and 1.4.3 patch notes you provided (30 Nov 2026).

## 0f. Update 1.4.4: what changes for the AI

1.4.4 mostly adds settings that the vision code depends on. Lock them to fixed values, store them in `meta.json`, and the design needs no structural change.

| 1.4.4 change | What it changes in this design |
| --- | --- |
| **Aim dot** with SIZE and TRANSPARENCY settings | The sword-cursor reader (4.2) finds the red dot by colour. Keep size and transparency at one fixed value (default size, fully opaque) for recording and live use, and rebuild the colour threshold if you change them |
| **Tanto throw fixes:** leaves the hand sooner and flies at whatever the aim dot is on; walk into a landed tanto to pick it up | Your own throws are now aimed by the dot, so the coach can score throw accuracy: dot position at release vs. where the tanto landed or hit. Landed tantos become a `landed_tanto` detector class, so the coach can see when a fighter is unarmed and where their blade is |
| **TANTO OUTLINE** setting | Turn it on: an outlined tanto is far easier to detect in flight and on the ground |
| **AIM AND LOOK:** throw sensitivity, invert look, invert swing | Settings that change what a mouse movement does. Never use invert swing or invert look while recording or running the bot: the policy's mouse bins (7.2) would learn mirrored movement. Re-run the `px_per_count` calibration (section 6) whenever sensitivity changes |
| **1v1 rating:** a pair's 1v1s within 24 hours are rated by their overall record | Single-session rating changes are now noisy. The session report tracks rating over a rolling week, not per session |
| **Christmas event:** skins and rewards until 25 December | New skins and blade looks for the detector. Include some Christmas-skin sessions in the training set (and the Studio outfit pool), or detection may drop for those opponents |
| **Map loads around each player** | Distant scenery may appear while you move. It doesn't affect fighters close by; no change |

Not relevant to the AI: player-only kill streaks, codes moved into settings, the wider free cam, and the other minor fixes.

Source: the 1.4.4 patch notes you provided (30 Nov 2026).

## 0g. Update 1.4.6: what changes for the AI

The big change is **movement prediction**: other fighters and their draw-cuts are drawn ahead by your ping (up to 200 ms). Before, the screen showed the opponent as they were about one ping ago; now it shows roughly where they are on the server.

| 1.4.6 change | What it changes in this design |
| --- | --- |
| **Opponents drawn ahead by ping** (up to 200 ms), draw-cuts too | The defence timer (7.1) subtracts ping because the picture used to be late. If the game already moves the opponent forward, subtracting the full ping again fires too early. Keep the old formula, add a config switch for a smaller ping term (try none, half and full), and pick the one with the best block rate in the calibration (7.1). Above 200 ms only the extra part is late. Re-check test 4 with the new model of delay |
| Same change, for timing labels | Time-to-contact labels and reaction times in 1.4.2/1.4.4 sessions were measured on a delayed picture; 1.4.6 sessions are not. Don't pool the two for timing metrics: report them per version (sessions are already tagged), and make the first 1.4.6 recorder-v2 session the held-out set for timing |
| **Hitboxes fixed, server delays optimised** | Contacts may now match the screen more closely. Re-measure swing duration (t15) and block offsets on 1.4.6 footage before trusting old values |
| **Fighters no longer pass through other players** | In public servers, bystanders can now stand between or against the duelists. Expect more occlusion; the tracker should keep the locked target through short overlaps |
| Less stutter on severed limbs; stumps no longer drawn twice | Fewer frame-time spikes at kills, and no duplicate stump shapes for the pose model. Older footage may still show both |
| Less memory build-up on long sessions | Long recordings should hold their frame rate better. No change needed |
| Sounds play once | Matters only if audio is ever used as an input; it isn't now |

Not relevant to the AI: console chat, the temple door after IZANAMI, the shamisen on controller, touch SWAP, stairs and steep slopes (movement only; the bot's movement learns them from new recordings).

Source: the 1.4.6 patch notes you provided (6 Dec 2026).

## 1. Features

Coaching comes first and needs no input sent to the game. Auto-play is built afterwards on the same models.

**Priority 1: coaching (coach mode: watches only, no input)**

| Feature | What it tells you | How it works |
| --- | --- | --- |
| Session report | Your reaction time to enemy windups, defence timing error per swing direction, which swings and openers hit you most, and the trend over your last 5 sessions | Labeller and anticipation net run on your recordings (8.5) |
| Mistake clips | Short clips of every exchange where you took a wound, with the moment you should have reacted marked | Clip recorder + time-to-impact labels (8.1, 5.2) |
| Tells library | For each opponent swing, how early it can be read and what gives it away | Anticipation net's earliest confident frame per swing type |
| Drill recommendations | What to practise next, e.g. "you react 60 ms late to downward cuts after a dash" | Simple rules on the report numbers (8.5) |
| Practice cues (dojo/private only) | A sound at the moment you should defend, so you can train your timing against it | Anticipation net live, audio only, no input; turn it off for real matches |
| Progress tracking | Reaction time, timing error, wounds taken per minute, session by session | `states.npz` kept for every session (8.1) |

**Priority 2: sparring partner and auto-play (sends input)**

| Feature | What it does | How it works |
| --- | --- | --- |
| Sparring partner with difficulty levels | Gives you a fair opponent to practise against | Reaction delay, timing noise and a defence-success cap (7.4) |
| Drill modes | Lets you practise one skill at a time | Restricts the bot's actions, e.g. one swing direction, dash→kick openers, pressure (7.4) |
| Lock-on and aim | Keeps the opponent in view | Game's Q lock-on; lead aim only as a fallback (section 6) |
| Timed defence | Defends so the input reaches the server on time | Predicted impact minus ping and pipeline delay (7.1); the action itself depends on section 0 |
| Movement, swings, kicks, dashes | Plays in your style | GRU policy trained on your recordings with the reaction-time label shift (7.2) |
| Self-correction loop | Fixes the bot's own mistakes | You take over when it goes wrong; those frames become training data (8.3) |
| Safeguards | Never leaves keys stuck or acts outside the game | Focus guard, watchdog, kill switch, key whitelist (section 9) |

Optional upgrades come only after the core passes its section 10 checks. One is pose keypoints (sword tip, hilt, wrist), which sharpen both the tells library and defence. The other is fine-tuning the policy with offline reinforcement learning (8.4).

## 2. Architecture

Three live threads pass data along through newest-item mailboxes, so no stage ever works on a stale frame (test 1). The act thread is the only one that sends input. Training happens offline in a separate environment, and new models go live only after the section 10 checks pass.

**Coach mode** runs only the capture thread, the vision thread and the recorder. The act thread is off, so nothing is sent to the game. Practice cues are just a sound played from the vision thread. **Auto-play mode** switches the act thread on.

&#91;embedded content: coach architecture · 3 live threads, recorder, lab\]

The vision thread runs the detector and then the anticipation network on the same GPU stream, so the act thread always gets boxes, crop predictions and the summary vector from the same frame.

**Latency budget (targets to measure, at 1280×720 on a mid-range RTX card):**

| Stage | Target p95 | Note |
| --- | --- | --- |
| DXcam copy of the Roblox window | ≤ 3 ms | capture only the client area |
| YOLO26n, TensorRT FP16, 640 crop | ≤ 4 ms | INT8 only if this is missed |
| Anticipation net (encoder + GRU step) | ≤ 1 ms | about 16 M multiply-adds |
| Act thread (aim, scheduler, policy, gates) | ≤ 1 ms | GRU step itself is 15 µs of maths |
| **Capture → input total** | **≤ 12 ms** | measured by `StageTimer` |

Game rendering, display and server ping come on top of this. The parry scheduler subtracts ping explicitly.

```python
# coach.py: the act thread (main)
import threading, time, ctypes
from capture import Capture, LatestSlot, roblox_rect
from vision import VisionThread            # detector + anticipation net (sections 4-5)
from camera import LeadAim
from parry import ParryScheduler
from policy import PolicyRunner, KeyGates  # GRU + gates (7.2-7.3)
from safety import Watchdog, guarded
from helpers import StageTimer
from config import load_config

cfg = load_config("config.toml")
stop, fault = threading.Event(), threading.Event()
frames, vis = LatestSlot(), LatestSlot()
threads = [threading.Thread(target=guarded(Capture(frames, stop).run, fault, cfg.log), daemon=True),
           threading.Thread(target=guarded(VisionThread(cfg, frames, vis, stop).run, fault, cfg.log), daemon=True)]
for t in threads: t.start()

hwnd, _ = roblox_rect()
aim = LeadAim(px_per_count=cfg.px_per_count)
parry = ParryScheduler(cfg.ping_ms, offset_ms=cfg.parry_offset_ms, tti_fallback=cfg.tti_by_type)
policy, gates = PolicyRunner(cfg), KeyGates(cfg)
dog = Watchdog(threads, gates.release_all)
timer = StageTimer(["vision", "act", "total"])
ctypes.windll.winmm.timeBeginPeriod(1)
seq = 0
try:
    while not stop.is_set():
        new, v = vis.get_newer_than(seq, timeout=parry.wake_in(time.perf_counter()))  # wakes on time for a parry
        fresh = new > seq
        if fresh: seq = new; dog.fresh()
        if fault.is_set() or not dog.ok_to_send(hwnd) or v is None:
            continue
        now = time.perf_counter()
        ev = parry.update(now, v.t_cap, v.type_probs, v.tti, cfg.tti_head_ok)  # runs on timer wake-ups too
        probs = None
        if fresh:                                  # aim and GRU step once per new frame only
            aim.step(v.aim_err_px, v.t_cap)
            probs = policy.step(v.state, v.embedding)
        gates.apply(probs, ev, now, cfg.difficulty)
        t_in = time.perf_counter()
        timer.add("vision", (v.t_vision - v.t_cap) * 1e3); timer.add("act", (t_in - now) * 1e3)
        timer.add("total", (t_in - v.t_cap) * 1e3); timer.maybe_print()
finally:
    gates.release_all(); stop.set(); ctypes.windll.winmm.timeEndPeriod(1)
```

## 3. Environment

Run the live bot on Python 3.13, and do training and experiments on 3.15. PyTorch 2.15 supports 3.11–3.15 with CUDA 13.2 as its default wheel ([PyTorch 2.15](https://pytorch.org/blog/pytorch-2-15-release-blog/)). TensorRT, OpenCV and DXcam's dependencies usually reach a new Python version later.

| Environment | Python | Runs | Rule |
| --- | --- | --- | --- |
| `live` | 3.13 | `coach.py`, recorder, TensorRT engines | Change nothing here mid-week; only update after the section 10 checks pass |
| `lab` | 3.15 | Training, evaluation, `torch.compile`, ONNX export | Breaking it only costs you training time |

- Pin the same `torch==2.15.*` in both. Move models only as files: `state_dict` `.pt` files, `.onnx` files and `.engine` files.
- Build TensorRT engines inside `live`, on the gaming PC. An `.engine` file is tuned to the GPU it was built on and is not portable ([Ultralytics TensorRT docs](https://docs.ultralytics.com/integrations/tensorrt)).
- **Detector: YOLO26n.** It is the current Ultralytics generation, with optional NMS-free end-to-end inference, which removes a post-processing step from every frame ([Ultralytics models](https://docs.ultralytics.com/models/)). Retrain your existing labels on `yolo26n.pt`. Keep your old model only if the new one scores worse on your validation session.
- Free-threaded `3.15t` removes the GIL, which suits the threaded pipeline. Use it in `live` only once DXcam, OpenCV and TensorRT all import cleanly in it.

```bash
py -3.13 -m venv .venv-live
.venv-live\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv-live\Scripts\pip install ultralytics dxcam opencv-python numpy pynput tensorrt onnxruntime-gpu

py -3.15 -m venv .venv-lab
.venv-lab\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv-lab\Scripts\pip install ultralytics numpy scikit-learn
```

## 4. Perception: capture and detection

Perception produces three things per frame: the enemy box, the visual cue boxes, and a 96×96 crop of the enemy for the anticipation network. Each frame carries the screen's own present timestamp.

**4.1 Capture.** DXcam's default mode only delivers newly rendered frames, which suits a detection pipeline. `get_latest_frame(with_timestamp=True)` returns the frame's present time ([DXcam](https://github.com/ra1nty/DXcam)). Track the Roblox window so the capture region follows it if it moves.

```python
# capture.py
import ctypes, ctypes.wintypes as wt, threading, time, dxcam
user32 = ctypes.windll.user32

def roblox_rect():
    hwnd = user32.FindWindowW(None, "Roblox")
    if not hwnd: return None, None
    r = wt.RECT(); user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wt.POINT(0, 0); user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return hwnd, (pt.x, pt.y, pt.x + r.right, pt.y + r.bottom)

class LatestSlot:                      # verified in test 1: never serves a stale frame
    def __init__(self):
        self._item, self._seq, self._cv = None, 0, threading.Condition()
    def put(self, item):
        with self._cv:
            self._item, self._seq = item, self._seq + 1; self._cv.notify_all()
    def get_newer_than(self, seq, timeout=0.1):
        with self._cv:
            self._cv.wait_for(lambda: self._seq > seq, timeout=timeout)
            return self._seq, self._item

class Capture(threading.Thread):
    def __init__(self, out, stop, fps=144):
        super().__init__(daemon=True, name="capture")
        self.out, self.stop, self.fps = out, stop, fps
    def run(self):
        cam = dxcam.create(output_color="BGR")
        _, region = roblox_rect()
        cam.start(region=region, target_fps=self.fps)
        last_check = time.perf_counter()
        try:
            while not self.stop.is_set():
                got = cam.get_latest_frame(with_timestamp=True)
                if got is not None:
                    frame, t_present = got
                    self.out.put((time.perf_counter(), t_present, frame))
                if time.perf_counter() - last_check > 1.0:          # window moved/resized?
                    last_check = time.perf_counter()
                    _, r = roblox_rect()
                    if r and r != region:
                        cam.stop(); region = r; cam.start(region=region, target_fps=self.fps)
        finally:
            cam.stop()
```

**4.2 Detection classes.** Keep the class list small and specific to this game. Each class should be something that changes a decision:

| Output | How | Used by |
| --- | --- | --- |
| Opponent box + 7 keypoints: head, chest, hips, left hand, right hand, hilt, blade tip | YOLO26n-pose, one class `fighter` | crop tracking, distance, anticipation net, zones |
| Your own fighter's keypoints | same model; your fighter is always bottom-centre, so it's matched by position | zone labels, coaching (your blade at impact) |
| Your sword cursor (red dot) | colour threshold in a window around the last position, no model | coaching (where you aimed) |
| Which fighter is your opponent | name under the score banner matched to a fighter's nameplate | ignoring bystanders in the shared arena |
| Hits you land, kills, round score, VICTORY | live: digit templates for the score; offline: OCR on the event feed with voting across frames (test 16) | labels, session report |
| Hits you take | 20-segment bar reader with a 0.5 s persistence filter (test 14) | labels, session report |
| Dash charges, both poise bars, ping | pixel reads on fixed HUD regions | state, defence timer |

Updated after your footage. There are no windup glows to detect: the decisive information is where the opponent's blade is and how it moves. So keypoints replace windup classes, and the HUD replaces the `wound` and `parry_spark` classes. Label keypoints on 400–600 frames from raw recordings (not the montage), spread across maps, times of day and outfits. The blade tip is the hardest point: in motion it blurs into the coloured trail, so label the steel, not the trail.

**4.3 Export and run.** Run the detector on a 640×640 crop centred on the opponent's position in the previous frame. When the opponent has been lost for 5 frames, switch to the whole frame letterboxed to 640. In your footage, a crop from the screen centre would mostly contain your own character's back.

```python
from ultralytics import YOLO
YOLO("best.pt").export(format="engine", quantize=16, imgsz=640, device=0)   # FP16 engine
# INT8 (quantize=8) only if FP16 misses the latency target; it needs calibration images
# and you must re-check windup recall afterwards
```

```python
# detect.py
import threading, time, numpy as np, cv2
from ultralytics import YOLO

class Detector(threading.Thread):
    def __init__(self, engine, frames, out, stop, crop=640):
        super().__init__(daemon=True, name="detect")
        self.m = YOLO(engine, task="detect")
        self.frames, self.out, self.stop, self.c = frames, out, stop, crop; self.last_xy = None
        self.lost = 0
    def run(self):
        seq = 0
        while not self.stop.is_set():
            seq, item = self.frames.get_newer_than(seq)
            if item is None: continue
            t_cap, t_present, f = item
            h, w = f.shape[:2]
            cx, cy = self.last_xy or (w // 2, h // 3)          # follow the opponent, not the screen centre
            x0 = int(min(max(cx - self.c // 2, 0), w - self.c)); y0 = int(min(max(cy - self.c // 2, 0), h - self.c))
            use_crop = self.lost < 5 and h >= self.c and w >= self.c
            img = f[y0:y0+self.c, x0:x0+self.c] if use_crop else f
            r = self.m.predict(img, imgsz=self.c, conf=0.30, max_det=8, verbose=False)[0]
            b = r.boxes.data.cpu().numpy()               # x1,y1,x2,y2,conf,cls
            if use_crop and len(b): b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
            enemy = b[b[:, 5] == 0] if len(b) else b
            self.lost = 0 if len(enemy) else self.lost + 1
            crop96 = None
            if len(enemy):
                x1, y1, x2, y2 = enemy[enemy[:, 4].argmax(), :4]
                self.last_xy = ((x1+x2)/2, (y1+y2)/2)
                cx, cy, s = (x1+x2)/2, (y1+y2)/2, max(x2-x1, y2-y1) * 1.3
                xa, ya = int(max(cx - s/2, 0)), int(max(cy - s/2, 0))
                xb, yb = int(min(cx + s/2, w)), int(min(cy + s/2, h))
                if xb - xa > 8 and yb - ya > 8:
                    crop96 = cv2.resize(f[ya:yb, xa:xb], (96, 96), interpolation=cv2.INTER_AREA)
            self.out.put((t_cap, time.perf_counter(), b, crop96, f))
```

Only the small box array is copied off the GPU each frame. The 96×96 resize on the CPU costs a fraction of a millisecond.

## 5. Anticipation network: read the attack, not just the glow

The anticipation network is what makes the coach better than a script. In Akayuki a swing is over in about 0.1–0.25 s, so the network has to read the opponent's blade *before* the arc starts. It watches the opponent's crop and blade keypoints over the last 16 frames and predicts four things. Where the blade tip will travel over the next 150 ms. Which body zone it threatens (head, torso, left arm, right arm, legs, or none). How many milliseconds until contact. And a 16-number summary of the opponent's style for the policy. For coaching, the earliest frame at which it is confident is the *tell* for that attack.

**5.1 Architecture.** A small CNN encodes each new 96×96 crop once. A GRU carries information from frame to frame, so the live bot does one encoder pass and one GRU step per frame. Computed from the layer sizes, the encoder costs about 16 million multiply-adds per frame, which is small next to the detector.

```python
# anticip.py
import torch, torch.nn as nn, torch.nn.functional as F
ZONES = ["none", "head", "torso", "left_arm", "right_arm", "legs"]   # threatened body zone

def cbs(i, o, k, s): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())

class Anticipator(nn.Module):
    def __init__(self, aux_dim=8, hid=128, emb=16):
        super().__init__()
        self.enc = nn.Sequential(cbs(3, 24, 5, 2), cbs(24, 48, 3, 2), cbs(48, 64, 3, 2), cbs(64, 96, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())          # 96x96 -> 96
        self.fuse = nn.Linear(96 + aux_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.zone_head = nn.Linear(hid, len(ZONES))
        self.path_head = nn.Linear(hid, 2 * 9)                                # tip x,y at +0..+150 ms
        self.tti_head = nn.Linear(hid, 1)                                     # seconds, 0..1
        self.emb_head = nn.Linear(hid, emb)

    def forward(self, crops, aux, h=None):            # crops (B,T,3,96,96) uint8, aux (B,T,aux_dim)
        B, T = crops.shape[:2]
        z = self.enc(crops.flatten(0, 1).float() / 255).view(B, T, -1)
        x = F.silu(self.fuse(torch.cat([z, aux], -1)))
        out, h = self.gru(x, h)
        return (self.zone_head(out), self.path_head(out), torch.sigmoid(self.tti_head(out)).squeeze(-1),
                torch.tanh(self.emb_head(out)), h)
```

`aux` holds 8 numbers per frame: the opponent's box height and x/y offset (3), the blade tip and hilt positions relative to the opponent's chest (4), and the opponent's poise bar (1).

**5.2 Labels with no hand work (updated after the footage).** A *contact* is a frame where your health bar loses a segment and stays down for 0.5 s, or where your blade meets the opponent's. The 0.5 s rule stops a blade passing over the bar from counting. The zone label is the zone of your own fighter closest to the opponent's blade tip at the contact frame, taken from the pose keypoints. A *swing* (`windup_active` in the code) is any stretch where the opponent's blade tip moves toward you faster than a threshold. Every frame of a swing gets a time-to-contact label and its zone. A swing that ends with no contact is a *miss*, which takes the place of the old "feint" label. Swings where you dashed away are masked, as before. Hits you land need no labelling at all: the event feed lists each one with its body part. The labeller below passed its unit test (test 9). An earlier version that masked frame by frame failed that test: it labelled the frames before your dash as a feint, so the mask now covers the whole swing.

```python
import numpy as np
def time_to_impact_labels(windup_active, impact, dashed, fps=60, horizon_s=1.0):
    n, H = len(impact), int(horizon_s * fps)
    nxt = np.full(n, np.inf); last = np.inf
    for i in range(n - 1, -1, -1):
        if impact[i]: last = i
        nxt[i] = last - i
    tti = np.where(nxt <= H, nxt / fps, np.nan)
    feint = np.zeros(n, bool); mask = windup_active.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, windup_active.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):            # each windup segment [s, e)
        if np.isnan(tti[s:e]).all():                       # nothing landed after this windup
            if dashed[s:e + 15].any(): mask[s:e] = False   # you dodged: unknown, skip it
            else: feint[s:e] = True                        # genuine feint
    return tti, feint, mask
```

**5.3 Training.** Train on 32-frame clips cut around each attack, from about 0.5 s before the windup to 0.25 s after the impact. Loss: cross-entropy on the type, using class weights, plus a Huber loss on time to impact, counted only on attack frames.

- **Image augmentation:** brightness and colour jitter (maps and lighting differ), random shifts of ±8 px, scale jitter of ±10%. No horizontal flips unless the attacks are mirror-symmetric.
- **Time augmentation:** drop 5% of frames at random and adjust the timing to match.
- **Split by session.** Keep one session aside that the model never trains on.

**Optimiser and encoder choices:**

- **Optimiser:** AdamW, learning rate 3e-4, a linear warm-up over the first 5% of steps, then cosine decay to about 1% of the peak. Weight decay is usually 0.01–0.05 with AdamW; 1e-4 is an SGD-style value. Try 0.01 and 0.05 and keep the better one on the held-out session. Use the same setup for the policy GRU (7.2).
- **Encoder candidates:** compare four on the held-out session, once: the from-scratch CNN in 5.1; an ImageNet-pretrained ResNet-18; MobileNetV3-Small with the early layers frozen; and frozen DINOv2-S embeddings (14.7). Published results go both ways: from scratch won in Counter-Strike, pretrained in visually varied games (0c), so test rather than guess. At 96–128 px, ResNet-18 costs roughly 20× the compute of the 5.1 CNN but still well under a millisecond with TensorRT FP16. Confirm that on the bench before keeping it.
- **Self-supervised pretraining (optional):** contrastive pretraining (for example SimCLR-style) on unlabelled crops from all your recordings and the Studio frames. Only worth it if all four encoders above fall short of the 5.5 criteria, because it adds a whole training stage.

**5.4 Live inference.** Export to ONNX with the GRU state as an input and an output, then build a TensorRT FP16 engine, or run it with `onnxruntime-gpu`. Run the engine through a CUDA graph to remove kernel-launch overhead (section 0c). Carry the GRU state from frame to frame, and reset it when the enemy has been lost for 30 frames.

**5.5 Pass criteria (on your held-out session):** threatened-zone accuracy ≥ 90%, time-to-impact median error ≤ 40 ms, and miss recall ≥ 60% with no more than 10% of real attacks flagged as misses. The parry simulation (test 4) assumed 92% type accuracy and reached about 90% parry success. Below 85% zone accuracy, collect more data before using the network for parries.

## 6. Camera: aim where the enemy will be

Aim with a delay-aware P controller plus a velocity lead. In the simulated duel (test 2), this halved the median aim error, from 16.7 px to 8.0 px, and cut the mean from 28.7 px to 19.7 px. The PD controller I suggested earlier made the mean error worse (32.6 px), so it is dropped. The 95th-percentile error stayed around 118 px for every controller, because instant direction flicks can't be predicted. Only faster detection shrinks that.

**Check section 0 first:** Akayuki has a lock-on on Q. Use it, and turn this controller on only if lock-on drops the target or doesn't track well enough. If the mouse also drives swings while locked on, the camera controller must pause during a swing gesture.

The controller works in three steps:

1. **Undo your own delayed moves.** The frame you are looking at was captured about 2 frames ago, and your mouse has moved since then. Subtract the moves you sent after that capture to get the error as it stands now.
2. **Estimate the enemy's speed** from successive detections in a fixed reference frame (screen error plus total camera turn), and smooth it with an EMA (0.5).
3. **Lead:** add speed × delay, so the move lands where the enemy will be. Then apply P (kp ≈ 0.7), a 2 px deadzone, and a fractional accumulator.

```python
# camera.py
import ctypes, collections, time

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong), ("dwExtraInfo", ctypes.c_void_p)]
class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]   # 40 bytes on x64 (test 7)

def move_rel(dx):
    i = INPUT(0, MOUSEINPUT(dx, 0, 0, 0x0001, 0, None))
    ctypes.windll.user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(i))

class LeadAim:
    def __init__(self, kp=0.7, ema=0.5, deadzone=2, max_step=60, px_per_count=1.0):
        self.kp, self.ema, self.dz, self.max, self.g = kp, ema, deadzone, max_step, px_per_count
        self.sent = collections.deque(maxlen=240)     # (t_sent, counts)
        self.turned_px = 0.0                           # total camera turn in screen px
        self.prev_abs = None; self.v = 0.0; self.acc = 0.0

    def step(self, seen_err_px, t_cap, delay_frames=2, dt=1/60):
        moved_since = sum(c for t, c in self.sent if t > t_cap) * self.g
        turned_at_cap = self.turned_px - moved_since
        enemy_abs = seen_err_px + turned_at_cap       # enemy position in a fixed frame
        if self.prev_abs is not None:
            self.v = self.ema * (enemy_abs - self.prev_abs) + (1 - self.ema) * self.v
        self.prev_abs = enemy_abs
        e = (enemy_abs - self.turned_px) + self.v * delay_frames
        if abs(e) < self.dz: e = 0.0
        u = max(-self.max, min(self.max, self.kp * e / self.g)) + self.acc
        m = int(u); self.acc = u - m
        if m:
            move_rel(m); self.sent.append((time.perf_counter(), m)); self.turned_px += m * self.g
        return e
```

**Calibrate `px_per_count` once per sensitivity setting.** Stand still facing a static wall, send 100 mouse counts, and measure how far the image shifted with `cv2.phaseCorrelate` on two grayscale frames. `px_per_count` = shift ÷ 100. Turn off Windows' "Enhance pointer precision" first, or this ratio won't stay constant.

## 7. Decisions

Parry is scheduled ahead of time. Everything else is decided by the learned policy. Each frame, the act thread runs both and sends all key changes through one key gate per key.

**7.1 Parry scheduler.** When the anticipation network is confident that a swing is coming and which zone it threatens, the scheduler sets a press time. That time is predicted impact minus one-way ping, minus pipeline delay, plus a calibrated offset. In the simulation (test 4), this held about 90% success from 10 ms to 110 ms ping. Per-type delays with no ping compensation fell to 24% at 110 ms. If the predicted contact is too soon to reach in time, the policy can dash instead.

**Updated after your footage:** there is no parry key in Akayuki. You block by putting your blade in the path. The scheduler keeps its timing logic (predicted contact, minus ping read from the HUD, minus pipeline delay, plus a calibrated offset). What it fires becomes a **cursor move**: at the scheduled time, it moves the sword cursor to the block position for the predicted zone. That position is a screen offset from the opponent's chest keypoint, learned from your own successful blocks. Swings last only 0.1–0.25 s, so the move has to start before the opponent's arc does. That makes this step depend on the anticipation network reading the pull-back, and makes it the hardest part of auto-play.

```python
# parry.py
import time
THREAT_ZONES = {"head", "torso", "left_arm", "right_arm", "legs"}   # zones from the anticipation net (5.1)

class ParryScheduler:
    def __init__(self, ping_ms, pipeline_ms=8, offset_ms=0, hold_ms=120, tti_fallback=None):
        self.ping, self.pipe, self.off = ping_ms / 1e3, pipeline_ms / 1e3, offset_ms / 1e3
        self.hold = hold_ms / 1e3
        self.fallback = tti_fallback or {}   # per-zone median time to contact (s) from your labels
        self.press_at = None; self.release_at = None

    def wake_in(self, now, idle=0.05):
        if self.press_at is not None and self.release_at is None:
            return min(idle, max(0.0, self.press_at - now))
        return idle

    def update(self, now, t_cap, type_probs, tti_pred, tti_head_ok):
        kind = max(type_probs, key=type_probs.get)
        if self.press_at is None and type_probs[kind] > 0.6:
            if kind in THREAT_ZONES and type_probs.get("miss", 0.0) < 0.5:
                tti = tti_pred if tti_head_ok else self.fallback.get(kind, tti_pred)
                self.press_at = max(now, t_cap + tti - self.ping - self.pipe + self.off)
        if self.press_at is not None and now >= self.press_at and self.release_at is None:
            self.release_at = now + self.hold
            return "parry_down"
        if self.release_at is not None and now >= self.release_at:
            self.press_at = self.release_at = None
            return "parry_up"
        return None
```

- `tti_head_ok` turns on only after the time-to-impact head passes its check (median error ≤ 40 ms). Until then the scheduler uses the per-type median time to impact from your own labels. The simulation used that fallback as strategy D.
- **Ping:** read it every second from the number in the bottom-right corner of the HUD (visible in your footage). The calibration below absorbs any error left over.
- **Calibration routine (60 s):** against the dojo dummy, try offsets from −60 to +60 ms in 15 ms steps, 6 attacks each, and score success by detecting a clash (blades touch) with no health-bar drop. Keep the best offset, then re-run the routine whenever you change server or region.

**Two details that test 11 showed matter:**

- **Measure the per-type timings from the frame where the bot first becomes confident, not from the true start of the animation.** Run the trained network over your validation session. For each attack, record the time from its first confident frame to impact, and use the median per type as `tti_by_type`. The scheduler adds these to the time of that same first confident frame, so both must be measured from the same point. With the timings misaligned by two frames, the doc's scheduler code parried 88% in the simulation. Measured from the detected onset, it parried 97%.
- **Wake up exactly at the press time.** The act loop waits on the vision mailbox with a timeout of `parry.wake_in(now)`. If no new frame arrives first, it wakes at the scheduled press instead of the next frame. With misaligned timings this gained 3.5 points (88.3% → 91.8%). With aligned timings it gained 0.6 points, at no cost.

**7.2 Movement and attack policy.** A GRU reads the 14-number state plus the anticipation network's 16-number summary (30 inputs). It outputs W, A, S, D, dash (Shift), kick (F), and the sword cursor's movement: a mouse delta (dx, dy) every frame, each predicted as one of 20 bins and sampled at run time, plus a left-click flag. Test 17 showed regression averaging two choices into no movement at all. In your footage the blade follows the cursor and its speed follows the mouse speed. So the bot learns swings as cursor paths from your recordings, with raw mouse deltas recorded through pynput, rather than as fixed gestures. Timed defence is left to the scheduler. Sword state is handled by a rule, not the GRU. At round start, or whenever the detector shows no sword in hand, press E once to draw. The policy never sheathes, and never presses Z, which lets go of the sword completely.

| # | State feature | Notes |
| --- | --- | --- |
| 1–4 | `enemy_visible`, `dx`, `dy`, `enemy_h` | smoothed with a 3-frame EMA |
| 5 | `enemy_vz` | change in smoothed height, i.e. how fast the gap is closing |
| 6–8 | `my_hp`, `my_poise`, `enemy_hp` | NumPy slice of each bar row vs. the bar colour |
| 9 | `dash_charges` | dash charges left (0–3), from the pills above the health bar |
| 10 | `aim_err` | output of `LeadAim.step` |
| 11 | `parry_busy` | scheduler has a parry pending or held |
| 12 | `dt` | time since the last frame |
| 13 | `lost_frames` | scaled by 1/30 |
| 14 | `round_time` | seconds into the round, scaled |

- **Label shift:** pair state *t* with your action at *t + LAG*, where LAG is your measured reaction time (about 12 frames). In test 5, a model trained without the shift waited \~183 ms after a windup like the human did. With the shift it fired after \~17 ms.
- **Run it one step at a time:** carry the hidden state from frame to frame, and train on 128-frame chunks without scoring the first 16 frames. The compute per step is negligible (15 µs in plain NumPy for this size, test 8), so Python call overhead decides the speed. Run it inside the act thread on the CPU, or put it in the same ONNX session as the anticipation network.

**7.3 Key gates.** Every key goes through a gate with two thresholds (press at 0.6, release at 0.4) and a 60 ms minimum hold. In test 3, a single 0.5 threshold produced 182 key events in 10 s on a noisy probability. The gate produced 24, and still held the key for 100% of the real intent window. Raise the press threshold to 0.65 if you see stray presses: the gate was still holding the key 12% of the time outside that window. Attacks are taps; movement keys are held.

```python
# helpers.py: key gate (test 3), stage timer (section 10 checks), bar reader (state 6-8)
import time, collections, statistics, numpy as np

class KeyGate:
    def __init__(self, on=0.60, off=0.40, min_hold_s=0.06):
        self.on, self.off, self.min_hold = on, off, min_hold_s
        self.down, self.t_down = False, 0.0
    def update(self, p, now):
        if not self.down and p >= self.on:
            self.down, self.t_down = True, now; return "press"
        if self.down and p <= self.off and now - self.t_down >= self.min_hold:
            self.down = False; return "release"
        return None

class StageTimer:
    def __init__(self, names, window=600):
        self.buf = {n: collections.deque(maxlen=window) for n in names}; self.t = time.perf_counter()
    def add(self, name, ms): self.buf[name].append(ms)
    def maybe_print(self):
        if time.perf_counter() - self.t < 1.0: return
        self.t = time.perf_counter()
        print(" | ".join(f"{n} p50={statistics.median(d):.1f} p95={statistics.quantiles(d, n=20)[18]:.1f}ms"
                         for n, d in self.buf.items() if len(d) > 20))

def bar_fill(frame, y, x0, x1, bgr, tol=40):
    row = frame[y, x0:x1].astype(np.int16)
    return float((np.abs(row - bgr).max(axis=1) < tol).mean())   # 0.0 to 1.0
```

**7.4 Difficulty and drills.** Coaching needs a bot you can beat, so put a difficulty wrapper between decisions and the key gates:

| Level | Extra reaction delay | Parry timing noise (σ) | Parry success cap |
| --- | --- | --- | --- |
| Easy | +250 ms | 60 ms | 40% |
| Medium | +150 ms | 40 ms | 65% |
| Hard | +60 ms | 20 ms | 85% |
| Max | 0 | 0 | none |

Drills hide some of the policy's actions. *Parry practice* allows only one swing type (for example draw-cuts to the torso) at a steady rhythm. *Feint reading* swaps 30% of draw-cuts for a pull-back with no swing. *Pressure* keeps the bot attacking and lowers its dash threshold.

## 8. Learning loop and storage

Record everything as numbers, save images only around attacks, and use every session twice: once to train the bot and once to coach you.

**8.1 Session format.** One folder per session:

| File | Contents | Size per 30 min |
| --- | --- | --- |
| `states.npz` | float16 states (N×14), actions as packed bits, ms timestamps, intervention flag | about 2.7 MB (measured, test 6) |
| `clips/*.tar` | JPEG q90 96×96 enemy crops for each attack clip, with frame indices | about 170 MB in test 6 (synthetic images); budget 300–500 MB for real game crops |
| `hard_frames/` | full frames the detector was unsure about (confidence 0.3–0.5), at most one every 2 s | about 20–60 MB |
| `meta.json` | model versions, ping, parry offset, sensitivity, `px_per_count`, date | under 1 KB |

- **float16 is safe here.** Its largest error on the test data was 0.0005, far below detection noise. Packing the 7 action flags into bits stores each frame's actions in one byte.
- **Clip recorder:** keep the last 30 crops in a RAM ring buffer. When a windup starts, write those 30, then keep writing until 15 frames after the impact (or 1 s with no impact). Saving every frame instead would take about 0.3 GB per 30 min for almost no extra information.
- **Hard frames** are your next detector labelling batch, so you only label images the model got wrong. This is the cheapest way to improve the detector.
- **Cleanup:** keep `states.npz` forever, because it is tiny. Keep clips from the last 20 sessions, plus any session used for validation.

**8.2 Dataset rules.** Split by session, always. Keep one fixed validation session per opponent type and never train on it. Log the game date in `meta.json`, so that after a game update you can see which data comes from the old version.

**8.3 Self-correction loop (DAgger-style).** Hold an override key (e.g. Mouse4) to take control. While it is held, your inputs go to the game and are recorded with `intervention = 1`. Retrain with those frames weighted 3×. They show the bot what to do in exactly the situations it handles badly. Two or three rounds usually fix most of the drift you see in pure imitation learning.

**8.4 Optional: offline reinforcement learning.** Once imitation has plateaued, fine-tune the policy with Implicit Q-Learning (IQL) on your recorded data. IQL learns only from logged data and stays close to the behaviour in it, so it doesn't need the game as a simulator. Reward per frame: damage dealt minus damage taken, plus 0.3 for each successful parry. Accept the fine-tuned model only if it beats the imitation model by ≥ 10 percentage points in win rate over 40 rounds against the same dummy, without more false parries. Otherwise keep imitation.

**8.5 Session report.** After each session, run the same labeller on your own play and write a short report:

- **Reaction time:** time from the enemy's first readable windup frame to your defensive input (median and 90th percentile), per swing direction
- **Defence timing error:** your input time minus the ideal time (impact minus ping), so you can see whether you're early or late
- **What hits you:** wounds taken, broken down by the enemy's swing direction and opener (e.g. dash→kick, dash→downward cut)
- **Your offence:** which of your swings land and which get answered, and whether your openers follow the dash→kick→attack pattern players use
- **Mistake clips:** the five exchanges that cost you most, with your reaction point and the ideal point marked
- **Drill recommendation:** the weakest number above becomes the next drill, e.g. "downward cuts after a dash: 70 ms late, practise with the sparring partner on Medium, downward cuts only"
- **Trend** against your last 5 sessions

Added after your footage:

- **Zones:** which body zones you hit (from the event feed: body, left arm, right arm, kills) and which zones you get hit in. This targets the "protecting my torso" and "go for legs" habits that players mention.
- **Your blade at the moment of contact:** was your cursor between the opponent's blade and the zone it hit? This separates "you didn't block" from "you blocked the wrong place".
- **Distance and dashes:** the distance when exchanges start, and how many dash charges you had left when you were hit.

The report has to match the truth before you rely on it. Check 10 exchanges against a frame-by-frame review: reaction times should agree within ±1 frame (section 10).

**8.6 Training speed (lab).** The state dataset is a few MB, so put it on the GPU and slice batches from there. Decode clips to uint8 tensors once and keep them in pinned memory. Use `torch.autocast("cuda", dtype=torch.bfloat16)` and `torch.compile`. The anticipation network trains in minutes per session's worth of clips on a mid-range GPU. Check your own times: those are estimates.

## 9. Reliability safeguards

The bot must fail safe: if anything goes wrong, every key is released and input stops. All the safeguards below run in the act thread, because it is the only thread that sends input.

| Safeguard | Trigger | Action |
| --- | --- | --- |
| Kill switch | F8 | Release all keys, stop all threads, flush the recorder |
| Pause | F7 | Release all keys; perception keeps running so you can resume instantly |
| Focus guard | Roblox is not the foreground window (`GetForegroundWindow`) | Release all, send nothing until focus returns |
| Watchdog | No new detection for 250 ms, or any thread has died | Release all, pause; resume on fresh detections |
| Thread guard | Uncaught exception in any thread | Log the traceback, set the watchdog flag |
| Exit hook | Normal exit, Ctrl+C, crash | `release_all_keys()` in `finally` and `atexit` |
| Sanity limits | Mouse step > 60 px, or more than 20 key events in 100 ms | Clamp, log, and pause if it repeats |
| Config lock | Start-up | Refuse to run if model files don't match the versions in `config.toml` |

In a test with a simulated detector crash, the watchdog released all keys 33 ms after the crash and sent nothing while paused (test 10).

**Key whitelist.** Input goes out only for W, A, S, D, Shift, F, E, X (calm draw), Space (jump), left click and mouse movement. Z (lets go of the sword), M (menu) and every other key are refused at the `SendInput` wrapper, so a bad model output or a bug can't press them.

```python
# safety.py
import ctypes, threading, traceback, time, atexit
user32 = ctypes.windll.user32

def roblox_focused(hwnd):
    return user32.GetForegroundWindow() == hwnd

def guarded(target, flag: threading.Event, log):
    def run(*a, **k):
        try: target(*a, **k)
        except Exception:
            log.write(traceback.format_exc()); flag.set()
    return run

class Watchdog:
    def __init__(self, threads, release_all, stale_s=0.25):
        self.threads, self.release_all, self.stale = threads, release_all, stale_s
        self.last_good = time.perf_counter(); self.paused = False
        atexit.register(release_all)
    def fresh(self):
        self.last_good = time.perf_counter(); self.paused = False
    def ok_to_send(self, hwnd):
        bad = (time.perf_counter() - self.last_good > self.stale
               or not all(t.is_alive() for t in self.threads)
               or not roblox_focused(hwnd))
        if bad and not self.paused:
            self.release_all(); self.paused = True
        return not bad
```

Also write one log line per session with the model versions, ping, offset, gains and thresholds, so any result can be reproduced. Keep `config.toml` in git, but keep recordings out of it.

## 10. Verification

Eleven tests were run on the parts that don't need the game. Seven confirmed the design. Three changed it: the camera controller, the auto-labeller, and how parry timings are measured. One confirmed the compute cost of the GRU. The scripts are plain Python (NumPy, OpenCV, scikit-learn), so you can rerun them on your PC.

| # | What was tested | Result | Outcome |
| --- | --- | --- | --- |
| 1 | Newest-frame mailbox vs. queue (capture at 144 Hz, detector 12 ms) | Frame age when processed: median 970 ms with a queue, 3.6 ms with the mailbox | Adopted |
| 2 | Camera controllers in a simulated strafing duel (2-frame delay, ±3 px noise) | Median error: old P 16.7 px, delay-aware P + lead 8.0 px. Mean: P 28.7 px, earlier PD 32.6 px, lead 19.7 px | Lead aim adopted, PD dropped |
| 3 | Key gate on a noisy probability | Key events in 10 s: 182 → 24; held for 100% of the intent window | Adopted |
| 4 | Parry scheduling vs. ping (chart below) | Ping compensation about 90% at 10–110 ms; no compensation 96% → 24% | Ping compensation adopted |
| 5 | Label shift on a synthetic recording with 180–240 ms human reactions | Model fires 183 ms after windup start without the shift, 17 ms with it | Adopted |
| 6 | Storage formats for 30 min of play | States + actions: 8.6 MB raw → 2.7 MB (max error 0.0005). Crops 2.7 KB each; attack clips only 167 MB vs. 0.29 GB for every frame | Adopted |
| 7 | Windows `INPUT` struct layout | 40 bytes, the x64 size | Correct |
| 8 | GRU step cost (hidden 96, 30 inputs) | 15 µs in plain NumPy; 36,288 multiply-adds | CPU is fine |
| 9 | Auto-labeller unit test | First version labelled the frames before a dash as a feint; the fixed version passes | Fixed |
| 10 | Watchdog after a simulated detector crash | Keys released 33 ms after the crash; 0 inputs while paused | Adopted |

**Test 11: the doc's own code in the simulators.** `LeadAim` as written in section 6 reproduced the tested result exactly: 8.0 px median and 19.7 px mean error. `ParryScheduler` as written in section 7.1 first scored 88% across pings of 10–110 ms. It was getting 3–5 points too few because its per-type timings were measured from the animation start, while it adds them to the frame where the bot detects the windup. Measured from the detected onset, it scored 97.1%, and 97.7% with the exact wake-up timer. Both fixes are now in section 7.1.

**Test 14: reading the HUD from your footage.** A colour reader on the 20-segment bar counted the segments correctly on all six frames checked by eye (20, 16, 19, 20, 9 and 17, on both red and black bars). Run on every frame of the video, it produced 62 raw changes. Most were flicker as your own sword passed over the bar. A 9-frame median filter cut that to 29, and the 0.5 s hold in 5.2 is there for the rest. Keep the filter, and don't treat single-frame changes as hits.

**Tests 15–18 (section 0c has the full context).**

| # | What was tested | Result | Outcome |
| --- | --- | --- | --- |
| 15 | Swing length in your footage (red-trail tracking, 59–69 s) | 3 swings: 50, 150 and 167 ms | Capture at 120–144 fps; coach the pull-back |
| 16 | Reading HUD text from your footage | Live generic OCR: ping 2/24, score 4/24, \~140 ms per read. Offline event feed: 13/15 events, 11/15 with body part | Digit templates live; feed OCR offline with voting |
| 17 | Mouse output: regression vs. 20 bins (synthetic two-choice player) | Realistic moves 0.4% vs. 82.5%; average movement 5.8 vs. 36.2 px/frame (human 35.9) | Bins adopted (7.2) |
| 18 | Blade-tip prediction and early zone reading (synthetic swings) | 100 ms ahead: 19.9 px learned vs. 51.0 px extrapolated (60 fps); zone readable after \~67 ms of pull-back (60 fps), partly from 33 ms (120 fps) | Learned predictor confirmed; 120 fps+ |

**Tests 19–20 (sections 12–13).** Test 19: the replay bench ran all 5,016 frames of your montage with the health-bar stage at 0.34 ms per frame (p95 0.54 ms), and turned 62 raw flickers into 3 hit events. Test 20: the Studio label barcode decoded 1,999 of 2,000 frames exactly under colour noise (σ 18) and blur, rejected 1 by CRC, and returned no wrong labels. The Luau CRC method matched the Python decoder in 500 of 500 random cases. The label writer produced valid YOLO-pose lines (26 fields each) and blanked the barcode before saving. Not tested: the Luau scripts themselves, which need Studio (13.7 lists the checks).

&#91;embedded content: test 4 · simulated duel, 4 pings × 3 strategies\]

A single delay for both attack types misses most parries at any ping. Per-type delays work only at the ping they were tuned for. Predicting the impact and subtracting ping holds steady, and its ceiling is set by attack-type accuracy (92% in this run). A pure time-to-impact regression with ±40 ms error reached about 89%, so either input to the scheduler works once it passes the section 5 checks.

**What the simulations assumed.** Windup lengths of 320 and 560 ms (±40 ms), a ±90 ms parry window, 20% feints, an 8 ms pipeline, 92% type accuracy and 70% feint recall. These numbers were made up for the test. Your labels give the real windup lengths, and the calibration sweep gives the real parry window. Re-run test 4 with your values before you trust the percentages. Your footage suggests real swings are much shorter (about 0.1–0.25 s), so success will be lower unless the anticipation network reads the pull-back early.

**What you must check on your PC.** None of the following can be tested without the game and your GPU:

| Check | How | Pass |
| --- | --- | --- |
| Detector speed | `StageTimer`, detect stage | p95 ≤ 5 ms |
| End-to-end latency | `StageTimer`, capture → input | p95 ≤ 12 ms |
| Detector accuracy | `yolo val` on the held-out session | windup recall ≥ 0.85 at conf 0.3 |
| Anticipation network | held-out session | type ≥ 90%, time-to-impact median error ≤ 40 ms, feint recall ≥ 60% with ≤ 10% false feints |
| Aim | dojo dummy strafing, log `aim_err` | median ≤ 10 px |
| Parry | 50 attacks vs. dummy after calibration | ≥ 80% success; ≤ 30% of feints parried |
| Policy | 40 rounds vs. dummy per model version | win rate ≥ previous version |
| Soak test | 30 min with alt-tab, window moves, F7/F8 | zero stuck keys, zero input while unfocused |
| Coaching report | compare 10 parries against frame-by-frame review | reaction times within ±1 frame |

## 11. Build order

Build in this order. Don't start a step until the previous step's check passes, because each one depends on the one before it.

**Part 1: the coach (nothing sent to the game)**

1. **Capture and vision threads with mailboxes, `StageTimer`, and YOLO26n retrained on swing-direction classes, exported as an FP16 engine** (half a day). Check: detector p95 ≤ 5 ms; windup recall ≥ 0.85.
2. **Recorder v2.** Record 3–4 sessions of your own duels, 20 min each, and set one aside for validation (one evening). Check: file sizes match 8.1, and the clips open. Step 2b: also collect raw, unedited Akayuki recordings from other players. The HUD labels them for the anticipation net, and an inverse-dynamics model trained on your own recordings (where your mouse movement was logged) recovers their mouse movement for pretraining the policy (section 0c).
3. **Auto-labeller and anticipation network** (half a day). Check: section 5.5.
4. **Session report, mistake clips and drill recommendations.** This is the first usable coach (2 h). Check: reaction times agree with a frame-by-frame review within ±1 frame.
5. **Practice cues and the tells library** (1 h). Check: in the dojo, the cue sounds before impact on ≥ 90% of swings.

**Part 2: sparring partner and auto-play (sends input; first settle the section 0 questions)**

6. **Safeguards and the key whitelist** (1 h). Check: the kill switch, focus guard and whitelist all hold during a 5-minute test.
7. **Q lock-on, and lead aim only if lock-on falls short** (1 h). Check: median aim error ≤ 10 px on a strafing dummy.
8. **Timed defence scheduler using the real defence mechanic, plus the calibration routine** (1 h). Check: ≥ 80% successful defences against the dummy.
9. **Policy GRU with swing gestures, kicks and dashes, then key gates and difficulty levels** (2 h). Check: the win rate beats the previous version over 40 rounds.
10. **Self-correction loop, then optional upgrades one at a time** (ongoing).

## 12. Next ideas

Build the replay test bench and the Roblox Studio recreation (section 13) first: every other idea gets cheaper once those two exist.

| # | Idea | What it gives you | Effort | Payoff |
| --- | --- | --- | --- | --- |
| 1 | **Replay test bench** (below) | Every change scored on the same recorded footage in minutes, without playing | 1 h (code below) | Very high |
| 2 | **Roblox Studio recreation** (section 13) | Unlimited frames with exact keypoints, zones and contact times, no hand labelling | 2–4 evenings | Very high |
| 3 | Pre-label with a large model, then correct by hand | Keypoint labelling several times faster | 1 h | High |
| 4 | Difficulty that adjusts itself | The sparring bot tunes its reaction delay to keep your success near 70%, plus a running skill rating per drill | 2 h | High |
| 5 | Overlays on mistake clips | Predicted blade path, threatened zone and the tell moment drawn on your replays | 2 h | High |
| 6 | Opponent profiles | Each opponent's habits ("legs 60%", "dash → kick opener") before a rematch | 3 h | Medium |
| 7 | Sensitivity and mouse check | Your swing speed, path smoothness and overshoot, comparing sensitivity settings on the same drill | 2 h | Medium |
| 8 | Input-lag audit | Mouse polling rate, refresh rate and click-to-screen delay; 20–30 ms saved is free reaction time | 1 h | Medium |
| 9 | Auto-montages | The event feed marks kills and severs, so a script cuts each session's best exchanges | 1 h | Fun |
| 10 | Sound as an input | Swing whooshes and blade clashes sharpen the contact labels and could drive practice cues | 1 day | Medium |
| 11 | Calibrated confidence | Several models trained on different splits; practice cues fire only when they agree | 2 h | Medium |
| 12 | Experiment tracking | MLflow or Weights & Biases logging of every dataset, config and result | 1 h | Medium |

Only use other players' recordings that are public or shared with their agreement. Keep the sparring bot to private servers, and never run it on a second account against yourself.

**12.1 Replay test bench.** It feeds a recorded session through the pipeline stages with the original frame timing. It replaces the DXcam thread, so the stage code is the same code that runs live. Add each stage (detector, anticipation net, labeller) as a function that takes a frame and returns numbers. Run it with `--realtime` to reproduce live timing and dropped frames, or without it to go as fast as possible.

```python
# replay_bench.py
import cv2, time, json, sys, numpy as np, collections, statistics

class VideoSource:
    """Stand-in for the DXcam thread: yields (t, frame) at the video's own timing."""
    def __init__(self, path, realtime=False):
        self.cap = cv2.VideoCapture(path); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60
        self.realtime = realtime
    def __iter__(self):
        i, t0 = 0, time.perf_counter()
        while True:
            ok, f = self.cap.read()
            if not ok: return
            t = i / self.fps
            if self.realtime:
                lag = t - (time.perf_counter() - t0)
                if lag > 0: time.sleep(lag)
            yield t, f; i += 1

class HealthBar:
    """Stage: 20-segment bar reader with the 0.5 s persistence filter (5.2)."""
    XS = np.linspace(646, 1274, 20).astype(int)          # 1920x1080 HUD layout
    def __init__(self, hold_s=0.5):
        self.hold, self.cand, self.cand_t, self.value, self.events = hold_s, None, 0, None, []
    def __call__(self, f, t):
        hsv = cv2.cvtColor(f[1010:1040], cv2.COLOR_BGR2HSV); n = 0
        for x in self.XS:
            h, s, v = hsv[8:22, x - 6:x + 6].reshape(-1, 3).mean(0)
            n += int((s > 120 and v > 80) or v < 70)
        if n != self.cand: self.cand, self.cand_t = n, t
        if self.cand != self.value and t - self.cand_t >= self.hold:
            if self.value is not None and self.cand < self.value:
                self.events.append(("hit_taken", round(self.cand_t, 2), self.value, self.cand))
            self.value = self.cand
        return {"bar": n, "bar_filtered": self.value}

def run(path, stages, realtime=False):
    timings = collections.defaultdict(list); rows = []
    for t, f in VideoSource(path, realtime):
        row = {"t": round(t, 3)}
        for name, stage in stages.items():
            t0 = time.perf_counter(); row.update(stage(f, t))
            timings[name].append((time.perf_counter() - t0) * 1e3)
        rows.append(row)
    for name, d in timings.items():
        print(f"{name}: p50 {statistics.median(d):.2f} ms, p95 {statistics.quantiles(d, n=20)[18]:.2f} ms")
    return rows

if __name__ == "__main__":
    bar = HealthBar()
    run(sys.argv[1], {"healthbar": bar}, realtime="--realtime" in sys.argv)
    json.dump({"events": bar.events}, open("bench_result.json", "w"))   # compare runs with a diff
```

Tested on your montage (test 19). It processed all 5,016 frames, with the bar stage taking 0.34 ms per frame (p95 0.54 ms). The persistence filter turned 62 raw flickers into 3 hit events, at 21.1 s, 33.2 s and 50.5 s. Keep a folder of 5–10 raw sessions with hand-checked events, and accept a change only if its scores on that folder don't get worse.

## 13. Roblox Studio recreation for training data

Build a private Studio place that looks and moves like an Akayuki duel, and let it generate labelled training frames on its own. Every frame comes with exact keypoints for both fighters (head, chest, hips, hands, hilt, blade tip), bounding boxes, the zone under attack, the swing phase and the time to contact. That covers the most expensive labels in this plan: blade-tip keypoints by hand, and attack timings measured from real fights. The synthetic frames are for **pretraining**. Fine-tuning on a few hundred real frames is still required, and section 13.6 decides from numbers whether the recreation earned its place.

**What it can't do.** It can't reproduce Akayuki's exact physics, animations or hit rules, because those are the game's own. The recreation only needs to be close enough in *appearance* (blocky R15 fighters, a katana, snowy arenas, varied lighting) and in *timing* (swing lengths sampled from your measurements) for the detector and the anticipation net to learn from it. Don't copy or extract Akayuki's own assets. Build generic look-alikes, keep the place private, and never publish it.

### 13.1 Build steps

| # | Step | Time | Done when |
| --- | --- | --- | --- |
| 1 | **Arenas.** 3–4 flat arenas (snow terrain, torii gates, stone lanterns, blocky cherry trees, fences), each with two parts named `SpawnA` and `SpawnB`, grouped in `Workspace.Arenas`. Add `Workspace.Weather` with snow `ParticleEmitter`s, plus an `Atmosphere` and a `ColorCorrectionEffect` in `Lighting` | 2–3 h | You can't immediately tell a screenshot from the real game at a glance |
| 2 | **Katana model** in `ReplicatedStorage.Katana`. A `Handle` part with the blade along its −Z axis and the pivot at the grip, two `Attachment`s named `Hilt` and `Tip`, and a `Trail` between two attachments on the blade | 30 min | The trail looks like the real blade trails |
| 3 | **OutfitBuilder** server script (13.2): 40+ randomised R15 fighters in `ReplicatedStorage.Outfits` | 30 min | 40 distinct outfits appear |
| 4 | **SwingLibrary** module: swing timings and shapes sampled from your recordings (13.4) | 1 h | Pull-back and arc lengths match your measured distribution |
| 5 | **SynthDriver** local script (13.3): spawns two fighters, plays swings, moves the camera over your shoulder, randomises the world, and draws the label barcode | 2 h | Play mode runs and the corner barcode changes every frame |
| 6 | **Capture and check** (13.5): Python decodes the barcode, saves images and labels, and draws the keypoints back onto 50 frames | 1 h | Drawn points sit on the hands, hilt and tip within 2 px. If the hands lag by one frame, shift those labels by one frame |
| 7 | **Generate 50,000 frames** | \~15 min at 60 fps | No more than 1% of frames rejected by the CRC check |
| 8 | **Train and compare** (13.6) | 1 evening | Decision made from the numbers |

Settings for capture: Windows display scaling at 100%, so one GUI pixel equals one screen pixel; Studio frame rate capped at 60; the Studio window maximised; and capture only the 3D viewport.

### 13.2 OutfitBuilder (Script in ServerScriptService)

Outfits have to be built on the server, because `CreateHumanoidModelFromDescription` is server-only. Fill the ID lists with catalog items you pick yourself, in a range of styles: hair, hats, armour, kimonos.

```lua
-- ServerScriptService/OutfitBuilder
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local rng = Random.new(7)

local SHIRTS = { --[[ catalog shirt IDs ]] }
local PANTS = { --[[ catalog pants IDs ]] }
local HAIR = { --[[ hair accessory IDs ]] }
local HATS = { --[[ hat / mask accessory IDs, optional ]] }

local folder = Instance.new("Folder"); folder.Name = "Outfits"; folder.Parent = RS
local function pick(t) return #t > 0 and t[rng:NextInteger(1, #t)] or 0 end

for i = 1, 40 do
    local d = Instance.new("HumanoidDescription")
    local skin = Color3.fromHSV(rng:NextNumber(0.03, 0.1), rng:NextNumber(0.2, 0.6), rng:NextNumber(0.35, 1))
    d.HeadColor, d.TorsoColor = skin, skin
    d.LeftArmColor, d.RightArmColor, d.LeftLegColor, d.RightLegColor = skin, skin, skin, skin
    d.Shirt, d.Pants = pick(SHIRTS), pick(PANTS)
    d.HairAccessory = tostring(pick(HAIR))
    if rng:NextNumber() < 0.4 then d.HatAccessory = tostring(pick(HATS)) end
    local ok, model = pcall(Players.CreateHumanoidModelFromDescription, Players, d, Enum.HumanoidRigType.R15)
    if ok then model.Name = "Fighter" .. i; model.Parent = folder end
end
```

### 13.3 SynthDriver (LocalScript in StarterPlayerScripts)

This runs in Play mode. Each clip picks an arena, two outfits, a distance, lighting and a camera offset, then plays one swing: idle, then pull-back, then arc into a chosen zone of your fighter. Every rendered frame, the labels are computed by projecting the parts to the screen with `WorldToViewportPoint` and written into a 96-square colour barcode in the top-left corner. The barcode format matches `framecode.py` exactly. Its CRC method passed a 500/500 equivalence check against the Python decoder (test 20).

```lua
-- StarterPlayerScripts/SynthDriver
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Lighting = game:GetService("Lighting")
local RS = game:GetService("ReplicatedStorage")

local FPS, SEED = 60, 1
local rng = Random.new(SEED)
local cam = workspace.CurrentCamera
local outfits = RS:WaitForChild("Outfits")
local katana = RS:WaitForChild("Katana")
local arenas = workspace:WaitForChild("Arenas"):GetChildren()
local swings = require(RS:WaitForChild("SwingLibrary"))   -- {pull_ms, arc_ms, side, lift, bulge}

local LEVELS = {0, 85, 170, 255}
local SQ, COLS, ROWS = 6, 48, 2
local ZONES = {head = 1, torso = 2, left_arm = 3, right_arm = 4, legs = 5}
local ZONE_PART = {head = "Head", torso = "UpperTorso", left_arm = "LeftUpperArm",
                   right_arm = "RightUpperArm", legs = "LeftUpperLeg"}
local ZONE_LIST = {"head", "torso", "left_arm", "right_arm", "legs"}
local GRIP = CFrame.new()   -- adjust so the Hilt attachment sits in the hand

-- label barcode -------------------------------------------------------------
local gui = Instance.new("ScreenGui")
gui.IgnoreGuiInset, gui.ResetOnSpawn, gui.DisplayOrder = true, false, 1000
gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
local squares = {}
for i = 0, COLS * ROWS - 1 do
    local f = Instance.new("Frame")
    f.BorderSizePixel, f.Size = 0, UDim2.fromOffset(SQ, SQ)
    f.Position = UDim2.fromOffset((i % COLS) * SQ, math.floor(i / COLS) * SQ)
    f.Parent = gui; squares[i + 1] = f
end

local function push(bits, v, n)
    v = math.clamp(math.floor(v), 0, 2 ^ n - 1)
    for i = n - 1, 0, -1 do table.insert(bits, bit32.band(bit32.rshift(v, i), 1)) end
end

local function crc32(bits)               -- same as zlib.crc32 over the bits packed MSB-first
    local crc = 0xFFFFFFFF
    for i = 1, #bits, 8 do
        local byte = 0
        for j = 0, 7 do byte = byte * 2 + (bits[i + j] or 0) end
        crc = bit32.bxor(crc, byte)
        for _ = 1, 8 do
            if bit32.band(crc, 1) == 1 then crc = bit32.bxor(bit32.rshift(crc, 1), 0xEDB88320)
            else crc = bit32.rshift(crc, 1) end
        end
    end
    return bit32.bxor(crc, 0xFFFFFFFF)
end

local function drawCode(payload)
    local bits = {}
    push(bits, bit32.band(crc32(payload), 0xFFFF), 16)
    for _, b in ipairs(payload) do table.insert(bits, b) end
    for i = 1, COLS * ROWS do
        local function b(k) return bits[(i - 1) * 6 + k] or 0 end
        squares[i].BackgroundColor3 = Color3.fromRGB(
            LEVELS[b(1) * 2 + b(2) + 1], LEVELS[b(3) * 2 + b(4) + 1], LEVELS[b(5) * 2 + b(6) + 1])
    end
end

-- projection ----------------------------------------------------------------
local rayParams = RaycastParams.new()
rayParams.FilterType = Enum.RaycastFilterType.Exclude
local CORNERS = {}
for _, x in ipairs({-1, 1}) do for _, y in ipairs({-1, 1}) do for _, z in ipairs({-1, 1}) do
    table.insert(CORNERS, Vector3.new(x, y, z)) end end end

local function project(worldPos, owner)   -- screen x, y, visible (on screen and not hidden by the world)
    local p, onScreen = cam:WorldToViewportPoint(worldPos)
    if not onScreen or p.Z <= 0 then return 0, 0, 0 end
    local origin = cam.CFrame.Position
    local hit = workspace:Raycast(origin, (worldPos - origin) * 0.98, rayParams)
    return p.X, p.Y, (hit == nil or hit.Instance:IsDescendantOf(owner)) and 1 or 0
end

local function box(model)
    local x1, y1, x2, y2 = math.huge, math.huge, -math.huge, -math.huge
    for _, part in ipairs(model:GetDescendants()) do
        if part:IsA("BasePart") and part.Transparency < 1 then
            for _, c in ipairs(CORNERS) do
                local p = cam:WorldToViewportPoint(part.CFrame:PointToWorldSpace(part.Size / 2 * c))
                x1, y1 = math.min(x1, p.X), math.min(y1, p.Y)
                x2, y2 = math.max(x2, p.X), math.max(y2, p.Y)
            end
        end
    end
    local v = cam.ViewportSize
    return math.clamp(x1, 0, v.X), math.clamp(y1, 0, v.Y), math.clamp(x2, 0, v.X), math.clamp(y2, 0, v.Y)
end

-- fighters ------------------------------------------------------------------
local function spawnFighter(cf)
    local list = outfits:GetChildren()
    local rig = list[rng:NextInteger(1, #list)]:Clone()
    rig.Parent = workspace; rig:PivotTo(cf)
    rig.HumanoidRootPart.Anchored = true
    local sword = katana:Clone(); sword.Parent = rig
    for _, p in ipairs(sword:GetDescendants()) do
        if p:IsA("BasePart") then p.Anchored, p.CanCollide = true, false end
    end
    local target = Instance.new("Attachment"); target.Parent = workspace.Terrain
    local ik = Instance.new("IKControl")
    ik.Type, ik.ChainRoot, ik.EndEffector, ik.Target = Enum.IKControlType.Position, rig.RightUpperArm, rig.RightHand, target
    ik.Parent = rig.Humanoid
    return {rig = rig, sword = sword, target = target}
end

local function placeSword(f)              -- the blade points from the hand toward the cursor target
    local hand = f.rig.RightHand.Position
    local dir = f.target.WorldPosition - hand
    if dir.Magnitude < 0.1 then dir = f.rig.HumanoidRootPart.CFrame.LookVector end
    f.sword:PivotTo(CFrame.lookAt(hand, hand + dir.Unit) * GRIP)
end

-- swings --------------------------------------------------------------------
local function planSwing(opp, me)
    local sw = swings[rng:NextInteger(1, #swings)]
    local zone = ZONE_LIST[rng:NextInteger(1, #ZONE_LIST)]
    local root = opp.rig.HumanoidRootPart.CFrame
    local Z = me.rig[ZONE_PART[zone]].Position
    local S = opp.rig.RightUpperArm.Position + root.LookVector * 1.5
    local P = S + (S - Z).Unit * 1.5 + root.RightVector * sw.side * 2 + Vector3.new(0, sw.lift, 0)
    local C = (P + Z) / 2 + root.RightVector * sw.bulge * 3
    return {zone = zone, S = S, P = P, C = C, Z = Z, f = 0,
            n0 = math.floor(rng:NextNumber(0.2, 0.6) * FPS),
            n1 = math.max(2, math.floor(sw.pull_ms / 1000 * FPS)),
            n2 = math.max(2, math.floor(sw.arc_ms / 1000 * FPS))}
end

local function swingStep(s, opp)          -- returns phase (0 idle, 1 pull-back, 2 arc) and ms to contact
    s.f += 1
    local f = s.f
    if f <= s.n0 then
        opp.target.WorldPosition = s.S + Vector3.new(math.sin(f * 0.2) * 0.2, 0, 0); return 0, 1023
    end
    f -= s.n0
    if f <= s.n1 then
        local a = f / s.n1; a = a * a * (3 - 2 * a)
        opp.target.WorldPosition = s.S:Lerp(s.P, a)
        return 1, ((s.n1 - f) + s.n2) / FPS * 1000
    end
    f -= s.n1
    if f <= s.n2 then
        local a = f / s.n2
        opp.target.WorldPosition = (1 - a) ^ 2 * s.P + 2 * (1 - a) * a * s.C + a ^ 2 * s.Z
        return 2, (s.n2 - f) / FPS * 1000
    end
    return nil
end

-- world randomisation -------------------------------------------------------
local TINTS = {Color3.fromRGB(255, 190, 220), Color3.fromRGB(180, 200, 255), Color3.new(1, 1, 1)}
local function randomizeWorld()
    Lighting.ClockTime = rng:NextNumber(0, 24)
    local atm = Lighting:FindFirstChildOfClass("Atmosphere")
    if atm then atm.Density, atm.Haze = rng:NextNumber(0.2, 0.55), rng:NextNumber(0, 2) end
    local cc = Lighting:FindFirstChildOfClass("ColorCorrectionEffect")
    if cc then
        cc.TintColor = Color3.new(1, 1, 1):Lerp(TINTS[rng:NextInteger(1, #TINTS)], rng:NextNumber(0, 0.6))
        cc.Brightness = rng:NextNumber(-0.1, 0.1)
    end
    for _, e in ipairs(workspace.Weather:GetDescendants()) do
        if e:IsA("ParticleEmitter") then e.Rate = rng:NextNumber(0, 300) end
    end
    cam.FieldOfView = rng:NextNumber(65, 80)
end

-- main loop -----------------------------------------------------------------
cam.CameraType = Enum.CameraType.Scriptable
local frame, opp, me, swing, camOffset = 0, nil, nil, nil, nil

local function newClip()
    if opp then opp.rig:Destroy(); opp.target:Destroy(); me.rig:Destroy(); me.target:Destroy() end
    local arena = arenas[rng:NextInteger(1, #arenas)]
    local a = arena.SpawnA.Position
    local b = a + CFrame.Angles(0, rng:NextNumber(0, 2 * math.pi), 0).LookVector * rng:NextNumber(4, 11)
    me, opp = spawnFighter(CFrame.lookAt(a, b)), spawnFighter(CFrame.lookAt(b, a))
    camOffset = CFrame.new(rng:NextNumber(-0.5, 1.5), rng:NextNumber(2, 3.5), rng:NextNumber(7, 11))
    randomizeWorld()
    swing = planSwing(opp, me)
end
newClip()

RunService:BindToRenderStep("SynthLabels", Enum.RenderPriority.Camera.Value + 1, function()
    local phase, tti = swingStep(swing, opp)
    if phase == nil then newClip(); return end
    frame += 1
    me.target.WorldPosition = me.rig.RightHand.Position + me.rig.HumanoidRootPart.CFrame.LookVector * 1.5
    placeSword(opp); placeSword(me)
    local eye = (me.rig.HumanoidRootPart.CFrame * camOffset).Position
    cam.CFrame = CFrame.lookAt(eye, opp.rig.UpperTorso.Position)

    local bits = {}
    push(bits, frame % 2 ^ 20, 20)
    push(bits, phase == 0 and 0 or ZONES[swing.zone], 3)
    push(bits, phase, 2)
    push(bits, tti, 10)
    for _, f in ipairs({opp, me}) do
        local x1, y1, x2, y2 = box(f.rig)
        push(bits, x1, 11); push(bits, y1, 11); push(bits, x2, 11); push(bits, y2, 11)
        local pts = {f.rig.Head.Position, f.rig.UpperTorso.Position, f.rig.LowerTorso.Position,
                     f.rig.LeftHand.Position, f.rig.RightHand.Position,
                     f.sword.Handle.Hilt.WorldPosition, f.sword.Handle.Tip.WorldPosition}
        for _, wp in ipairs(pts) do
            local x, y, v = project(wp, f.rig)
            push(bits, x, 11); push(bits, y, 11); push(bits, v, 1)
        end
    end
    drawCode(bits)
end)
```

Deliberately left out: bystanders. Their boxes aren't in the barcode, so they would teach the detector to ignore real fighters. The live system picks the opponent by name matching instead (4.2). Your own fighter currently holds a guard; once this works, drive it with your own recorded block motions so the "me" side looks realistic too.

### 13.4 SwingLibrary from your recordings

The module is a list of swings, each with `pull_ms`, `arc_ms`, `side` (−1 or 1), `lift` (studs) and `bulge` (−1 to 1). Fill it from your recordings, not by guessing. Pull-back and arc lengths come from the labeller in 5.2, using your opponents' tip speed. `side`, `lift` and `bulge` come from the shape of the tip path on screen. Until you have recordings, seed it from test 15 (arcs of 50–170 ms) and pull-backs of 100–200 ms. Then replace the seed values as soon as real ones exist, because the anticipation net learns these timings.

```lua
-- ReplicatedStorage/SwingLibrary (ModuleScript), generated by a Python script from your labels
return {
    {pull_ms = 140, arc_ms = 150, side = 1, lift = 0.5, bulge = 0.3},
    {pull_ms = 180, arc_ms = 60, side = -1, lift = -0.4, bulge = -0.6},
    -- ... hundreds of rows sampled from your recordings
}
```

### 13.5 Capture, decode and write labels (Python)

Run this while Studio is in Play mode. Only frames whose barcode passes the CRC are kept, and each frame number is saved once, so dropped or repeated frames can never pair an image with the wrong labels. The barcode is overwritten with noise before saving, so no model can learn from it. The output is the YOLO pose format with 7 keypoints, plus a JSON-lines file for the anticipation net.

```python
# synth_capture.py  (framecode.py from the test bundle must be next to it)
import dxcam, cv2, numpy as np, os, json
from framecode import decode, KP, SQ, COLS, ROWS

REGION = (0, 0, 1920, 1080)          # the Studio 3D viewport on screen: set yours
OUT, TARGET = "synth", 50_000
os.makedirs(f"{OUT}/images", exist_ok=True); os.makedirs(f"{OUT}/labels", exist_ok=True)
rng, seen, saved, rejected = np.random.default_rng(0), set(), 0, 0
cam = dxcam.create(output_color="BGR"); cam.start(region=REGION, target_fps=60)
try:
    with open(f"{OUT}/anticip.jsonl", "a") as meta:
        while saved < TARGET:
            f = cam.get_latest_frame()
            lbl = decode(f[:ROWS * SQ, :COLS * SQ])
            if lbl is None: rejected += 1; continue
            if lbl["frame"] in seen: continue
            seen.add(lbl["frame"])
            f = f.copy(); f[:ROWS * SQ, :COLS * SQ] = rng.integers(0, 255, (ROWS * SQ, COLS * SQ, 3))
            h, w = f.shape[:2]; lines = []
            for who in ("opp", "me"):
                x1, y1, x2, y2 = lbl[who + "_box"]
                if x2 - x1 < 4 or y2 - y1 < 4: continue
                kp = []
                for x, y, v in (lbl[who][k] for k in KP):
                    inside = 0 < x < w and 0 < y < h
                    vis = 2 if v else (1 if inside else 0)        # 2 visible, 1 hidden, 0 off-screen
                    kp.append(f"{x / w:.5f} {y / h:.5f} {vis}" if vis else "0 0 0")
                lines.append(f"0 {(x1 + x2) / 2 / w:.5f} {(y1 + y2) / 2 / h:.5f} "
                             f"{(x2 - x1) / w:.5f} {(y2 - y1) / h:.5f} " + " ".join(kp))
            name = f"{lbl['frame']:07d}"
            cv2.imwrite(f"{OUT}/images/{name}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(f"{OUT}/labels/{name}.txt", "w").write("\n".join(lines))
            meta.write(json.dumps({k: lbl[k] for k in ("frame", "zone", "phase", "tti_ms", "opp")}) + "\n")
            saved += 1
finally:
    cam.stop(); print(f"saved {saved}, rejected by CRC {rejected}")
```

In the dataset YAML, set `kpt_shape: [7, 3]` and `flip_idx: [0, 1, 2, 4, 3, 5, 6]`. The flip index swaps the left and right hand when images are mirrored for augmentation.

### 13.6 Does it help? The comparison that decides

Hand-label one test set of 200 real frames from raw sessions (not the montage) and never train on it. Then train four detectors:

| Run | Training data | Keep the recreation if… |
| --- | --- | --- |
| A | 300 real frames | baseline |
| B | 50,000 synthetic frames only | shows how big the gap between Studio and the real game is |
| C | pretrain on B, then fine-tune on the same 300 real frames | **C beats A by ≥ 5 points on blade-tip accuracy (keypoints within 10 px)** |
| D | C + 100 more real frames | shows whether more real labels are still worth the time |

Run the same comparison for the anticipation net: pretrain on synthetic swing clips, fine-tune on your recordings, and score zone accuracy and time-to-contact error on your held-out real session. If C doesn't beat A, the recreation is too far from the real game. First fix whatever shows in run B's mistakes, usually lighting, outfits or blade look, then try again.

### 13.7 Checks before trusting the labels

- [ ] Barcode round trip: show a fixed known label in Studio, capture it, and confirm `decode` returns it exactly.
- [ ] Overlay check on 50 frames: drawn keypoints within 2 px of the hands, hilt and tip, and boxes tight around each fighter.
- [ ] Timing check: `phase` turns 2 exactly when the arc starts on screen, and `tti_ms` reaches 0 at contact.
- [ ] CRC rejection rate under 1%. If it's higher, check display scaling and turn off any Studio overlay covering the corner.

The Python side (barcode encode/decode, CRC, label format) was tested in v1 (test 20: 1,999 of 2,000 noisy frames decoded exactly, 1 rejected, 0 silently wrong). The Luau scripts were written for this doc but could not be run here. The four checks above are how you verify them in Studio.

**Implemented (Prompt 9, 2 Dec 2026):** `studio/` holds the reviewed Luau (`studio/lua/`), barcode v2 (12-bit coordinates for a 2560-wide screen, blade type per fighter, clip/arena ids; `studio/framecode.py`, test 20 now also checks 61 vectors encoded by the Luau in Studio), capture, overlay check, dataset build in the `pose/` layout, the seed SwingLibrary generator and the A/B/C/D script. The step-by-step list, with all four checks above and all 6 blades, is `studio/CHECKLIST.md`. The code blocks in 13.2-13.5 are the design versions (also in `reference_code/`).

## 14. Code optimisation

Most of the speed comes from avoiding stalls and unneeded copies, not from clever Python. Work through the list below in order. Change one thing at a time, and keep a change only if p95 latency on the replay bench (12.1) gets better. The p95 matters more than the average, because the occasional slow frame is what loses an exchange.

| # | Technique | Where | Expected effect | Status |
| --- | --- | --- | --- | --- |
| 1 | Measure every stage (`StageTimer`, replay bench, `torch.profiler`) | everywhere | shows where time actually goes | do first |
| 2 | Image work on the GPU, minimal copies, TensorRT engine called directly (14.1) | vision thread | usually the biggest single cut | measure `predict()` vs. engine on your PC |
| 3 | CUDA graphs for the small networks (14.2) | anticipation net, policy | removes launch overhead, which is most of their time | from published guidance (section 0c) |
| 4 | Garbage collector paused during rounds (14.3) | act thread | removes random p95 spikes | standard Python technique |
| 5 | No allocation in the hot loop; vectorised HUD reads (14.3) | all threads | small but steady | test 21: bar reader 307 → 206 µs, same result |
| 6 | Threads, not processes; priority, timer and thread settings (14.4) | process | steadier frame timing | design already does this |
| 7 | Training speed (14.5) | lab | faster experiments | — |

With points 1–6 in place, the section 2 target of ≤ 12 ms from capture to input (p95) is realistic. The engine timings in this doc come from published benchmarks, not your PC, so confirm them with `StageTimer`.

### 14.1 Detector: call the TensorRT engine directly

`predict()` adds Python pre- and post-processing on every frame. The runner below skips it: one pinned buffer for the crop, colour conversion and scaling on the GPU, one engine call, and only the confident rows copied back. All buffers are allocated once.

```python
# trt_detector.py  (TensorRT 10 Python API + PyTorch for GPU buffers)
import json, numpy as np, tensorrt as trt, torch

class TRTDetector:
    def __init__(self, engine_path, size=640, conf=0.30, use_graph=True):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            data = f.read()
        try:                                   # Ultralytics prepends a metadata header
            n = int.from_bytes(data[:4], "little"); json.loads(data[4:4 + n]); data = data[4 + n:]
        except Exception:
            pass                               # plain TensorRT engine
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(data)
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.size, self.conf = size, conf
        self.buf = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = torch.float16 if self.engine.get_tensor_dtype(name) == trt.DataType.HALF else torch.float32
            self.buf[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, self.buf[name].data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT: self.inp = name
            else: self.out = name
        print("engine I/O:", {k: tuple(v.shape) for k, v in self.buf.items()})   # check the layout once
        self.host = torch.empty((size, size, 3), dtype=torch.uint8).pin_memory()
        self.dev = torch.empty((size, size, 3), dtype=torch.uint8, device="cuda")
        self.graph = None
        if use_graph:
            try:
                with torch.cuda.stream(self.stream):
                    for _ in range(3): self._enqueue()          # warm-up before capture
                    self.stream.synchronize()
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=self.stream):
                        self._enqueue()
            except Exception as e:
                print("CUDA graph capture failed, running without it:", e); self.graph = None

    def _enqueue(self):
        x = self.dev.permute(2, 0, 1).flip(0)               # HWC BGR -> CHW RGB, on the GPU
        self.buf[self.inp][0].copy_(x.to(self.buf[self.inp].dtype).div_(255))
        self.ctx.execute_async_v3(self.stream.cuda_stream)

    def __call__(self, crop_bgr: np.ndarray):
        """crop_bgr: uint8 (size, size, 3) from the capture thread. Returns a small numpy array of rows."""
        self.host.numpy()[:] = crop_bgr                     # one CPU copy into pinned memory
        with torch.cuda.stream(self.stream):
            self.dev.copy_(self.host, non_blocking=True)    # one upload
            if self.graph is not None: self.graph.replay()
            else: self._enqueue()
            out = self.buf[self.out][0]
            keep = out[out[:, 4] > self.conf]               # filter on the GPU (YOLO26 end-to-end: one row per detection)
            rows = keep.float().cpu()                       # only the small result comes back
        return rows.numpy()
```

Check the output layout once with the printed shapes. A YOLO26 end-to-end pose engine returns one row per detection: box, confidence, class, then the keypoints. If yours differs, adapt the column numbers in the confidence filter. Then compare this runner with `predict()` on the replay bench. Keep whichever is faster at p95 and gives the same boxes.

### 14.2 CUDA graphs for the anticipation net and policy

For these small networks the GPU maths takes microseconds, and the time goes on launching each operation. A CUDA graph records all the launches once and replays them as one. Shapes must stay fixed (batch 1, 96×96), and every frame copies into the *same* buffers.

```python
import torch
net = Anticipator().cuda().eval().half()
static_crop = torch.zeros(1, 1, 3, 96, 96, device="cuda", dtype=torch.uint8)
static_aux = torch.zeros(1, 1, 8, device="cuda", dtype=torch.half)
static_h = torch.zeros(1, 1, 128, device="cuda", dtype=torch.half)

with torch.inference_mode():
    for _ in range(3): net(static_crop, static_aux, static_h)          # warm-up
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        zone, path, tti, emb, h_out = net(static_crop, static_aux, static_h)

def step(crop_u8, aux):
    static_crop.copy_(crop_u8, non_blocking=True)
    static_aux.copy_(aux, non_blocking=True)
    g.replay()
    static_h.copy_(h_out)                  # carry the GRU state to the next frame
    return zone, tti, emb

def reset_state():                         # enemy lost for 30 frames, or a new round
    static_h.zero_()
```

Run the policy GRU the same way. Alternatively, export the anticipation net and the policy into one ONNX graph, build a single TensorRT engine, and run it through the runner pattern from 14.1.

### 14.3 Hot-loop rules: memory and the garbage collector

Python's garbage collector can pause at any moment, and those pauses show up as random p95 spikes. Freeze everything loaded at startup, turn the collector off during a round, and run it yourself between rounds:

```python
import gc
gc.collect(); gc.freeze()        # once, after models and buffers are loaded

def on_round_start(): gc.disable()
def on_round_end():              # "VICTORY", or lock-on searching again
    gc.enable(); gc.collect(); gc.disable()
```

Rules for the per-frame code:

- Allocate every array once at startup and reuse it. Don't build lists, dicts or new objects per frame. Pass fixed-size NumPy arrays between threads.
- Read only the pixels you need, and vectorise. Test 21: reading the health bar from just its 14×240 pixels in one NumPy reduction took 206 µs per frame, against 307 µs for the loop version, with identical results. That gain is real but small: points 2–4 matter far more.
- Use `np.copyto(dst, src)` and in-place operations rather than creating new arrays.
- Never call `print` or write logs in the hot loop. Put records in a preallocated ring buffer and flush it between rounds.

### 14.4 Process and thread settings

```python
import ctypes, os, torch
ctypes.windll.winmm.timeBeginPeriod(1)                     # 1 ms sleep accuracy
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL
torch.set_num_threads(1)                                   # CPU-side GRU: one thread, no thread-pool wake-ups
torch.backends.cudnn.benchmark = True                      # fixed shapes: pick the fastest kernels once
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")      # faster start-up
```

- Use threads, not processes: copying frames between processes costs more than it saves. The three-thread, newest-frame design (section 2) is already right.
- Free-threaded Python (`3.15t`) lets the threads truly run in parallel, once DXcam and TensorRT support it (section 3).
- Don't use the "Realtime" priority class: it can starve the Roblox client itself.

### 14.5 Training speed (lab)

- Store crops as uint8 and convert to float on the GPU. Keep the state dataset entirely on the GPU (8.6).
- Use `torch.autocast("cuda", dtype=torch.bfloat16)` and `torch.compile(model)`, and convert the CNNs to `channels_last`.
- If you try DINOv2 (section 0c), compute the embeddings once and save them. Precomputing them cut training time by over 98% in the published study.
- Decode the clip archives once into a memory-mapped uint8 array (`np.memmap`), so the DataLoader workers don't decode JPEGs every epoch.

### 14.6 Not worth it, at least at first

- **Rewriting in C++** before the timer shows Python is the bottleneck. The heavy work already runs in CUDA, TensorRT and OpenCV.
- **INT8 quantisation** before FP16 has been measured. It needs calibration data and can cost windup and blade-tip accuracy (4.3).
- **Bigger models.** Reading attacks is limited by timing and data, not model size (sections 0c and 13).
- **Multiprocessing** for the live loop (14.4).

### 14.7 Simpler options from the PyTorch and Hugging Face docs

Two framework features can replace hand-written code from this section. Treat them as alternatives to measure on the replay bench, not automatic upgrades.

- **`torch.compile(mode="reduce-overhead")` instead of hand-written CUDA graphs (14.2).** This mode records CUDA graphs automatically, the same technique as 14.2 ([Torch-TensorRT CUDA graphs](https://docs.pytorch.org/TensorRT/contributors/cuda_graphs.html) notes it mirrors this mode). It's less code, but the first calls are slow while it compiles, and a shape change triggers a recompile. Warm it up before the round starts, keep shapes fixed, and keep whichever version is faster at p95.
- **Load DINOv2 through Hugging Face `transformers` for the one-off encoder comparison (0c, Prompt 6).** Compute the embeddings once and save them:

```python
import torch
from transformers import AutoImageProcessor, AutoModel
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
enc = AutoModel.from_pretrained("facebook/dinov2-small").cuda().eval().half()

@torch.inference_mode()
def embed(crops_rgb_uint8):                    # list of HxWx3 arrays
    x = proc(images=crops_rgb_uint8, return_tensors="pt")["pixel_values"].cuda().half()
    return enc(pixel_values=x).pooler_output.float().cpu()   # one 384-number vector per crop
```

Not worth adding: TensorFlow (the project is PyTorch end to end, and a second framework only adds installs and conversions), and the text and transformer material from the language-focused courses. Hugging Face Accelerate is optional; for one GPU, plain `torch.autocast` plus `torch.compile` (14.5) is enough.

## 15. Roadmap

About 6 weeks of evenings to a working coach, and about 10 to finish everything. These are estimates: most of the time is your own recording, labelling and in-game testing, not Claude Code.

&#91;embedded content: roadmap · estimate in part-time weeks, prompts from PROMPTS.md\]

The Studio recreation runs alongside weeks 3–6 and can be skipped; if it's skipped, label more real frames in week 3 instead.

| Weeks | Phase | Added | Changed from your current AI |
| --- | --- | --- | --- |
| 1 | Setup and gap report | Two environments (3.13 live, 3.15 lab), replay bench, baseline timings, gap report | Nothing changed yet: the report maps your code onto this design |
| 2–4 | Perception, HUD, recorder | Newest-frame threads; YOLO26n-pose with blade keypoints and blade-type classes; HUD readers for health, poise, stagger, dashes, ping, score and event feed; session recorder v2 | Detector crops around the opponent instead of the screen centre; windup classes replaced by keypoints; no more frame queue |
| 3–6 (optional) | Studio recreation | Synthetic labelled frames (keypoints, zones, timings) for pretraining | Less hand-labelling, if 13.6 shows it helps |
| 5–6 | Attack reading and coaching | Anticipation net (zone, blade path, time to contact); session report with reaction times, poise timeline, stagger punishes, mistake clips and drills; practice cues; tells library | Coaching becomes the main mode |
| 7 | Optimisation | TensorRT runner, CUDA graphs, GC control | Same results, lower p95 latency (target ≤ 12 ms) |
| 8–10 | Sparring and auto-play | Safeguards and key whitelist, Q lock-on with lead aim fallback, ping-compensated blade defence, policy with binned mouse output, draw-cut vs thrust, calm draw, difficulty levels, correction loop | Keys replaced by blade steering; parry key replaced by blade-position defence |

If a check fails, that phase takes longer. The most likely places are blade-tip labelling (week 3) and getting the anticipation net to pass 5.5 (week 5).

## Sources

- [PyTorch 2.15 release blog](https://pytorch.org/blog/pytorch-2-15-release-blog/): Python 3.11–3.15 support, CUDA 13.2 default
- [Ultralytics: TensorRT export](https://docs.ultralytics.com/integrations/tensorrt): `quantize=16` replaces the old `half`/`int8` flags; engines are tied to the GPU they were built on
- [Ultralytics: models](https://docs.ultralytics.com/models/): YOLO26 is the current generation, with NMS-free end-to-end inference
- [DXcam](https://github.com/ra1nty/DXcam): `get_latest_frame(with_timestamp=True)`, region capture, new-frame-only default
- Verification scripts `t1`–`t13` (Python, NumPy, OpenCV, scikit-learn), written and run for this doc
- [Akayuki wiki: Controls](https://akayuki-wiki.wiki/en/guide/akayuki-controls/): W/A/S/D, Q lock-on, F kick, Shift dash, swipe attacks; inputs are community-reported
- [Akayuki wiki: PvP guide](https://akayuki-wiki.wiki/en/guide/akayuki-pvp-guide/): dash, kick and downward-cut openers, side-dashes, stamina recovery, limb loss
- [Akayuki wiki: Beginner guide](https://akayuki-wiki.wiki/en/guide/akayuki-beginner-guide/): dojo practice, horizontal-cut walkthrough, wounds counted in objectives
- [Pearce & Zhu, Counter-Strike Deathmatch with Large-Scale Behavioural Cloning](https://arxiv.org/abs/2104.04258): binned mouse output beats regression
- [Pearce et al., Imitating Human Behaviour with Diffusion Models](https://arxiv.org/abs/2301.10677): diffusion policies for mixed human choices, tested on Counter-Strike
- [Baker et al., Video PreTraining (VPT)](https://arxiv.org/abs/2206.11795): inverse-dynamics labelling of online videos
- [Visual Encoders for Data-Efficient Imitation Learning in Modern Video Games](https://arxiv.org/abs/2312.02312): 128 px is enough; from-scratch vs DINOv2 encoders
- [FenceNet](https://arxiv.org/abs/2204.09434) and [FERA](https://arxiv.org/abs/2509.18527): pose-sequence models for fencing
- [Kostrikov et al., Implicit Q-Learning](https://arxiv.org/abs/2110.06169)
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) and [pose task](https://docs.ultralytics.com/tasks/pose): latency, custom keypoints
- [Torch-TensorRT CUDA graphs](https://docs.pytorch.org/TensorRT/tutorials/runtime_opt/cuda_graphs.html)
- [Kosinski, Factors Affecting Reaction Time](https://is.muni.cz/el/fsps/jaro2020/bp4017/um/Factors-Affecting-Reaction-Time1.pdf) and [BioNumbers reaction times](https://bionumbers.hms.harvard.edu/bionumber.aspx?id=110799)
- Verification scripts `t15`–`t18`, run on your footage and on synthetic data for this doc
