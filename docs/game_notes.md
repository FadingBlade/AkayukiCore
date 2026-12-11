# Akayuki game notes (game version 1.4.6)

Source: official Trello board (https://trello.com/b/MI7oM9YQ/akayuki-steel-blossoms-red-trello), read 28 Nov 2026,
plus the user's footage and confirmations. Design section 0d has the full table.

## Controls (PC)
E grab/sheathe · Z unequip · left click: hold + swipe = draw-cut, blade out = thrust · X calm draw (no poise cost)
R wipe blade · K hip swap · Q lock on/off · right click cycle lock target · F kick · Shift dash · Space jump
L front view · G bow (starts a 1v1) · Tab leaderboard · M menu · P skip to arena (dojo) · H hide UI · mouse steers the blade · WASD move

## On-screen prompts (your recording raw_20261204_181428, 4 Dec 2026, v1.4.4, free mode)
- Sheathed, nothing locked: "Q lock on to draw" over the blood bar, "Lock-on: looking for an opponent" at the top.
- Locked on, sheathed: "E take hold of the sword" over the bar. X shows "calm draw" there.
- Blade out, nothing locked: "Q lock on" at the top; when locked, the target's name is there.
- In 2 minutes of fighting you never pressed E (key log): X and draws worked without it.
- Death: the screen turns grey, "KILLED BY <name>", "YOU a : b THEM", a SPECTATE button.
- Feed also shows "<name> is on a N streak" and "<name> ended <name>'s N streak"; XP per kill varied (+200 to +400).
- Fighters have classic blocky Roblox bodies with flat (texture) clothing, mostly dark.

## Combat
- Clashing: blades touching; can lead to a parry; costs poise.
- Poise (exhaustion): filled by jumping, dashing, draw-cuts, swinging, kicking (maybe parrying). Lowered by wiping, waiting, poise passives.
- Stagger at full poise: much slower walk, shorter dash, no jump, limited visibility, weapon briefly stuck.
- **A blade contact also staggers, even without full poise** (measured 11 Dec 2026,
  `bench/parry_theory/stagger_check.py`): your "Staggered" text appeared within 0.17 s of 8 of the 12
  contacts confirmed by eye, for 0.3 to 0.7 s, and after none of the 32 false ones. It can land on either
  player: the one who swung into a held blade (contact 6312), or the one holding it (the clip below).
  So "Staggered" with poise not full is the coach's on-screen sign of a clash.
- **Still guard vs. an iai draw-cut** (user, 11 Dec 2026, with a Medal clip of someone else's fight, 16 s,
  1280x720, kept outside the repo): the player held their blade still, pointing across where a sheathed
  enemy's draw-cut would come. The cut ran into it with no damage. The guard was staggered for about
  0.45 s (blade knocked upward), then struck first and won ("You ended Nobunaga" about 1.6 s later).
  The user says a still guard at the angle of the coming swing parries or clashes. One clip so far:
  it doesn't show whether it works against normal swings, or how exact the angle must be.
- Wipe (R): lowers poise, unstoppable animation that stuns you. Unsafe near an opponent.
- Dashes stored: 1-3 depending on blade and upgrades.
- Hitboxes follow the body since 1.4.2; fast swings miss less.
- Quitting or resetting while bleeding gives the kill to whoever cut you.

## Wounds and bleeding (confirmed by the user, 30 Nov 2026)
- A slash to the head or chest kills at once.
- A slash to one arm or one leg makes you bleed. With two limbs cut you bleed out.
- A graze to the head or chest makes you bleed. A stab makes you bleed.
- The 20-segment bar is blood: it drains while you bleed, and you die when it is empty.
- So a death is either "killed outright" (head/chest slash, bar still high) or "bled out" (bar empty).

## Blades
| Blade | Notes |
| --- | --- |
| Katana | Default, 5% walk speed. Upgrades stack: blade 2.9 -> 3.1 studs, up to 3 dashes, +25% poise recovery at rank 8 |
| Katana: Dual blades | Two katanas, more poise use; 1.4.2: swings cost more poise |
| Katana: Iai | Draw-cuts only; cuts through blades; a miss can be parried; 35% longer dash; faster draw |
| Tachi | Longer, heavier, slower, most bleed, cannot draw-cut. Stages don't stack: 3.20 -> 3.45 studs, up to 30% poise recovery |
| Tachi: One Hand | Quicker on foot, longer dash, K swaps sword hand |
| Tanto (1.4.3) | Short one-handed blade; can be thrown, then picked up again. Throw key not yet documented. 1.4.4: flies at what the aim dot is on; walk into a landed tanto to pick it up |

## 1.4.3 changes that matter (design 0e)
- PvE arena (south of the forest): bots only. Use it for sparring, recording and checks.
- Smarter bots show where their next cut comes from: a free zone label in PvE recordings.
- 1v1 rating from level 20, shown on name tags. Track it per session.
- Control mode: swing without lock-on (Settings > Controls). Record which mode you use.
- Other players pass through the two duelists; safe zones no longer count in 1v1s.
- Text size 70-200%: keep it at 100% for recording and live use. Chat bubbles appear above name tags.

## 1.4.4 settings to lock (design 0f)
- Aim dot: each player customises it in settings; use your own setting, record it in meta.json and
  recalibrate the dot finder when it changes. TANTO OUTLINE: on. Invert look and invert swing: off.
- Re-run the px_per_count calibration whenever sensitivity or throw sensitivity changes.
- 1v1 rating: a pair's games within 24 h are rated by the overall record, so track rating weekly.
- Christmas skins until 25 Dec: include some in the training set.

## 1.4.6 changes that matter (design 0g; patch notes 6 Dec 2026)
No notes for 1.4.5 were provided.
- **Movement prediction:** other fighters, and their draw-cuts, are drawn ahead by your ping (up to 200 ms),
  close to where they really are on the server. What you see is no longer a ping-old picture of them.
- **Hitboxes fixed and server delays optimised:** contact timing can differ from 1.4.4 footage.
- **Fighters no longer pass through other players** (1.4.3 had other players pass through the two duelists).
- Less stutter when limbs are severed; stumps are no longer drawn twice when a fighter comes back into view.
- No more clipping through walls or terrain; stairs are smooth; slopes over 70 degrees can't be walked up.
- Landing and blade-fire sounds play once (they could repeat before).
- Less memory builds up over long sessions on busy servers.
- Not relevant to the AI: console chat, the IZANAMI temple door, shamisen on controller, touch SWAP for Tachi: One Hand.

## Cosmetics: how fighters and blades can look (shop screens, 7 Dec 2026)
Full list with colours: `assets/cosmetics.json` (`python tools/akayuki_cosmetics.py` prints a summary).
- **Body colours:** 20 swatches (6 skin tones, navy, black, greys, bone, umber, ochre, dark green, olive,
  crimson, plum, rust), picked separately for head, torso, each arm and each leg. Exact values measured.
- **Outfits (10):** Gi (no clothes: the body colours show), 3 dark robes (Kimono, Hakama, Shinobi) and 6
  plated armours (Yoroi, Oni Yoroi, Aka Yoroi, Kuro Yoroi, Green Samurai, Kage Yoroi). Armour adds shoulder
  guards and a plated skirt: a wider, blockier outline. Kuro Yoroi and Hakama are nearly black.
- **Head items (25):** bare, scarf, wide straw hat (much wider than the head), ninja hood, glasses, helmets
  (some with gold crests or horns), lower-face and half masks, full masks (red horned oni, red tengu, white noh,
  white fox with ears), helmets with a face mask, a pumpkin head. Hats, crests and horns stick out past the head.
- **Blade skins:** katana (also dual and iai) Forged (red, the starting skin), Blue Moon (very dark navy),
  Akayuki (red), Shoots and Leaves (green), Discombobulate (purple), Communiblade (orange), Candy Cane
  (red-white stripes); tachi (also one hand) Forged (silver), Izanami's Woe (bright red), Evergreen (a pine
  branch). No tanto skins were shown.
- **What follows for the AI:**
  - A skin changes a blade's colour only. Blade type comes from length, shape and how it is held, never colour.
  - Red blades are common on enemies too (Forged katana, Akayuki, Izanami's Woe). "Red" never means "yours"
    on its own. The own-blade colour rules were measured on your red skin; another colour needs BladeNet's
    own-blade head (the coach warns at start-up when your skin isn't covered).
  - Red armour, red masks and crimson body colours are red too, besides blood and the threat arrows.
  - Blue Moon blades and black armour on dark ground are the hardest to see: label them where you are sure.
- **Your loadout (from the screenshots):** Kage Yoroi, Warlord, katana Akayuki, tachi Izanami's Woe; head colour 2,
  torso and arms 11, legs 10 (1-based). Stored in `assets/recorder_profile.json` -> every `meta.json`.

## HUD
Score banner (top) · event feed (right) · 20-segment health bar (bottom) · orange poise line above it · dash pills · ping (bottom right)

## Your recordings and setup (user, 30 Nov 2026)
- The 8 sessions in data/sessions (24-26 Nov) were recorded on 1.4.2, in the default control mode
  (swing without lock-on, text size and aim-dot settings didn't exist yet).
- Monitor: 2560x1440 at 180 Hz. Play borderless at native resolution for recording.
- Held-out legacy session: 20261126_011156. The first 1.4.4 recorder-v2 session becomes the main held-out set.

## Community claims about Dual blades (not confirmed, 10 Dec 2026)
One player's experience, passed on by the user. These are **not game facts**: the coach must not
use them for advice until a measurement backs them. Each line says how to check it. All need sessions
recorded with Dual blades (`--blade dual`); none exist yet. Recording faster than 30 fps helps with
the half-second windows.
- [ ] **Missed swing = about 0.5 s opening** for a standard katana or one-handed Tachi to reach you.
      Check: after each of your swings that hits nothing, time until you are hit.
      Would become a report line and a "dash out after a miss" drill.
- [ ] **Draw-cut locks you for about 0.5 s**, with no time to dash back (high risk, high reward,
      iai style). Check: length of the draw-cut in frames; deaths inside that window. Would become a
      "punished during your draw-cut" death cause. Needs a draw-cut detector (not built yet).
- [ ] **Avoid a standard katana whose owner is sheathed**: their draw-cut beats Dual. Check: hits
      taken from a close enemy with no visible blade just before. Would become a practice-only
      live warning. "Sheathed" can only be guessed from no blade being found.
- [ ] **Quick side swings (dash + side M1, a "quick swipe") cause parries because they're fast.**
      Check: outcome after contact by swing direction, the method of
      `reports/parry_speed_theory.md`. This also tests the speed theory there. Needs a side vs.
      overhead swing label (not built yet).
- [ ] **Dual hitboxes cause accidental guards and clashes.** Check: clashes per minute by weapon tag.
- [ ] **Dash + quick swipe when the enemy crosses your kill distance**, or they kill you first.
      Check: your distance to the enemy when you swing vs. outcome. Would become a range drill.
- [ ] **Kicks (F) set up angled swings, help clashes, and set the range after a parry.** Check: kick,
      then swing, then outcome. Ties to the angle/knock-back theory in `reports/parry_speed_theory.md`.
      Needs a kick detector (not built yet). F is on the bot's whitelist.

## Still to check in-game
- [x] Is Windows HDR on? **No** (user, 30 Nov): capture uses DXcam's DXGI path (no yellow border).
  **On again from 9 Dec**: capture then uses the HDR path (`tools/akayuki_hdrcap.py`, backend `dxcam-hdr`,
  colours converted back to what normal capture gives; no yellow border either).
- [x] May the bot press Q (lock on/off)? **Yes** (user, 30 Nov): Q and right click are on the whitelist.
- [ ] Is Roblox's own frame-rate cap at 180 or higher?
- [ ] Does the camera turn while locked on, or does the mouse only steer the blade?
- [ ] How exactly does a clash become a parry (timing, angle)?
- [ ] Exact pixel position and colour of the poise bar at your resolution.
- [ ] Tanto throw key, and what a thrown tanto looks like in flight.
- [ ] What the bots' "next cut" indicator looks like on screen.
- [ ] 1.4.6: does the ping-ahead drawing cover every ping you play at (it stops at 200 ms)? Does a
      blade that touches you on screen now count as a hit, or is there still a gap?
- [ ] 1.4.6: in a public server, do other players now block or cover the two duelists?
