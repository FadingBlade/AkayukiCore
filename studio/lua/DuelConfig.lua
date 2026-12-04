-- ReplicatedStorage/DuelConfig (ModuleScript). Duel trainer rules and numbers.
-- NOTES = docs/game_notes.md (official Trello, patch notes 1.4.2-1.4.4, your confirmations).
-- GUESS = not documented anywhere: a starting value to tune by feel against the real game.
-- The trainer copies MECHANICS only; arenas, models and look are original (design 13).
local C = {}

C.BLOOD_SEGMENTS = 20                 -- NOTES: the 20-segment bar is blood
C.FPS = 60                            -- label time base (same as SynthDriver)

-- per blade: model in ReplicatedStorage.Blades, id = pose class id
C.BLADES = {
	katana = {id = 0, model = "Katana", turn = 20, walk = 1.05, dashes = 2, dashMul = 1.0,
		drawCut = true, poiseMul = 1.0, bleedMul = 1.0},                  -- NOTES: default, +5% walk speed; 1-3 dashes (GUESS 2)
	katana_dual = {id = 1, model = "KatanaDual", turn = 19, walk = 1.0, dashes = 2, dashMul = 1.0,
		drawCut = true, poiseMul = 1.35, bleedMul = 1.0},                 -- NOTES: more poise use (1.4.2: swings cost more)
	katana_iai = {id = 2, model = "KatanaIai", turn = 21, walk = 1.0, dashes = 2, dashMul = 1.35,
		drawCut = true, drawCutOnly = true, cutsBlades = true, poiseMul = 1.0, bleedMul = 1.0},  -- NOTES: draw-cuts only, cuts through blades, 35% longer dash
	tachi = {id = 3, model = "Tachi", turn = 14, walk = 0.92, dashes = 1, dashMul = 1.0,
		drawCut = false, poiseMul = 1.15, bleedMul = 1.4},                -- NOTES: longer, heavier, slower, most bleed, no draw-cut
	tachi_onehand = {id = 4, model = "TachiOneHand", turn = 17, walk = 1.03, dashes = 2, dashMul = 1.2,
		drawCut = false, poiseMul = 1.1, bleedMul = 1.3},                 -- NOTES: quicker on foot, longer dash
	tanto = {id = 5, model = "Tanto", turn = 26, walk = 1.08, dashes = 3, dashMul = 1.1,
		drawCut = true, poiseMul = 0.8, bleedMul = 0.8},                  -- NOTES: short one-handed (1.4.3); throw key unknown: no throw here
}
C.BLADE_ORDER = {"katana", "katana_dual", "katana_iai", "tachi", "tachi_onehand", "tanto"}
-- turn = max blade turn rate in rad/s (GUESS): heavier blades follow the mouse more slowly

-- cuts (NOTES, confirmed by you 30 Nov): slash head/chest = killed outright; slash one arm or leg =
-- bleeding; two limbs cut = bleed out; graze head/chest = bleeding; stab = bleeding
C.SLASH_SPEED = 26                    -- GUESS: tip speed (studs/s) for a slash
C.GRAZE_SPEED = 13                    -- GUESS: slower contact = graze; below it = no damage (9 let a held guard graze)
C.STAB_SPEED = 10                     -- GUESS: along-the-blade speed for a stab
C.HIT_COOLDOWN = 0.35                 -- GUESS: one hit per swing on the same fighter

-- bleeding: segments lost per second (GUESS)
C.BLEED_LIMB = 0.55                   -- one cut limb
C.BLEED_GRAZE = 0.35                  -- graze / stab, per wound
C.GRAZE_STACK = 3                     -- GUESS: at most this many grazes add up (10 head grazes was a quick death)
C.BLEED_OUT = 3.0                     -- two limbs cut: you bleed out

-- poise / exhaustion 0..100 (NOTES: filled by jumping, dashing, draw-cuts, swinging, kicking;
-- lowered by wiping and waiting; full = stagger). Amounts are GUESSES.
C.POISE = {jump = 8, dash = 12, drawCut = 10, swingPerRad = 0.9, kick = 10, clash = 7, parried = 15,
	decay = 7, decayDelay = 0.8, wipe = 45}
C.STAGGER = {seconds = 2.5, walkMul = 0.45, dashMul = 0.5, stuck = 0.8}   -- NOTES: slower walk, short dash, no jump, weapon stuck

C.WALK = 14                           -- GUESS: base walk speed (studs/s)
C.DASH = {speed = 52, time = 0.16, recharge = 2.6}                        -- GUESS
C.KICK = {range = 3.6, push = 7, stun = 0.35, cooldown = 0.9}             -- GUESS
C.WIPE_STUN = 1.3                     -- NOTES: wipe = unstoppable stunning animation (length GUESS)
C.WIPE_RAISE = 0.45                   -- GUESS: the blade is raised high this long at the start of a wipe
C.BOW = {time = 1.4, lean = 0.55}     -- GUESS: G bow, seconds and waist lean (rad)
C.THRUST = {time = 0.16, reach = 1.6}                                     -- GUESS
C.DRAW_CUT = {time = 0.14, minSwipe = 140}                                -- GUESS: swipe px needed to start a draw-cut
C.CALM_DRAW = 0.6                     -- NOTES: X calm draw, no poise cost (time GUESS)

-- clashes (NOTES: blades touching; can lead to a parry; costs poise). How a clash becomes a
-- parry is an open question in game_notes: this rule is a GUESS.
C.CLASH_DIST = 0.28
C.PARRY = {holdSpeed = 7, attackSpeed = 18, stun = 0.55}

-- bot (GUESS; difficulty presets)
C.BOT = {
	Easy = {react = 0.38, block = 0.2, aggression = 0.45, dashBack = 0.10, accuracy = 0.55},
	Normal = {react = 0.24, block = 0.45, aggression = 0.7, dashBack = 0.18, accuracy = 0.75},
	Hard = {react = 0.15, block = 0.7, aggression = 0.95, dashBack = 0.25, accuracy = 0.9},
}
C.ZONE_WEIGHTS = {head = 2, torso = 3, left_arm = 1.5, right_arm = 1.5, legs = 1}   -- GUESS

C.ROUND = {countdown = 3, after = 2.5, firstTo = 3}

-- view and controls, from your footage (raw_20261202_190229): the mouse moves an aim dot over the
-- screen (the cursor is hidden and locked), the blade points at the dot, and the camera only turns
-- when the dot gets near the screen edge (dot at 89% of the width -> fast turn; dot near the middle ->
-- no turn). Camera close behind you, your own body see-through. Values are GUESSES fitted by eye.
C.VIEW = {
	dotSens = 1.0,            -- dot pixels per mouse count (scaled to a 1440 p screen)
	dotColor = Color3.fromRGB(70, 200, 255),   -- your custom aim dot: set it to yours (CLAUDE.md)
	dotSize = 8,
	edge = 0.55,              -- turn starts when the dot is this far from the centre (fraction of half-width)
	turnYaw = 4.2,            -- rad/s at the very edge
	turnPitch = 1.6,
	pitchMin = -0.55, pitchMax = 0.45,
	dist = 8.5, distMin = 4, distMax = 16,      -- camera distance (mouse wheel)
	height = 2.9,             -- camera aim point above the root
	ghost = 0.6,              -- your own body's local transparency
	bladeAhead = 3,           -- (no longer used since 4 Dec: the blade tip now goes onto the dot)
	reach = 1.85,             -- (no longer used since 4 Dec late: the hand follows C.ARM, close to the chest)
	lockTurn = 8,             -- rad/s the camera turns to face the locked target
}

-- look of the cuts (footage: wide bright-red blade trail, red blood mist, severed limbs fall off)
C.LOOK = {
	trailLife = 0.28, trailFrom = 0.12, trailColor = Color3.fromRGB(255, 40, 40),   -- GUESS by eye
	sayaColor = Color3.fromRGB(80, 14, 18),
	bloodColor = Color3.fromRGB(190, 10, 20),
	spurt = 2.5,              -- GUESS: seconds a fresh stump spurts
}
-- weighted blade (GUESS, tune by feel; since 4 Dec late, replaces the old gain/rise/brake rule that
-- snapped the blade and felt weightless). The blade direction is a spring with momentum toward where you
-- steer it: natural frequency = blade turn x freq (rad/s), damping ratio `damping` (below 1 = a small
-- overshoot, the follow-through of a real cut), `accel` = seconds to wind up to full turn speed, capped
-- at the blade's turn. Simulated step response (katana): a 90 deg cut reaches 90% in ~0.13 s and
-- overshoots ~6%; a moving dot is followed ~55 ms behind (your 4 Dec recording: the hilt trails the dot
-- by about 67 ms). Tachi (turn 14): ~80 ms behind, heavier. Hits: a slash keeps `slashKeep` of the
-- swing speed, a graze `grazeKeep`; a clash bounces both blades back (`clashBounce` x their speed).
C.STEER = {freq = 1.0, damping = 0.65, accel = 0.07, slashKeep = 0.7, grazeKeep = 0.85, clashBounce = -0.35}
-- arms (GUESS, from the 4 Dec recording: the hands stay close in front of the chest and the blade does
-- the pointing; elbows down and out). Root space, studs. The grip (sword hand) follows the blade
-- direction: x = toward the sword side, y = below the shoulder for a level blade, fwd = in front of the
-- body; sway = how far the grip follows the blade sideways / up-down; reach limits from the shoulder;
-- back = how far behind the body the blade may point (0.35 = ~20 deg); pole = where the elbows point.
C.ARM = {x = 0.4, y = -0.4, fwd = 1.2, swayX = 0.6, swayY = 0.85, maxReach = 2.0, minReach = 0.7,
	back = 0.35, pole = Vector3.new(1.6, -1.0, 0.6), thrustOut = 0.06, thrustBack = 0.12}
-- body animation in code (GUESS, radians / studs): stance knee bend, torso twist toward the blade, leans
C.ANIM = {hip = 0.3, knee = 0.6, drop = 0.12, stagger = 0.1, relaxed = 0.25, twist = 0.7, lean = 0.06,
	swingLean = 0.1, dashLean = 0.22, flinch = 0.3, wobble = 0.12, kick = 1.25, kickTime = 0.35,
	fall = 0.5}               -- fall = seconds of the death fall
-- kill feed XP as shown in the footage (Wounded +8XP, Severed +25XP, Killed +200XP); cosmetic only
C.XP = {wounded = 8, severed = 25, killed = 200}
-- bot names: common Japanese family names (the game's NPCs use clan-style names)
C.BOT_NAMES = {"Tokugawa", "Yagyu", "Sasaki", "Date", "Uesugi", "Takeda", "Oda", "Hojo", "Shimazu", "Mori",
	"Asano", "Honda", "Ii", "Sanada", "Hattori", "Kuroda"}
return C
