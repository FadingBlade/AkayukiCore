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
C.GRAZE_SPEED = 9                     -- GUESS: slower contact = graze; below it = no damage
C.STAB_SPEED = 10                     -- GUESS: along-the-blade speed for a stab
C.HIT_COOLDOWN = 0.35                 -- GUESS: one hit per swing on the same fighter

-- bleeding: segments lost per second (GUESS)
C.BLEED_LIMB = 0.55                   -- one cut limb
C.BLEED_GRAZE = 0.35                  -- graze / stab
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
return C
