-- ReplicatedStorage/DuelBot (ModuleScript). The sparring bot's brain: keeps its distance, guards,
-- reacts to your swings (block / dash back) after a human-like delay, and attacks with swings drawn
-- from SwingLibrary (pull-back then arc into a zone, the same timings the synthetic clips use).
-- Difficulty presets in DuelConfig.BOT. It only steers its own DuelFighter; it sends no input anywhere.
local RS = game:GetService("ReplicatedStorage")
local Cfg = require(RS:WaitForChild("DuelConfig"))
local Swings = require(RS:WaitForChild("SwingLibrary"))

local Bot = {}
Bot.__index = Bot

local ZONE_ID = {head = 1, torso = 2, left_arm = 3, right_arm = 4, legs = 5}
local ZONE_PART = {head = "Head", torso = "UpperTorso", left_arm = "LeftUpperArm",
	right_arm = "RightUpperArm", legs = "LeftUpperLeg"}

function Bot.new(me, enemy, difficulty, seed)
	local self = setmetatable({}, Bot)
	self.me, self.enemy = me, enemy
	self.d = Cfg.BOT[difficulty] or Cfg.BOT.Normal
	self.rng = Random.new(seed or os.clock() * 1000)
	self.attack = nil
	self.nextAttack = os.clock() + 1
	self.reactAt, self.blockUntil = nil, 0
	self.strafe = self.rng:NextNumber() < 0.5 and 1 or -1
	self.strafeSwitch = os.clock() + 2
	self.label = {phase = 0, zone = 0, tti = 1023}
	self.cue = nil
	return self
end

local function smooth(a) return a * a * (3 - 2 * a) end
local function bez(p, c, z, a)
	local v = (1 - a) ^ 2 * p + 2 * (1 - a) * a * c + a ^ 2 * z
	return v.Magnitude > 1e-3 and v.Unit or z
end

function Bot:pickZone()
	local total = 0
	for _, w in pairs(Cfg.ZONE_WEIGHTS) do total += w end
	local x = self.rng:NextNumber() * total
	for z, w in pairs(Cfg.ZONE_WEIGHTS) do
		x -= w
		if x <= 0 then return z end
	end
	return "torso"
end

function Bot:pickSwing()
	local ok = {}
	for _, s in ipairs(Swings) do
		if s.blade == nil or s.blade == self.me.key then table.insert(ok, s) end
	end
	if #ok == 0 then ok = Swings end
	return ok[self.rng:NextInteger(1, #ok)]
end

function Bot:guardDir()
	local me = self.me
	local chest = self.enemy.rig.UpperTorso.Position
	local d = (chest - me:grip())
	d = d.Magnitude > 0.1 and d.Unit or me.root.CFrame.LookVector
	return (d + me.root.CFrame.UpVector * 0.55).Unit
end

function Bot:startAttack(now)
	local me, sw = self.me, self:pickSwing()
	local zone = self:pickZone()
	local root = me.root.CFrame
	local target = self.enemy.rig[ZONE_PART[zone]].Position
	local miss = (1 - self.d.accuracy) * 1.4
	target += Vector3.new(self.rng:NextNumber(-miss, miss), self.rng:NextNumber(-miss, miss), 0)
	local sh = me:grip()
	local Z = (target - sh).Unit
	local P = (-Z * 0.35 + root.RightVector * sw.side * 0.85 + root.UpVector * (0.55 + sw.lift * 0.6)).Unit
	local Cc = ((P + Z) / 2 + root.RightVector * sw.bulge * 0.45)
	Cc = Cc.Magnitude > 1e-3 and Cc.Unit or Z
	local over = (Z + (Z - Cc) * 0.35).Unit                       -- follow through past the zone
	self.attack = {t0 = now, pull = sw.pull_ms / 1000, arc = sw.arc_ms / 1000, zone = zone,
		P = P, C = Cc, Z = over, from = me.aim, drawCut = me.sheathed}
	self.cue = sw.lift > 0.45 and "over" or (sw.lift < -0.35 and "low" or (sw.side > 0 and "right" or "left"))
end

-- returns moveDir (world, flat), actions {dash = dir, kick = true, sheathe = true}
function Bot:update(dt)
	local me, en, now = self.me, self.enemy, os.clock()
	local act = {}
	self.label = {phase = 0, zone = 0, tti = 1023}
	if me.dead or en.dead then self.attack = nil; self.cue = nil; return Vector3.zero, act end
	local off = en.root.Position - me.root.Position
	local flat = Vector3.new(off.X, 0, off.Z)
	local dist = flat.Magnitude
	local fwd = dist > 0.01 and flat.Unit or me.root.CFrame.LookVector
	local right = fwd:Cross(Vector3.yAxis)
	local reach = me:reach() + 0.5                                -- tip reach in front of the body

	-- parried / kicked / wiping: the swing is lost
	if self.attack and me:busy() then
		self.attack, self.cue = nil, nil
		self.nextAttack = now + 0.6 / self.d.aggression
	end

	-- draw the blade (Iai stays sheathed: it attacks with draw-cuts only)
	if me.sheathed and not me.cfg.drawCutOnly and not me:busy() then act.sheathe = true end

	-- react to your swing: block or dash back, after the reaction delay
	local enThreat = (not en.sheathed) and en.tipSpeed > 14
		and (en:tipPos() - me.rig.UpperTorso.Position).Magnitude < en.len + 2.2
	if enThreat and not self.reactAt and not self.attack then
		self.reactAt = now + self.d.react
	end
	if self.reactAt and now >= self.reactAt then
		self.reactAt = nil
		local x = self.rng:NextNumber()
		if x < self.d.block and not me.sheathed then
			self.blockUntil = now + 0.3
		elseif x < self.d.block + self.d.dashBack then
			act.dash = -fwd + right * self.rng:NextNumber(-0.5, 0.5)
		end
	end

	-- attack
	if not self.attack and now > self.nextAttack and dist < reach + 1.6 and not me:busy()   -- footwork holds reach + 0.9
		and self.rng:NextNumber() < self.d.aggression * dt * 1.6 then
		if not me.sheathed or me.cfg.drawCut then self:startAttack(now) end
	end

	local want = self:guardDir()
	if now < self.blockUntil then                                 -- put the blade across your blade's path
		local p = (en:tipPos() + en:hiltPos()) / 2 + en.tipVel * 0.08
		local d = p - me:grip()
		if d.Magnitude > 0.1 then want = d.Unit end
	end
	if self.attack then
		local A = self.attack
		local t = now - A.t0
		local zid = ZONE_ID[A.zone]
		if t < A.pull then
			want = A.from:Lerp(A.P, smooth(t / A.pull))
			want = want.Magnitude > 1e-3 and want.Unit or A.P
			self.label = {phase = 1, zone = zid, tti = (A.pull - t + A.arc) * 1000}
		elseif t < A.pull + A.arc then
			if A.drawCut and me.sheathed then me:drawCut(A.Z) end
			want = bez(A.P, A.C, A.Z, (t - A.pull) / A.arc)
			self.label = {phase = 2, zone = zid, tti = (A.pull + A.arc - t) * 1000}
		elseif t < A.pull + A.arc + 0.25 then
			want = A.Z
			self.cue = nil
		else
			self.attack = nil
			self.cue = nil
			self.nextAttack = now + self.rng:NextNumber(0.5, 1.6) / self.d.aggression
		end
	end
	me.want = want

	-- footwork: hold a distance just outside your reach, strafe, step in to attack
	local wantDist = self.attack and (reach - 0.6) or (reach + 0.9)
	local move = fwd * math.clamp((dist - wantDist) * 0.8, -1, 1)
	if now > self.strafeSwitch then
		self.strafe = -self.strafe
		self.strafeSwitch = now + self.rng:NextNumber(1.2, 3)
	end
	if not self.attack then move += right * self.strafe * 0.45 end
	if dist > reach + 6 and self.rng:NextNumber() < 0.6 * dt then act.dash = fwd end   -- close a big gap
	if dist < 2.6 and self.rng:NextNumber() < 0.5 * dt then act.kick = true end
	if me:staggered() then move *= 0.5 end
	return move.Magnitude > 1 and move.Unit or move, act
end

return Bot
