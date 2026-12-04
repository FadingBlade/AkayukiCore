-- ReplicatedStorage/DuelFighter (ModuleScript). One fighter in the duel trainer: the rig, its blade(s)
-- and the combat state (blood, bleeding, poise, stagger, dashes, sheathed / drawn).
-- The blade is steered by an aim direction (the mouse for you, the BotBrain for the bot); it turns
-- toward it at the blade's maximum turn rate, so fast swings come from the steering, as in the game.
-- Rules and numbers: DuelConfig (NOTES = game notes, GUESS = to tune).
local RS = game:GetService("ReplicatedStorage")
local Cfg = require(RS:WaitForChild("DuelConfig"))
local Blades = RS:WaitForChild("Blades")

local F = {}
F.__index = F

local LIMB = {LeftUpperArm = "left_arm", LeftLowerArm = "left_arm", LeftHand = "left_arm",
	RightUpperArm = "right_arm", RightLowerArm = "right_arm", RightHand = "right_arm",
	LeftUpperLeg = "left_leg", LeftLowerLeg = "left_leg", LeftFoot = "left_leg",
	RightUpperLeg = "right_leg", RightLowerLeg = "right_leg", RightFoot = "right_leg"}
F.ZONE_OF_LIMB = {left_arm = 3, right_arm = 4, left_leg = 5, right_leg = 5}   -- barcode zone ids

local function poss(name) return name == "You" and "your" or name .. "'s" end

-- the trainer's look of the blade trail (footage: wide, bright red, lingers) and a scabbard on the hip
local function styleTrail(sword, len)
	local h = sword:FindFirstChild("Handle")
	local tr = h and h:FindFirstChildOfClass("Trail")
	if not tr then return end
	tr.Lifetime = Cfg.LOOK.trailLife
	tr.Color = ColorSequence.new(Cfg.LOOK.trailColor)
	tr.Transparency = NumberSequence.new({NumberSequenceKeypoint.new(0, 0.05), NumberSequenceKeypoint.new(1, 1)})
	tr.LightEmission, tr.LightInfluence = 0.8, 0.2
	local a = h:FindFirstChild("TrailA"); local tip = h:FindFirstChild("Tip"); local hilt = h:FindFirstChild("Hilt")
	if a and tip and hilt then a.Position = hilt.Position:Lerp(tip.Position, Cfg.LOOK.trailFrom) end
end

local function saya(len, parent)
	local p = Instance.new("Part")
	p.Name, p.Size, p.Color, p.Material = "Saya", Vector3.new(0.2, 0.24, len + 0.15), Cfg.LOOK.sayaColor, Enum.Material.SmoothPlastic
	p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch = true, false, false, false
	p.Parent = parent
	return p
end

local function ik(hum, chainRoot, effector, target)
	local k = Instance.new("IKControl")
	k.Type, k.ChainRoot, k.EndEffector, k.Target = Enum.IKControlType.Position, chainRoot, effector, target
	k.SmoothTime = 0
	k.Parent = hum
	return k
end

-- rig: an R15 model already in workspace; bladeKey: DuelConfig.BLADES key; name: for events
function F.new(rig, bladeKey, name, swordParent)
	local self = setmetatable({}, F)
	self.rig, self.name, self.key = rig, name, bladeKey
	self.cfg = Cfg.BLADES[bladeKey]
	self.blade = self.cfg.id
	self.hum = rig:FindFirstChildOfClass("Humanoid")
	self.root = rig:WaitForChild("HumanoidRootPart")
	if not self.hum:FindFirstChildOfClass("Animator") then Instance.new("Animator").Parent = self.hum end
	local proto = Blades[self.cfg.model]
	self.len = proto:GetAttribute("Length") or 3
	self.sword = proto:Clone()
	self.sword.Parent = swordParent or rig
	styleTrail(self.sword, self.len)
	self.saya = saya(self.len, swordParent or rig)
	self.target = Instance.new("Attachment"); self.target.Parent = workspace.Terrain
	self.ikR = ik(self.hum, rig.RightUpperArm, rig.RightHand, self.target)
	if proto:GetAttribute("Dual") then
		self.sword2 = proto:Clone(); self.sword2.Parent = swordParent or rig
		styleTrail(self.sword2, self.len)
		self.saya2 = saya(self.len, swordParent or rig)
		self.target2 = Instance.new("Attachment"); self.target2.Parent = workspace.Terrain
		self.ikL = ik(self.hum, rig.LeftUpperArm, rig.LeftHand, self.target2)
	elseif proto:GetAttribute("TwoHanded") then
		self.ikL = ik(self.hum, rig.LeftUpperArm, rig.LeftHand, self.sword.Handle.LeftGrip)
	end
	self.body = {}
	for _, p in ipairs(rig:GetDescendants()) do
		if p:IsA("BasePart") and p.Name ~= "HumanoidRootPart"
			and not p:IsDescendantOf(self.sword) and not (self.sword2 and p:IsDescendantOf(self.sword2)) then
			table.insert(self.body, p)
		end
	end
	self.aim = self.root.CFrame.LookVector          -- current blade direction
	self.want = self.aim                            -- steered direction
	self:reset()
	return self
end

function F:reset()
	self.blood = Cfg.BLOOD_SEGMENTS
	self.cuts = {}                  -- limb -> true
	self.grazes = 0
	self.poise = 0
	self.poiseIdle = 0
	self.staggerUntil, self.stunUntil, self.stuckUntil = 0, 0, 0
	self.dead, self.deathKind = false, nil
	self.sheathed = self.cfg.drawCutOnly == true   -- Iai starts in the sheath (draw-cuts only); others drawn
	self.drawCutUntil, self.thrustUntil, self.wipeUntil, self.calmUntil = 0, 0, 0, 0
	self.dashes, self.dashTimer, self.dashUntil, self.dashDir = self.cfg.dashes, 0, 0, Vector3.zero
	self.kickReady = 0
	self.hitCooldown = {}
	self.prevTip, self.prevMid, self.tipVel, self.tipSpeed = nil, nil, Vector3.zero, 0
	self.turnSpeed = 0
	self:rearm()
	self.disarmed = false
	self.lost = nil
	if self.severed then
		for _, p in ipairs(self.severed) do p.Transparency = p:GetAttribute("T0") or 0 end
	end
	self.severed = nil
	self.body = self.allBody or self.body
	self.allBody = self.body
	self.aim = self.root.CFrame.LookVector
	self.want = self.aim
	if self.ikR then self.ikR.Enabled = true end
	if self.ikL then self.ikL.Enabled = true end
end

function F:destroy()
	self.sword:Destroy(); self.target:Destroy(); self.saya:Destroy()
	if self.saya2 then self.saya2:Destroy() end
	if self.sword2 then self.sword2:Destroy() end
	if self.target2 then self.target2:Destroy() end
	if self.ikR then self.ikR:Destroy() end
	if self.ikL then self.ikL:Destroy() end
end

function F:now() return os.clock() end
function F:staggered() return self:now() < self.staggerUntil end
function F:busy()                                  -- can't swing or act
	local t = self:now()
	return self.dead or t < self.stunUntil or t < self.wipeUntil or t < self.stuckUntil
end

function F:shoulder() return self.rig.RightUpperArm.Position end
function F:handPos() return self.rig.RightHand.Position end
function F:tipPos() return self.sword.Handle.Tip.WorldPosition end
function F:hiltPos() return self.sword.Handle.Hilt.WorldPosition end

function F:addPoise(x)
	if x <= 0 then self.poise = math.max(0, self.poise + x); return end
	self.poise = math.min(100, self.poise + x * self.cfg.poiseMul)
	self.poiseIdle = 0
	if self.poise >= 100 and not self:staggered() then   -- NOTES: stagger at full poise
		local t = self:now()
		self.staggerUntil = t + Cfg.STAGGER.seconds
		self.stuckUntil = t + Cfg.STAGGER.stuck
		self.events = self.events or {}
		table.insert(self.events, self.name .. (self.name == "You" and " are staggered" or " is staggered"))
	end
end

-- per-frame motion: rotate the blade toward the steered direction, set IK, place the sword(s)
function F:step(dt)
	local root = self.root.CFrame
	local t = self:now()
	local want = self.want
	if self:busy() and not self.dead then
		want = (root.LookVector * 0.6 - root.UpVector * 0.8).Unit            -- blade lowered while stunned / wiping
	end
	local maxTurn = self.cfg.turn * dt * (t < self.drawCutUntil and 1.8 or 1)
	local ang = math.acos(math.clamp(self.aim:Dot(want), -1, 1))
	if ang > 1e-4 then
		local a = math.min(1, maxTurn / ang)
		local newAim = self.aim:Lerp(want, a)
		if newAim.Magnitude < 1e-3 then newAim = want end
		newAim = newAim.Unit
		self.turnSpeed = math.acos(math.clamp(self.aim:Dot(newAim), -1, 1)) / math.max(dt, 1e-3)
		self.aim = newAim
	else
		self.turnSpeed = 0
	end
	if self.turnSpeed > 6 then self:addPoise(Cfg.POISE.swingPerRad * self.turnSpeed * dt) end

	-- scabbards on the hips (always there; the blade goes in when sheathed)
	local lt = self.rig.LowerTorso.CFrame
	local sdir = (-lt.LookVector * 0.85 - lt.UpVector * 0.45).Unit
	local function hip(x) local p = (lt * CFrame.new(x, -0.1, 0.25)).Position; return CFrame.lookAt(p, p + sdir) * CFrame.new(0, 0, 0.9) end
	self.saya.CFrame = hip(-0.75) * CFrame.new(0, 0, -self.len / 2 + 0.1)
	if self.saya2 then self.saya2.CFrame = hip(0.75) * CFrame.new(0, 0, -self.len / 2 + 0.1) end
	if self.disarmed then
		self.ikR.Enabled = false
		if self.ikL then self.ikL.Enabled = false end
	elseif self.dead then
		self.ikR.Enabled = false
		if self.ikL then self.ikL.Enabled = false end
	elseif self.sheathed then
		self.ikR.Enabled = false
		if self.ikL then self.ikL.Enabled = false end
		self.sword:PivotTo(hip(-0.75))
		if self.sword2 then self.sword2:PivotTo(hip(0.75)) end
	else
		local noLeft = self.lost and self.lost.left_arm
		self.ikR.Enabled = true
		if self.ikL then self.ikL.Enabled = not noLeft end
		local reach = Cfg.VIEW.reach
		if t < self.thrustUntil then reach += Cfg.THRUST.reach end
		self.target.WorldPosition = self:shoulder() + self.aim * reach + Vector3.new(0, -0.1, 0)
		local hand = self:handPos()
		self.sword:PivotTo(CFrame.lookAt(hand, hand + self.aim))
		if self.sword2 and not noLeft then
			local mirror = (self.aim - 2 * self.aim:Dot(root.RightVector) * root.RightVector).Unit
			local guardL = (mirror + root.LookVector * 0.5).Unit
			self.target2.WorldPosition = self.rig.LeftUpperArm.Position + guardL * 1.4
			local lh = self.rig.LeftHand.Position
			self.sword2:PivotTo(CFrame.lookAt(lh, lh + guardL))
		end
	end
	-- tip velocity (for slash / graze / stab)
	local tip, mid = self:tipPos(), (self:tipPos() + self:hiltPos()) / 2
	if self.prevTip and dt > 0 then
		-- blade speed relative to the body: walking with the blade held out is not a swing (GUESS)
		self.tipVel = (tip - self.prevTip) / dt - self.root.AssemblyLinearVelocity
		self.tipSpeed = self.tipVel.Magnitude
	end
	self.lastTip, self.lastMid = self.prevTip or tip, self.prevMid or mid
	self.prevTip, self.prevMid = tip, mid
end

-- per-frame state: bleeding, poise decay, dash charges, death
function F:tick(dt)
	if self.dead then return end
	local bleed = 0
	local nCut = 0
	for _ in pairs(self.cuts) do nCut += 1 end
	if nCut >= 2 then bleed += Cfg.BLEED_OUT
	elseif nCut == 1 then bleed += Cfg.BLEED_LIMB end
	bleed += Cfg.BLEED_GRAZE * math.min(self.grazes, Cfg.GRAZE_STACK)
	self.blood = math.max(0, self.blood - bleed * (self.bleedMul or 1) * dt)
	if self.blood <= 0 then self:die("bled out") return end
	self.poiseIdle += dt
	if self.poiseIdle > Cfg.POISE.decayDelay then
		self.poise = math.max(0, self.poise - Cfg.POISE.decay * dt)       -- NOTES: waiting lowers poise
	end
	if self.dashes < self.cfg.dashes then
		self.dashTimer += dt
		if self.dashTimer >= Cfg.DASH.recharge then self.dashes += 1; self.dashTimer = 0 end
	end
end

function F:die(kind)
	if self.dead then return end
	self.dead, self.deathKind = true, kind
	if kind == "bled out" then                     -- a kill by a cut is reported by the hit itself
		self.events = self.events or {}
		table.insert(self.events, self.name .. " bled out")
	end
end

-- kill feed lines in the game's words (footage): "Wounded X's right arm +8XP", "Severed X's left
-- arm +25XP", "Killed X +200XP" for your own hits; "A severed B's left arm" for the others
local function feed(attacker, victim, verb, what)
	local xp = Cfg.XP[verb]
	if attacker.name == "You" then
		local Verb = verb:sub(1, 1):upper() .. verb:sub(2)
		return ("%s %s%s  +%dXP"):format(Verb, victim.name, what and ("'s " .. what) or "", xp)
	end
	return ("%s %s %s%s"):format(attacker.name, verb,
		victim.name == "You" and (what and "your" or "you") or (what and victim.name .. "'s" or victim.name),
		what and (" " .. what) or "")
end

local LIMB_PARTS = {left_arm = {"LeftUpperArm", "LeftLowerArm", "LeftHand"},
	right_arm = {"RightUpperArm", "RightLowerArm", "RightHand"},
	left_leg = {"LeftUpperLeg", "LeftLowerLeg", "LeftFoot"},
	right_leg = {"RightUpperLeg", "RightLowerLeg", "RightFoot"}}

-- a slashed limb comes off (footage: "Severed ... left arm"); the right arm takes the blade with it
-- (GUESS: in the trainer a fighter without a sword arm can only move, kick and bleed)
function F:sever(limb)
	local names = LIMB_PARTS[limb]
	if not names or (self.lost and self.lost[limb]) then return end
	self.lost = self.lost or {}
	self.lost[limb] = true
	self.severed = self.severed or {}
	local model = Instance.new("Model"); model.Name = "SeveredLimb"
	local first
	for _, n in ipairs(names) do
		local p = self.rig:FindFirstChild(n)
		if p then
			local c = p:Clone()
			for _, d in ipairs(c:GetDescendants()) do
				if d:IsA("JointInstance") or d:IsA("Constraint") or d:IsA("WeldConstraint") then d:Destroy() end
			end
			c.Anchored, c.CanCollide, c.CanQuery, c.CanTouch = false, true, false, false
			c.LocalTransparencyModifier = 0
			c.Parent = model
			if first then local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = first, c, c
			else first = c end
			if p:GetAttribute("T0") == nil then p:SetAttribute("T0", p.Transparency) end
			p.Transparency = 1
			table.insert(self.severed, p)
		end
	end
	model.Parent = workspace
	if first then
		local e = Instance.new("ParticleEmitter")
		e.Color = ColorSequence.new(Cfg.LOOK.bloodColor)
		e.Size = NumberSequence.new(0.25, 0)
		e.Rate, e.Lifetime, e.Speed = 40, NumberRange.new(0.3, 0.6), NumberRange.new(2, 5)
		e.Acceleration = Vector3.new(0, -30, 0)
		e.Parent = first
		first.AssemblyLinearVelocity = self.root.CFrame.RightVector * (limb:match("^left") and -6 or 6) + Vector3.new(0, 8, 0)
		first.AssemblyAngularVelocity = Vector3.new(math.random() * 10 - 5, math.random() * 10 - 5, 6)
	end
	game:GetService("Debris"):AddItem(model, 5)
	local keep = {}                                      -- a lost limb cannot be cut again
	local gone = {}
	for _, n in ipairs(names) do gone[n] = true end
	for _, p in ipairs(self.body) do if not gone[p.Name] then table.insert(keep, p) end end
	self.body = keep
	if limb == "right_arm" then self:disarm() end
	if limb == "left_arm" then
		if self.ikL then self.ikL.Enabled = false end
		if self.sword2 then                              -- dual: the left blade falls with the arm
			for _, p in ipairs(self.sword2:GetDescendants()) do
				if p:IsA("BasePart") then p.Anchored = false; p.CanCollide = true end
			end
		end
	end
end

function F:disarm()
	if self.disarmed then return end
	self.disarmed = true
	for _, sw in ipairs({self.sword, self.sword2}) do
		for _, p in ipairs(sw:GetDescendants()) do
			if p:IsA("BasePart") then p.Anchored = false; p.CanCollide = true end
		end
	end
end

function F:rearm()
	for _, sw in ipairs({self.sword, self.sword2}) do
		if sw then
			for _, p in ipairs(sw:GetDescendants()) do
				if p:IsA("BasePart") then p.Anchored = true; p.CanCollide = false end
			end
		end
	end
end

-- a cut landed on this fighter: kind = "slash" | "graze" | "stab", part = the body part hit
function F:takeHit(kind, part, attacker)
	if self.dead then return nil end
	local acc = part:FindFirstAncestorOfClass("Accessory")
	local name = acc and "Head" or part.Name
	local limb = LIMB[name]
	local core = (name == "Head" or name == "UpperTorso" or name == "LowerTorso")
	self.bleedMul = math.max(self.bleedMul or 0, attacker.cfg.bleedMul)
	local zoneTxt = core and (name == "Head" and "head" or "chest") or (limb and (limb:gsub("_", " "))) or name
	if kind == "slash" and core then
		self:die("killed outright")                                          -- NOTES
		return feed(attacker, self, "killed", nil)
	elseif kind == "slash" and limb then
		self.cuts[limb] = true                                               -- NOTES: limb cut = bleeding
		self:sever(limb)
		return feed(attacker, self, "severed", zoneTxt)
	else
		self.grazes += 1                                                     -- graze head/chest, stab: bleeding
		return feed(attacker, self, "wounded", zoneTxt)
	end
end

-- start actions (they return false if not possible now)
function F:dash(dir)
	if self:busy() or self.dashes <= 0 or dir.Magnitude < 0.1 then return false end
	self.dashes -= 1
	local t = self:now()
	local mul = self.cfg.dashMul * (self:staggered() and Cfg.STAGGER.dashMul or 1)
	self.dashUntil = t + Cfg.DASH.time * mul
	self.dashDir = Vector3.new(dir.X, 0, dir.Z).Unit
	self:addPoise(Cfg.POISE.dash)
	return true
end

function F:thrust()
	if self:busy() or self.sheathed then return false end
	self.thrustUntil = self:now() + Cfg.THRUST.time
	return true
end

function F:drawCut(dir)                     -- from the sheath, in one fast cut toward dir
	if self:busy() or not self.sheathed or not self.cfg.drawCut then return false end
	self.sheathed = false
	local root = self.root.CFrame
	self.aim = (-root.LookVector * 0.3 - root.RightVector * 0.6 - root.UpVector * 0.5).Unit   -- from the left hip
	self.want = dir
	self.drawCutUntil = self:now() + Cfg.DRAW_CUT.time
	self:addPoise(Cfg.POISE.drawCut)
	if self.cfg.drawCutOnly then
		task.delay(0.65, function() if not self.dead then self.sheathed = true end end)   -- Iai: back in the sheath
	end
	return true
end

function F:toggleSheathe(calm)
	if self:busy() then return false end
	if self.sheathed then
		self.sheathed = false
		self.aim = (self.root.CFrame.LookVector - self.root.CFrame.UpVector * 0.4).Unit
		if calm then self.calmUntil = self:now() + Cfg.CALM_DRAW end         -- X: no poise cost
	else
		self.sheathed = true
	end
	return true
end

function F:wipe()
	if self:busy() then return false end
	self.wipeUntil = self:now() + Cfg.WIPE_STUN                             -- NOTES: unstoppable stun
	self:addPoise(-Cfg.POISE.wipe)
	return true
end

return F
