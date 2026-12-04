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
	self.target = Instance.new("Attachment"); self.target.Parent = workspace.Terrain
	self.ikR = ik(self.hum, rig.RightUpperArm, rig.RightHand, self.target)
	if proto:GetAttribute("Dual") then
		self.sword2 = proto:Clone(); self.sword2.Parent = swordParent or rig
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
	self.aim = self.root.CFrame.LookVector
	self.want = self.aim
	if self.ikR then self.ikR.Enabled = true end
	if self.ikL then self.ikL.Enabled = true end
end

function F:destroy()
	self.sword:Destroy(); self.target:Destroy()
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

	if self.dead then
		self.ikR.Enabled = false
		if self.ikL then self.ikL.Enabled = false end
	elseif self.sheathed then
		self.ikR.Enabled = false
		if self.ikL then self.ikL.Enabled = false end
		local lt = self.rig.LowerTorso.CFrame
		local p = (lt * CFrame.new(-0.75, -0.1, 0.25)).Position
		local dir = (-lt.LookVector * 0.85 - lt.UpVector * 0.45).Unit
		self.sword:PivotTo(CFrame.lookAt(p, p + dir) * CFrame.new(0, 0, 0.9))
		if self.sword2 then
			local p2 = (lt * CFrame.new(0.75, -0.1, 0.25)).Position
			self.sword2:PivotTo(CFrame.lookAt(p2, p2 + dir) * CFrame.new(0, 0, 0.9))
		end
	else
		self.ikR.Enabled = true
		if self.ikL then self.ikL.Enabled = true end
		local reach = 1.5
		if t < self.thrustUntil then reach += Cfg.THRUST.reach end
		self.target.WorldPosition = self:shoulder() + self.aim * reach + Vector3.new(0, -0.1, 0)
		local hand = self:handPos()
		self.sword:PivotTo(CFrame.lookAt(hand, hand + self.aim))
		if self.sword2 then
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
	bleed += Cfg.BLEED_GRAZE * self.grazes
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
	self.events = self.events or {}
	table.insert(self.events, self.name .. (kind == "bled out" and " bled out"
		or (self.name == "You" and " were killed outright" or " was killed outright")))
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
	local ev
	if kind == "slash" and core then
		self:die("killed outright")                                          -- NOTES
		ev = attacker.name .. " slashed " .. poss(self.name) .. " " .. zoneTxt
	elseif kind == "slash" and limb then
		self.cuts[limb] = true                                               -- NOTES: limb cut = bleeding
		ev = attacker.name .. " cut " .. poss(self.name) .. " " .. zoneTxt
	else
		self.grazes += 1                                                     -- graze head/chest, stab: bleeding
		ev = attacker.name .. (kind == "stab" and " stabbed " or " grazed ") .. poss(self.name) .. " " .. zoneTxt
	end
	return ev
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
