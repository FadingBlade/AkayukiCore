-- ReplicatedStorage/DuelFighter (ModuleScript). One fighter in the duel trainer: the rig, its blade(s)
-- and the combat state (blood, bleeding, poise, stagger, dashes, sheathed / held / drawn / unequipped,
-- which hip the blade sits on).
-- The blade is steered by an aim direction (the mouse for you, the BotBrain for the bot); it eases
-- toward it (accelerates, then slows near the target) up to the blade's maximum turn rate, so fast
-- swings come from the steering, as in the game, and the edge leads the cut.
-- The body is animated in code (no uploaded animations): low stance with the blade out, torso twist
-- toward the blade, lean into swings and dashes, kick, flinch, stagger wobble, breathing, bow.
-- Clothing comes from DuelOutfit; a slashed limb comes off at the part that was hit, with red stumps.
-- Rules and numbers: DuelConfig (NOTES = game notes, GUESS = to tune).
local RS = game:GetService("ReplicatedStorage")
local Cfg = require(RS:WaitForChild("DuelConfig"))
local Blades = RS:WaitForChild("Blades")
local Outfit = require(RS:WaitForChild("DuelOutfit"))
local Debris = game:GetService("Debris")
local STUMP = Color3.fromRGB(120, 6, 14)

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

-- scabbard: lacquered body (anchored, placed each frame) with a horn mouth ring, an end cap and a cord,
-- welded to it so they follow
local function saya(len, parent)
	local p = Instance.new("Part")
	p.Name, p.Size, p.Color, p.Material = "Saya", Vector3.new(0.2, 0.24, len + 0.15), Cfg.LOOK.sayaColor, Enum.Material.SmoothPlastic
	p.Reflectance = 0.12
	p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch = true, false, false, false
	local function deco(name, size, off, color, mat)
		local d = Instance.new("Part")
		d.Name, d.Size, d.Color, d.Material = name, size, color, mat or Enum.Material.SmoothPlastic
		d.Anchored, d.CanCollide, d.CanQuery, d.CanTouch, d.Massless = false, false, false, false, true
		d.CFrame = p.CFrame * off
		local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = p, d, d
		d.Parent = p
	end
	local z = p.Size.Z / 2
	deco("Koiguchi", Vector3.new(0.23, 0.27, 0.08), CFrame.new(0, 0, z - 0.04), Color3.fromRGB(28, 24, 22))
	deco("Kojiri", Vector3.new(0.22, 0.26, 0.07), CFrame.new(0, 0, -z + 0.035), Color3.fromRGB(40, 36, 32), Enum.Material.Metal)
	deco("Sageo", Vector3.new(0.035, 0.035, 0.7), CFrame.new(0.11, -0.05, z - 0.45) * CFrame.Angles(0.25, 0, 0),
		Color3.fromRGB(70, 40, 90), Enum.Material.Fabric)
	p.Parent = parent
	return p
end
local function showSaya(p, on)
	if not p then return end
	p.Transparency = on and 0 or 1
	for _, d in ipairs(p:GetChildren()) do if d:IsA("BasePart") then d.Transparency = on and 0 or 1 end end
end

-- a fighter's copy of a blade model: every part welded to the Handle, so a dropped blade falls as one
-- piece (4 Dec: the detailed blade's parts fell apart, the thin Handle dropped out of the world and the
-- trainer errored every frame)
local function makeSword(proto, parent)
	local sw = proto:Clone()
	local h = sw:FindFirstChild("Handle")
	for _, p in ipairs(sw:GetDescendants()) do
		if p:IsA("BasePart") and p ~= h then
			local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = h, p, p
		end
	end
	sw.Parent = parent
	return sw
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
	local seed = 0
	for i = 1, #name do seed += name:byte(i) * i end
	Outfit.dress(rig, seed + (rig:GetAttribute("OutfitSeed") or 0))   -- same name -> same clothes
	-- procedural animation: the base offset of each joint. Outfit rigs use AnimationConstraint joints
	-- (offset = Attachment0.CFrame); older rigs use Motor6D (offset = C0). Same meaning for both.
	self.motors = {}
	for _, pn in ipairs({"LowerTorso", "UpperTorso", "Head", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg"}) do
		local part = rig:FindFirstChild(pn)
		for _, m in ipairs(part and part:GetChildren() or {}) do
			if m:IsA("Motor6D") then self.motors[m.Name] = {m, m.C0, "C0"}
			elseif m:IsA("AnimationConstraint") and m.Attachment0 then
				self.motors[m.Name] = {m.Attachment0, m.Attachment0.CFrame, "CFrame"}
			end
		end
	end
	local proto = Blades[self.cfg.model]
	self.len = proto:GetAttribute("Length") or 3
	self.proto, self.swordParent = proto, swordParent or rig
	local r0 = self.root.CFrame
	self.shoulderOff = {[1] = r0:PointToObjectSpace(rig.RightUpperArm.Position),
		[-1] = r0:PointToObjectSpace(rig.LeftUpperArm.Position)}
	self.sword = makeSword(proto, self.swordParent)
	styleTrail(self.sword, self.len)
	self.saya = saya(self.len, swordParent or rig)
	self.target = Instance.new("Attachment"); self.target.Parent = workspace.Terrain
	self.ikR = ik(self.hum, rig.RightUpperArm, rig.RightHand, self.target)
	self.swappable = not proto:GetAttribute("Dual") and not proto:GetAttribute("TwoHanded")   -- K hip swap
	if self.swappable then
		self.ikSwap = ik(self.hum, rig.LeftUpperArm, rig.LeftHand, self.target)   -- sword in the left hand
		self.ikSwap.Enabled = false
	end
	if proto:GetAttribute("Dual") then
		self.sword2 = makeSword(proto, swordParent or rig)
		styleTrail(self.sword2, self.len)
		self.saya2 = saya(self.len, swordParent or rig)
		self.target2 = Instance.new("Attachment"); self.target2.Parent = workspace.Terrain
		self.ikL = ik(self.hum, rig.LeftUpperArm, rig.LeftHand, self.target2)
	elseif proto:GetAttribute("TwoHanded") then
		self.ikL = ik(self.hum, rig.LeftUpperArm, rig.LeftHand, self.sword.Handle.LeftGrip)
	end
	-- elbow poles: without one the solver picks any elbow direction and can flip it between frames
	-- (elbows up / behind = the "impossible angles", 4 Dec late). Placed each frame, out, down and back.
	self.poleR = Instance.new("Attachment"); self.poleR.Parent = workspace.Terrain
	self.poleL = Instance.new("Attachment"); self.poleL.Parent = workspace.Terrain
	-- the outfit rigs carry ragdoll joint limits (shoulder cone 110 deg around "outward", elbow 20, wrist
	-- 30); IKControl obeys them, so the hand stopped ~0.4 studs short of a grip in front of the chest
	-- (measured 4 Dec late: gap p50 0.38 -> 0.03 with them off). The poles now decide how the arm bends.
	for _, c in ipairs(rig:GetDescendants()) do
		if c:IsA("BallSocketConstraint") and (c.Name:find("Shoulder") or c.Name:find("Elbow") or c.Name:find("Wrist")) then
			c.LimitsEnabled, c.TwistLimitsEnabled = false, false
		end
	end
	self.ikR.Pole = self.poleR
	if self.ikSwap then self.ikSwap.Pole = self.poleL end
	if self.ikL then self.ikL.Pole = self.poleL end
	self.body = {}
	for _, p in ipairs(rig:GetDescendants()) do
		if p:IsA("BasePart") and p.Name ~= "HumanoidRootPart" and not p:GetAttribute("Cloth")
			and not p:IsDescendantOf(self.sword) and not (self.sword2 and p:IsDescendantOf(self.sword2)) then
			table.insert(self.body, p)
		end
	end
	self.ghost = table.clone(self.body)              -- everything to see through on your own body
	for _, c in ipairs(Outfit.parts(rig)) do table.insert(self.ghost, c) end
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
	self.holding = false            -- E: hand on the hilt (optional before a draw)
	self.unequipped = false         -- Z: blade put away (no scabbard on the hip, nothing to do)
	self.side = self.side or 1      -- K: 1 = sword in the right hand (scabbard on the left hip), -1 = swapped
	self.bowUntil = 0
	self.drawCutUntil, self.thrustUntil, self.wipeUntil, self.calmUntil = 0, 0, 0, 0
	self.dashes, self.dashTimer, self.dashUntil, self.dashDir = self.cfg.dashes, 0, 0, Vector3.zero
	self.kickReady = 0
	self.hitCooldown = {}
	self.prevTip, self.prevMid, self.tipVel, self.tipSpeed = nil, nil, Vector3.zero, 0
	self.turnSpeed = 0
	self.omega = Vector3.zero       -- blade angular velocity (rad/s): the swing's momentum
	self.lead = Vector3.zero        -- edge-lead roll, eased
	self.thrustExt = 0              -- 0..1 arm extension of a thrust
	self.flinchT = nil
	if self.marks then for _, m in ipairs(self.marks) do m:Destroy() end end
	self.marks = {}                 -- stumps, wound marks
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
	if self.ikR then self.ikR.Enabled = self.side == 1 end
	if self.ikSwap then self.ikSwap.Enabled = self.side == -1 end
	if self.ikL then self.ikL.Enabled = true end
	showSaya(self.saya, true); showSaya(self.saya2, true)
	if self.swordHidden then self:showSword(true) end
	if self.motors then for _, m in pairs(self.motors) do m[1][m[3]] = m[2] end end
	self.anim = nil
end

function F:destroy()
	self.sword:Destroy(); self.target:Destroy(); self.saya:Destroy()
	if self.saya2 then self.saya2:Destroy() end
	if self.sword2 then self.sword2:Destroy() end
	if self.target2 then self.target2:Destroy() end
	if self.ikR then self.ikR:Destroy() end
	if self.ikL then self.ikL:Destroy() end
	if self.ikSwap then self.ikSwap:Destroy() end
	if self.poleR then self.poleR:Destroy() end
	if self.poleL then self.poleL:Destroy() end
	if self.motors then for _, m in pairs(self.motors) do m[1][m[3]] = m[2] end end
	if self.marks then for _, m in ipairs(self.marks) do m:Destroy() end end
end

function F:now() return os.clock() end
function F:staggered() return self:now() < self.staggerUntil end
function F:busy()                                  -- can't swing or act
	local t = self:now()
	return self.dead or t < self.stunUntil or t < self.wipeUntil or t < self.stuckUntil
end

-- the aim pivot: a fixed point on the body (the sword arm's rest position in the root's frame, lowered
-- with the stance), not the animated arm. Aiming from the animated arm fed back into the torso twist
-- that follows the blade and made the blade wobble (4 Dec).
function F:shoulder()
	local off = self.shoulderOff[self.side]
	local drop = Cfg.ANIM.drop * (self.anim and self.anim.crouch or 0)
	return self.root.CFrame:PointToWorldSpace(off - Vector3.new(0, drop, 0))
end
-- where the hand holding a blade pointing along dir sits (4 Dec late; your recording: hands close in front
-- of the chest, the blade does the pointing). Root space: a level blade puts the grip at chest height in
-- front of the body on the sword side; it follows the blade a little sideways and up / down (high guard =
-- hands at the forehead, low guard = hands at the belt), comes closer when the blade points up, down or
-- across, and stays within arm's reach of the shoulder. The whole grip turns with the torso twist.
-- ext = thrust extension 0..1 (the arm straightens along the blade).
function F:gripFor(dir, side, ext)
	local A = Cfg.ARM
	local root = self.root.CFrame
	local st = self.anim or {}
	local drop = Cfg.ANIM.drop * (st.crouch or 0)
	local sh = self.shoulderOff[side]
	local d = root:VectorToObjectSpace(dir)
	local g = Vector3.new(side * A.x + d.X * A.swayX,
		sh.Y + A.y + d.Y * A.swayY - drop,
		-A.fwd * (0.65 + 0.35 * math.max(0, -d.Z)))
	local j = Vector3.new(sh.X, sh.Y + 0.4 - drop, sh.Z)          -- the shoulder joint (top of the upper arm)
	local maxR = A.maxReach
	if ext and ext > 0 then
		g += d * Cfg.THRUST.reach * ext
		maxR += 0.25 * ext
	end
	local v = g - j
	local L = v.Magnitude
	if L > maxR then g = j + v * (maxR / L)
	elseif L < A.minReach and L > 1e-3 then g = j + v * (A.minReach / L) end
	return (root * CFrame.Angles(0, st.yaw or 0, 0)):PointToWorldSpace(g)
end
-- the sword hand's grip now (aim from here: the tip is blade length along self.aim from it)
function F:grip() return self:gripFor(self.aim, self.side, self.thrustExt) end
-- how far in front of the body the tip reaches (bot footwork)
function F:reach() return Cfg.ARM.fwd + self.len end

-- which way the blade's spine faces (its edge, -Y, is opposite). A fixed reference in the body's frame:
-- edge down for a level blade, toward the opponent for a raised or lowered one. In a fast cut the edge
-- turns to lead (lead = eased, see step). No switching, so no flicker (the old edge-lead switch at a turn
-- speed of 4 rolled the blade back and forth: one of the jitter sources, 4 Dec late).
function F:bladeUp(dir, lead)
	local root = self.root.CFrame
	local ref = root.UpVector - root.LookVector * 0.5
	local v = ref * (1 - math.min(1, lead.Magnitude)) + lead
	local up = v - dir * v:Dot(dir)
	if up.Magnitude < 0.3 then                                         -- blade along the reference: lean on the side
		local r = root.RightVector - dir * root.RightVector:Dot(dir)
		up += r * (0.3 - up.Magnitude) * 3
	end
	return up.Magnitude > 1e-3 and up.Unit or root.RightVector
end

-- hits push the blade around: k scales the swing's momentum (a cut slows it, a clash bounces it back)
function F:jolt(k) self.omega = (self.omega or Vector3.zero) * k end
-- start the blade turning toward dir at speed (rad/s): draw-cuts, being parried
function F:knock(dir, speed)
	local axis = self.aim:Cross(dir)
	if axis.Magnitude > 1e-4 then self.omega = axis.Unit * speed end
end

function F:handPos() return (self.side == 1 and self.rig.RightHand or self.rig.LeftHand).Position end
function F:swordArm() return self.side == 1 and "right_arm" or "left_arm" end
function F:armed() return not (self.sheathed or self.unequipped or self.disarmed or self.dead) end
function F:tipPos() self:ensureSwords(); return self.sword.Handle.Tip.WorldPosition end
function F:hiltPos() self:ensureSwords(); return self.sword.Handle.Hilt.WorldPosition end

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
-- safety net: a blade whose Handle is gone (fell out of the world) is replaced, never left broken
function F:ensureSwords()
	for _, key in ipairs({"sword", "sword2"}) do
		local sw = self[key]
		if sw and not (sw.Parent and sw:FindFirstChild("Handle")) then
			sw:Destroy()
			local new = makeSword(self.proto, self.swordParent)
			styleTrail(new, self.len)
			if self.disarmed then                          -- it was lost anyway: leave it on the ground by the feet
				new:PivotTo(self.root.CFrame * CFrame.new(1.2, -2.8, 0) * CFrame.Angles(0, math.pi / 2, 0))
			end
			self[key] = new
			if key == "sword" and self.ikL and self.proto:GetAttribute("TwoHanded") then
				self.ikL.Target = new.Handle.LeftGrip
			end
			self.prevTip, self.prevMid = nil, nil
		end
	end
end

-- Z: the blade is hidden (not moved away: a part sent below the world is deleted by Roblox)
function F:showSword(on)
	for _, sw in ipairs({self.sword, self.sword2}) do
		for _, p in ipairs(sw:GetDescendants()) do
			if p:IsA("BasePart") then p.LocalTransparencyModifier = on and 0 or 1
			elseif p:IsA("Trail") then p.Enabled = on end
		end
	end
	self.swordHidden = not on
end

function F:step(dt)
	self:ensureSwords()
	local root = self.root.CFrame
	local t = self:now()
	local want = self.want
	local flourish = t < self.wipeUntil and t < self.wipeUntil - Cfg.WIPE_STUN + Cfg.WIPE_RAISE
	if flourish then
		want = (root.UpVector * 0.9 + root.LookVector * 0.35 + root.RightVector * 0.2 * self.side).Unit   -- wipe: blade raised high first
	elseif self:busy() and not self.dead then
		want = (root.LookVector * 0.6 - root.UpVector * 0.8).Unit            -- blade lowered while stunned / wiping
	end
	-- the blade never points back through your body: at most ARM.back behind (wind-ups keep their side)
	local A = Cfg.ARM
	local wl = root:VectorToObjectSpace(want)
	if wl.Z > A.back then
		local xy = Vector3.new(wl.X, wl.Y, 0)
		if xy.Magnitude < 1e-3 then xy = Vector3.yAxis end
		want = root:VectorToWorldSpace(xy.Unit * math.sqrt(1 - A.back * A.back) + Vector3.new(0, 0, A.back))
	end
	-- weighted blade: a spring with momentum (DuelConfig.STEER). The blade speeds up over `accel` s,
	-- carries a little past where you stopped, and can't reverse instantly. Substeps keep it steady at
	-- any frame rate.
	local St = Cfg.STEER
	local fast = t < self.drawCutUntil
	local maxTurn = self.cfg.turn * (fast and 1.8 or 1)
	local wn = self.cfg.turn * St.freq
	local maxAcc = self.cfg.turn / St.accel * (fast and 3 or 1)
	local w = self.omega or Vector3.zero
	local n = math.clamp(math.ceil(dt * 240), 1, 8)
	local h = dt / n
	for _ = 1, n do
		local ang = math.acos(math.clamp(self.aim:Dot(want), -1, 1))
		local axis = self.aim:Cross(want)
		if axis.Magnitude < 1e-5 then
			axis = ang > 1 and root.UpVector:Cross(self.aim) or Vector3.zero   -- straight opposite: pick a side
		end
		if axis.Magnitude > 1e-6 then axis = axis.Unit end
		local acc = axis * (ang * wn * wn) - w * (2 * St.damping * wn)
		if acc.Magnitude > maxAcc then acc = acc.Unit * maxAcc end
		w += acc * h
		w -= self.aim * w:Dot(self.aim)                                   -- turning only, no spin about the blade
		if w.Magnitude > maxTurn then w = w.Unit * maxTurn end
		local a = w.Magnitude * h
		if a > 1e-7 then self.aim = CFrame.fromAxisAngle(w.Unit, a):VectorToWorldSpace(self.aim).Unit end
	end
	self.omega = w
	self.turnSpeed = w.Magnitude
	if self.turnSpeed > 1e-3 then self.swingDir = w:Cross(self.aim).Unit end   -- where the blade is moving
	-- edge lead: the edge turns into a fast cut, eased in and out
	local s = math.clamp(self.turnSpeed / (0.6 * self.cfg.turn), 0, 1) * 0.8
	local leadGoal = (s > 0 and self.swingDir) and -self.swingDir * s or Vector3.zero
	self.lead = (self.lead or Vector3.zero):Lerp(leadGoal, math.min(1, dt * 14))
	-- thrust: the arm straightens out along the blade and back
	local ext = self.thrustExt or 0
	if t < self.thrustUntil then ext = math.min(1, ext + dt / A.thrustOut) else ext = math.max(0, ext - dt / A.thrustBack) end
	self.thrustExt = ext
	self:animate(dt, t)
	if self.turnSpeed > 6 and not self:busy() then self:addPoise(Cfg.POISE.swingPerRad * self.turnSpeed * dt) end

	-- scabbards on the hips (always there; the blade goes in when sheathed)
	local lt = self.rig.LowerTorso.CFrame
	local sdir = (-lt.LookVector * 0.85 - lt.UpVector * 0.45).Unit
	local function hip(x) local p = (lt * CFrame.new(x, -0.1, 0.25)).Position; return CFrame.lookAt(p, p + sdir) * CFrame.new(0, 0, 0.9) end
	local hx = -0.75 * self.side                       -- the scabbard sits on the hip opposite the sword hand
	self.saya.CFrame = hip(hx) * CFrame.new(0, 0, -self.len / 2 + 0.1)
	if self.saya2 then self.saya2.CFrame = hip(-hx) * CFrame.new(0, 0, -self.len / 2 + 0.1) end
	local ikMain = self.side == 1 and self.ikR or self.ikSwap
	local ikOff = self.side == 1 and self.ikSwap or self.ikR
	if ikOff then ikOff.Enabled = false end
	local pole = A.pole
	self.poleR.WorldPosition = root:PointToWorldSpace(pole)
	self.poleL.WorldPosition = root:PointToWorldSpace(Vector3.new(-pole.X, pole.Y, pole.Z))
	local function armsOff() ikMain.Enabled = false; if self.ikL then self.ikL.Enabled = false end end
	if self.disarmed or self.dead then
		armsOff()
	elseif self.unequipped then
		armsOff()
		self.sword:PivotTo(hip(hx))                    -- put away (Z): hidden at the hip
		if self.sword2 then self.sword2:PivotTo(hip(-hx)) end
	elseif self.sheathed then
		armsOff()
		self.sword:PivotTo(hip(hx))
		if self.sword2 then self.sword2:PivotTo(hip(-hx)) end
		if self.holding and not self:busy() then       -- E: sword hand across the body on the hilt
			ikMain.Enabled = true
			self.target.WorldPosition = (hip(hx) * CFrame.new(0, 0, -0.35)).Position
		end
	else
		local noLeft = self.lost and self.lost.left_arm
		ikMain.Enabled = true
		if self.ikL then self.ikL.Enabled = not noLeft end
		-- the sword sits on the planned grip, not on last frame's solved hand (that lagged a frame and
		-- shook with the arm); the hand is pulled onto the same point by IK
		local grip = self:gripFor(self.aim, self.side, ext)
		self.gripPos = grip
		self.target.WorldPosition = grip
		self.sword:PivotTo(CFrame.lookAt(grip, grip + self.aim, self:bladeUp(self.aim, self.lead)))
		if self.sword2 and not noLeft then
			local mirror = (self.aim - 2 * self.aim:Dot(root.RightVector) * root.RightVector).Unit
			local guardL = (mirror + root.LookVector * 0.5).Unit
			local g2 = self:gripFor(guardL, -self.side, 0)
			self.target2.WorldPosition = g2
			self.sword2:PivotTo(CFrame.lookAt(g2, g2 + guardL, self:bladeUp(guardL, Vector3.zero)))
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

-- the body in code: joint offsets on top of the walk animation (values: DuelConfig.ANIM, GUESS)
function F:animate(dt, t)
	local M = self.motors
	if not M then return end
	local A = Cfg.ANIM
	local root = self.root.CFrame
	local st = self.anim or {}
	self.anim = st
	local function ease(cur, goal, rate) return (cur or 0) + (goal - (cur or 0)) * math.min(1, dt * rate) end
	local alive, drawn = not self.dead, self:armed()
	st.crouch = ease(st.crouch, (drawn and alive) and 1 or A.relaxed, 6)          -- low stance with the blade out
	local yawTo = 0                                                              -- torso turns with the blade
	local flat = Vector3.new(self.aim.X, 0, self.aim.Z)
	if drawn and flat.Magnitude > 0.2 then
		local l = root:VectorToObjectSpace(flat.Unit)
		yawTo = math.clamp(math.atan2(-l.X, -l.Z), -A.twist, A.twist) * 0.6
	end
	st.yaw = ease(st.yaw, yawTo, 10)
	local lean = A.lean * st.crouch + math.clamp(self.turnSpeed / 20, 0, 1) * A.swingLean
	if t < self.bowUntil and alive then lean += Cfg.BOW.lean end                  -- G bow
	local dashing = t < self.dashUntil + 0.08
	local dl = dashing and root:VectorToObjectSpace(self.dashDir) or Vector3.zero
	st.dashF = ease(st.dashF, -dl.Z, 14)
	st.dashR = ease(st.dashR, dl.X, 14)
	lean += st.dashF * A.dashLean
	if self.flinchT then lean -= math.exp(-(t - self.flinchT) * 10) * A.flinch end  -- hit: jolt back
	if t < self.stunUntil then lean -= 0.18 end
	local roll = -st.dashR * A.dashLean * 0.7
	if alive and self:staggered() then roll += math.sin(t * 9) * A.wobble; lean += 0.12 end
	st.lean = ease(st.lean, lean, 12)
	local breathe = math.sin(t * math.pi * 0.6) * 0.02
	if self.kickReady ~= st.lastKick then                                         -- a kick just started
		if st.lastKick ~= nil and self.kickReady > 0 then st.kickT = t end
		st.lastKick = self.kickReady
	end
	local ku = st.kickT and (t - st.kickT) / A.kickTime or 2
	local kick = (ku >= 0 and ku < 1) and math.sin(math.pi * ku) or 0
	local c = st.crouch
	local function set(n, cf) local m = M[n]; if m then m[1][m[3]] = m[2] * cf end end
	set("Root", CFrame.new(0, -A.drop * c, 0))
	set("Waist", CFrame.Angles(-(st.lean + breathe), st.yaw, roll))
	set("Neck", CFrame.Angles(st.lean * 0.5, -st.yaw * 0.7, -roll * 0.5))
	set("RightHip", CFrame.Angles(A.hip * c + A.stagger * c + kick * A.kick, 0, 0))
	set("LeftHip", CFrame.Angles(A.hip * c - A.stagger * c, 0, 0))
	set("RightKnee", CFrame.Angles(-A.knee * c * (1 - kick), 0, 0))
	set("LeftKnee", CFrame.Angles(-A.knee * c, 0, 0))
	if workspace:GetAttribute("DuelDebug") then
		local n = 0; for _ in pairs(M) do n += 1 end
		self.rig:SetAttribute("AnimDbg", ("motors %d crouch %.2f lean %.2f"):format(n, c, st.lean))
	end
end

-- a mark welded to a body part (stump caps, wounds); removed by reset()
function F:mark(host, size, cf, color, neon, shape)
	local m = Instance.new("Part")
	m.Name, m.Size, m.Color = "Wound", size, color
	m.Material = neon and Enum.Material.Neon or Enum.Material.SmoothPlastic
	if shape then m.Shape = shape end
	m.CanCollide, m.CanQuery, m.CanTouch, m.Massless, m.Anchored = false, false, false, true, false
	m.CFrame = cf
	local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = host, m, m
	m.Parent = host
	table.insert(self.marks, m)
	if neon then task.delay(0.25, function() if m.Parent then m.Material = Enum.Material.SmoothPlastic end end) end
	return m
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

local CHAIN = {UpperArm = {"UpperArm", "LowerArm", "Hand"}, LowerArm = {"LowerArm", "Hand"}, Hand = {"Hand"},
	UpperLeg = {"UpperLeg", "LowerLeg", "Foot"}, LowerLeg = {"LowerLeg", "Foot"}, Foot = {"Foot"}}

-- a slashed limb comes off (footage: "Severed ... left arm") at the part the blade hit: a cut through
-- the forearm takes the forearm and hand, a cut through the upper arm the whole arm. Red caps close the
-- stump and the falling piece; the stump spurts for a moment. The sword arm takes the blade with it
-- (GUESS: in the trainer a fighter without a sword arm can only move, kick and bleed)
function F:sever(limb, hitName)
	local names = LIMB_PARTS[limb]
	if not names or (self.lost and self.lost[limb]) then return end
	if hitName and LIMB[hitName] == limb then
		local sideName, seg = hitName:match("^(%u%l+)(%u.*)$")
		if sideName and CHAIN[seg] then
			names = {}
			for _, n in ipairs(CHAIN[seg]) do table.insert(names, sideName .. n) end
		end
	end
	local firstOrig = self.rig:FindFirstChild(names[1])
	-- the joint above the cut: host part, its frame on the host, its frame on the falling piece
	local joint
	if firstOrig then
		local m6 = firstOrig:FindFirstChildOfClass("Motor6D")
		local ac = firstOrig:FindFirstChildOfClass("AnimationConstraint")
		if m6 and m6.Part0 then joint = {host = m6.Part0, wcf = m6.Part0.CFrame * m6.C0, c1 = m6.C1}
		elseif ac and ac.Attachment0 and ac.Attachment1 then
			joint = {host = ac.Attachment0.Parent, wcf = ac.Attachment0.WorldCFrame, c1 = ac.Attachment1.CFrame}
		end
	end
	self.lost = self.lost or {}
	self.lost[limb] = true
	self.severed = self.severed or {}
	local model = Instance.new("Model"); model.Name = "SeveredLimb"
	local first
	for _, n in ipairs(names) do
		local p = self.rig:FindFirstChild(n)
		if p then
			local c = p:Clone()
			for _, d in ipairs(c:GetChildren()) do      -- body joints go; clothing / mark welds stay (cloned with it)
				if d:IsA("JointInstance") or d:IsA("Constraint") or d:IsA("WeldConstraint") then d:Destroy() end
			end
			c.Anchored, c.CanCollide, c.CanQuery, c.CanTouch = false, true, false, false
			c.LocalTransparencyModifier = 0
			for _, d in ipairs(c:GetDescendants()) do if d:IsA("BasePart") then d.LocalTransparencyModifier = 0 end end
			c.Parent = model
			if first then local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = first, c, c
			else first = c end
			for _, q in ipairs({p, table.unpack(p:GetDescendants())}) do      -- hide the limb and its clothing
				if q:IsA("BasePart") then
					if q:GetAttribute("T0") == nil then q:SetAttribute("T0", q.Transparency) end
					q.Transparency = 1
					table.insert(self.severed, q)
				end
			end
		end
	end
	model.Parent = workspace
	if joint and joint.host and first then              -- clean cut: red caps on the stump and the piece
		local d = math.min(firstOrig.Size.X, firstOrig.Size.Z) * 0.95
		local cap = self:mark(joint.host, Vector3.new(0.08, d, d), joint.wcf * CFrame.Angles(0, 0, math.pi / 2),
			STUMP, false, Enum.PartType.Cylinder)
		local sp = Instance.new("ParticleEmitter")
		sp.Color = ColorSequence.new(Cfg.LOOK.bloodColor)
		sp.Size = NumberSequence.new(0.14, 0)
		sp.Rate, sp.Lifetime, sp.Speed = 70, NumberRange.new(0.3, 0.6), NumberRange.new(5, 9)
		sp.SpreadAngle, sp.Acceleration = Vector2.new(18, 18), Vector3.new(0, -40, 0)
		sp.EmissionDirection = Enum.NormalId.Left
		sp.Parent = cap
		task.delay(Cfg.LOOK.spurt, function() sp.Enabled = false end)
		local pc = Instance.new("Part")
		pc.Name, pc.Shape, pc.Size, pc.Color, pc.Material = "Cut", Enum.PartType.Cylinder, Vector3.new(0.08, d, d), STUMP, Enum.Material.SmoothPlastic
		pc.CanCollide, pc.CanQuery, pc.CanTouch, pc.Massless = false, false, false, true
		pc.CFrame = first.CFrame * joint.c1 * CFrame.Angles(0, 0, math.pi / 2)
		local w = Instance.new("WeldConstraint"); w.Part0, w.Part1, w.Parent = first, pc, pc
		pc.Parent = model
	end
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
	if limb == self:swordArm() then self:disarm() end
	if limb == "left_arm" and self.ikSwap and self.side == -1 then self.ikSwap.Enabled = false end
	if limb == "left_arm" and self.side == 1 then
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
		sw.Handle.AssemblyLinearVelocity = Vector3.new(0, 4, 0)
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
-- pos / dir (optional): where the blade met the body and which way it was moving (for the wound mark)
function F:takeHit(kind, part, attacker, pos, dir)
	if self.dead then return nil end
	self.flinchT = self:now()
	if pos and part:IsA("BasePart") then                 -- a cut line where the blade went through
		local d = (dir and dir.Magnitude > 0.1) and dir.Unit or self.root.CFrame.RightVector
		local len = kind == "slash" and 1.3 or (kind == "stab" and 0.25 or 0.6)
		local cf = CFrame.lookAt(pos, pos + d)
		if math.abs(d:Dot(Vector3.yAxis)) > 0.98 then cf = CFrame.lookAt(pos, pos + d, Vector3.xAxis) end
		self:mark(part, Vector3.new(0.07, 0.07, len), cf, kind == "slash" and Color3.fromRGB(200, 10, 20) or Cfg.LOOK.bloodColor,
			kind == "slash")
	end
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
		self:sever(limb, name)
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
	if self:busy() or not self:armed() then return false end
	self.thrustUntil = self:now() + Cfg.THRUST.time
	return true
end

-- from the sheath, in one fast cut toward dir. E (hand on the hilt) is optional: your 4 Dec recording
-- has fights with no E at all. The player needs lock-on to draw ("Q lock on to draw"): DuelClient checks that.
function F:drawCut(dir)
	if self:busy() or not self.sheathed or self.unequipped or not self.cfg.drawCut then return false end
	self.sheathed, self.holding = false, false
	local root = self.root.CFrame
	self.aim = (-root.LookVector * 0.3 - root.RightVector * 0.6 * self.side - root.UpVector * 0.5).Unit   -- from the scabbard hip
	self.want = dir
	self.drawCutUntil = self:now() + Cfg.DRAW_CUT.time
	self:knock(dir, self.cfg.turn * 1.4)                 -- a draw-cut leaves the sheath already moving fast
	self:addPoise(Cfg.POISE.drawCut)
	if self.cfg.drawCutOnly then
		task.delay(0.65, function() if not self.dead then self.sheathed, self.holding = true, true end end)   -- Iai: back in the sheath, hand stays on the hilt
	end
	return true
end

-- E: sheathed -> take hold of the hilt -> (E again lets go); drawn -> sheathe. Returns the new state name.
function F:grab()
	if self:busy() or self.unequipped or self.disarmed then return nil end
	if not self.sheathed then
		self.sheathed, self.holding = true, false
		return "sheathed"
	end
	self.holding = not self.holding
	return self.holding and "holding" or "let go"
end

-- X calm draw: out of the sheath with no poise cost; works without E first (your key log 4 Dec: X with
-- no E before it). Also used by the bot.
function F:toggleSheathe(calm)
	if self:busy() or self.unequipped or self.disarmed then return false end
	if self.sheathed then
		self.sheathed, self.holding = false, false
		self.aim = (self.root.CFrame.LookVector - self.root.CFrame.UpVector * 0.4).Unit
		self.omega = Vector3.zero
		if calm then self.calmUntil = self:now() + Cfg.CALM_DRAW end         -- X: no poise cost
	else
		self.sheathed, self.holding = true, false
	end
	return true
end

-- Z: put the blade away / take it out again (comes back sheathed)
function F:toggleEquip()
	if self:busy() or self.disarmed then return false end
	self.unequipped = not self.unequipped
	self.sheathed, self.holding = true, false
	showSaya(self.saya, not self.unequipped); showSaya(self.saya2, not self.unequipped)
	self:showSword(not self.unequipped)
	return true
end

-- K: swap the sword hand and the scabbard's hip (one-handed blades only in the trainer: GUESS)
function F:hipSwap()
	if not self.swappable or self:busy() or self.disarmed then return false end
	local other = self.side == 1 and "left_arm" or "right_arm"
	if self.lost and self.lost[other] then return false end
	self.side = -self.side
	return true
end

-- G: bow (both fighters bow at the start of a round)
function F:bow(seconds) self.bowUntil = self:now() + (seconds or Cfg.BOW.time) end

function F:wipe()
	if self:busy() then return false end
	self.wipeUntil = self:now() + Cfg.WIPE_STUN                             -- NOTES: unstoppable stun (blade raised, then lowered)
	self:addPoise(-Cfg.POISE.wipe)
	return true
end

return F
