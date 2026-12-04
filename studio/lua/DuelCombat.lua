-- ReplicatedStorage/DuelCombat (ModuleScript). Resolves what happens between two DuelFighters each
-- frame: cuts (slash / graze / stab, by tip speed), blade clashes and parries, kicks.
-- Rules: DuelConfig (NOTES / GUESS marked there).
local RS = game:GetService("ReplicatedStorage")
local Debris = game:GetService("Debris")
local Cfg = require(RS:WaitForChild("DuelConfig"))

local TweenService = game:GetService("TweenService")
local M = {}

-- a clean cut: a thin bright streak along the blade's path through the body, gone in a blink
local function streak(a, b)
	if (b - a).Magnitude < 0.2 then return end
	local p = Instance.new("Part")
	p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch = true, false, false, false
	p.Material, p.Color = Enum.Material.Neon, Color3.fromRGB(255, 235, 235)
	p.Size = Vector3.new(0.05, 0.05, (b - a).Magnitude + 0.6)
	p.CFrame = CFrame.lookAt((a + b) / 2, b)
	p.Parent = workspace
	TweenService:Create(p, TweenInfo.new(0.14), {Transparency = 1, Size = Vector3.new(0.01, 0.01, p.Size.Z)}):Play()
	Debris:AddItem(p, 0.2)
end
M.streak = streak

-- blood: a red mist that hangs for a moment (footage) plus fast droplets
local function who(f) return f.name == "You" and "you" or f.name end

local function blood(pos, n)
	local p = Instance.new("Part")
	p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch, p.Transparency = true, false, false, false, 1
	p.Size, p.Position = Vector3.new(0.2, 0.2, 0.2), pos
	local mist = Instance.new("ParticleEmitter")
	mist.Texture = "rbxasset://textures/particles/smoke_main.dds"
	mist.Color = ColorSequence.new(Cfg.LOOK.bloodColor)
	mist.Size = NumberSequence.new({NumberSequenceKeypoint.new(0, 0.6), NumberSequenceKeypoint.new(1, 2.6)})
	mist.Transparency = NumberSequence.new({NumberSequenceKeypoint.new(0, 0.15), NumberSequenceKeypoint.new(1, 1)})
	mist.Speed, mist.Lifetime, mist.Drag = NumberRange.new(2, 6), NumberRange.new(0.5, 0.9), 4
	mist.SpreadAngle, mist.Rate, mist.LightInfluence = Vector2.new(180, 180), 0, 0.6
	mist.Parent = p
	local drops = Instance.new("ParticleEmitter")
	drops.Color = ColorSequence.new(Cfg.LOOK.bloodColor)
	drops.Size = NumberSequence.new(0.14, 0)
	drops.Speed, drops.Lifetime = NumberRange.new(8, 16), NumberRange.new(0.25, 0.5)
	drops.Acceleration = Vector3.new(0, -40, 0)
	drops.SpreadAngle, drops.Rate = Vector2.new(180, 180), 0
	drops.Parent = p
	p.Parent = workspace
	mist:Emit(math.ceil(n / 2)); drops:Emit(n)
	Debris:AddItem(p, 1.2)
end
M.blood = blood

local function burst(pos, color, n)
	local p = Instance.new("Part")
	p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch, p.Transparency = true, false, false, false, 1
	p.Size, p.Position = Vector3.new(0.2, 0.2, 0.2), pos
	local e = Instance.new("ParticleEmitter")
	e.Color = ColorSequence.new(color)
	e.Size = NumberSequence.new(0.12, 0)
	e.Speed, e.Lifetime = NumberRange.new(6, 14), NumberRange.new(0.15, 0.35)
	e.SpreadAngle, e.Rate, e.LightEmission = Vector2.new(180, 180), 0, 0.6
	e.Parent = p
	p.Parent = workspace
	e:Emit(n or 14)
	Debris:AddItem(p, 0.6)
end
M.burst = burst

-- closest distance between segments p1-q1 and p2-q2
local function segDist(p1, q1, p2, q2)
	local d1, d2, r = q1 - p1, q2 - p2, p1 - p2
	local a, e, f = d1:Dot(d1), d2:Dot(d2), d2:Dot(r)
	local s, t
	if a <= 1e-6 and e <= 1e-6 then return r.Magnitude end
	if a <= 1e-6 then
		s, t = 0, math.clamp(f / e, 0, 1)
	else
		local c = d1:Dot(r)
		if e <= 1e-6 then
			t, s = 0, math.clamp(-c / a, 0, 1)
		else
			local b = d1:Dot(d2)
			local den = a * e - b * b
			s = den ~= 0 and math.clamp((b * f - c * e) / den, 0, 1) or 0
			t = (b * s + f) / e
			if t < 0 then t, s = 0, math.clamp(-c / a, 0, 1)
			elseif t > 1 then t, s = 1, math.clamp((b - c) / a, 0, 1) end
		end
	end
	return ((p1 + d1 * s) - (p2 + d2 * t)).Magnitude, p1 + d1 * s
end
M.segDist = segDist

-- att's blade against def's body. Returns event text, kind, position (or nil).
function M.cuts(att, def)
	if att.dead or def.dead or att.sheathed or att.disarmed or att:busy() then return nil end
	local now = os.clock()
	local cd = att.hitCooldown[def]
	local cooling = cd and now < cd.untilT
	if cooling and cd.kind ~= "graze" then return nil end      -- a graze can still turn into a slash
	local params = RaycastParams.new()
	params.FilterType = Enum.RaycastFilterType.Include
	params.FilterDescendantsInstances = def.body
	local hilt, tip = att:hiltPos(), att:tipPos()
	local mid = (hilt + tip) / 2
	local r = workspace:Raycast(hilt, tip - hilt, params)
	if not r and att.lastTip and (tip - att.lastTip).Magnitude > 0.01 then
		r = workspace:Raycast(att.lastTip, tip - att.lastTip, params)            -- the sweep between frames
	end
	if not r and att.lastMid and (mid - att.lastMid).Magnitude > 0.01 then
		r = workspace:Raycast(att.lastMid, mid - att.lastMid, params)
	end
	if not r then return nil end
	local along = att.tipVel:Dot((tip - hilt).Unit)
	local kind
	if now < att.thrustUntil and along > Cfg.STAB_SPEED then kind = "stab"
	elseif att.tipSpeed >= Cfg.SLASH_SPEED then kind = "slash"
	elseif att.tipSpeed >= Cfg.GRAZE_SPEED then kind = "graze"
	else return nil end                                                          -- resting contact
	if cooling and kind ~= "slash" then return nil end
	local ev = def:takeHit(kind, r.Instance, att, r.Position, att.tipVel)
	if kind == "slash" then att:jolt(Cfg.STEER.slashKeep)                      -- cutting through slows the blade
	elseif kind == "graze" then att:jolt(Cfg.STEER.grazeKeep) end
	if kind == "slash" and att.lastTip then streak(att.lastTip, tip) end
	att.hitCooldown[def] = {untilT = now + Cfg.HIT_COOLDOWN, kind = kind}
	blood(r.Position, kind == "slash" and 30 or 12)
	return ev, kind, r.Position
end

-- blade against blade. Returns event text or nil.
function M.clash(a, b)
	if a.dead or b.dead or a.sheathed or b.sheathed or a.disarmed or b.disarmed then return nil end
	local now = os.clock()
	if now < (a.clashCooldown or 0) then return nil end
	local d, at = segDist(a:hiltPos(), a:tipPos(), b:hiltPos(), b:tipPos())
	if d > Cfg.CLASH_DIST then return nil end
	local sa, sb = a.tipSpeed, b.tipSpeed
	if math.max(sa, sb) < 8 then return nil end                                  -- blades resting together
	for _, f in ipairs({a, b}) do                                               -- NOTES: Iai cuts through blades
		if f.cfg.cutsBlades and now < f.drawCutUntil + 0.05 then return nil end
	end
	a.clashCooldown, b.clashCooldown = now + 0.25, now + 0.25
	burst(at or a:tipPos(), Color3.fromRGB(255, 230, 150), 18)
	local P = Cfg.PARRY
	local function parried(att, holder)
		att.stunUntil = now + P.stun
		att:addPoise(Cfg.POISE.parried)
		local back = (att.aim - att.root.CFrame.LookVector * 1.2 + att.root.CFrame.UpVector * 0.6).Unit
		att:knock(back, att.cfg.turn * 0.9)                                     -- knocked back (momentum, no jump)
		return holder.name .. " parried " .. who(att)
	end
	if sb < P.holdSpeed and sa > P.attackSpeed then return parried(a, b) end    -- GUESS: a held blade parries
	if sa < P.holdSpeed and sb > P.attackSpeed then return parried(b, a) end
	a:addPoise(Cfg.POISE.clash); b:addPoise(Cfg.POISE.clash)                    -- NOTES: clashing costs poise
	a:jolt(Cfg.STEER.clashBounce); b:jolt(Cfg.STEER.clashBounce)               -- both blades bounce back
	return "clash"
end

function M.kick(att, def)
	local now = os.clock()
	if att:busy() or now < att.kickReady then return nil end
	att.kickReady = now + Cfg.KICK.cooldown
	att:addPoise(Cfg.POISE.kick)                                                 -- NOTES: kicking fills poise
	if def.dead then return nil end
	local off = def.root.Position - att.root.Position
	local flat = Vector3.new(off.X, 0, off.Z)
	if flat.Magnitude > Cfg.KICK.range or flat.Unit:Dot(att.root.CFrame.LookVector) < 0.4 then
		return att.name .. " kicked the air"
	end
	def.stunUntil = math.max(def.stunUntil, now + Cfg.KICK.stun)
	def.pushVel = flat.Unit * Cfg.KICK.push / 0.18
	def.pushUntil = now + 0.18
	burst(def.root.Position, Color3.new(1, 1, 1), 8)
	return att.name .. " kicked " .. who(def)
end

return M
