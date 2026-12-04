-- StarterPlayerScripts/DuelClient (LocalScript). The duel trainer: you against the sparring bot (or
-- two bots, to watch), in the arenas of Workspace.Arenas. Runs when workspace attribute
-- AkaMode = "Duel"; SynthDriver runs when it is "Synth". Everything is local to your client (a private
-- single-player trainer): the bot, the blades, hits and bleeding.
-- Controls (as in the game notes): mouse steers the blade; hold LMB + swipe = draw-cut (from the
-- sheath); LMB with the blade out = thrust; E sheathe / draw; X calm draw; Shift dash; F kick;
-- Q lock-on; R wipe; Space jump; G bow / start; M menu.
-- With "Record labels" on, the frame barcode (SynthCode v2) is drawn so synth_capture.py can save your
-- fights with exact labels: opp = the bot, me = you; zone / phase / tti come from the bot's attack.
local RS = game:GetService("ReplicatedStorage")
if (workspace:GetAttribute("AkaMode") or "Synth") ~= "Duel" then return end

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local UIS = game:GetService("UserInputService")
local Lighting = game:GetService("Lighting")
local StarterGui = game:GetService("StarterGui")

local Cfg = require(RS:WaitForChild("DuelConfig"))
local Fighter = require(RS:WaitForChild("DuelFighter"))
local Combat = require(RS:WaitForChild("DuelCombat"))
local Bot = require(RS:WaitForChild("DuelBot"))
local Hud = require(RS:WaitForChild("DuelHud"))
local LabelKit = require(RS:WaitForChild("LabelKit"))

local player = Players.LocalPlayer
local cam = workspace.CurrentCamera
local outfits = RS:WaitForChild("Outfits", 60)
while outfits and not outfits:GetAttribute("Ready") do task.wait(0.1) end
local arenas = workspace:WaitForChild("Arenas"):GetChildren()
table.sort(arenas, function(a, b) return a.Name < b.Name end)
pcall(StarterGui.SetCoreGuiEnabled, StarterGui, Enum.CoreGuiType.PlayerList, false)
pcall(StarterGui.SetCoreGuiEnabled, StarterGui, Enum.CoreGuiType.Backpack, false)
pcall(StarterGui.SetCoreGuiEnabled, StarterGui, Enum.CoreGuiType.Health, false)

local swordFolder = Instance.new("Folder"); swordFolder.Name = "DuelBlades"; swordFolder.Parent = workspace
local rng = Random.new()

local S = {myBlade = "katana", botBlade = "random", difficulty = "Normal", firstTo = Cfg.ROUND.firstTo,
	mode = "you", cue = false, record = false, arena = "random"}
local state = "menu"          -- menu | countdown | fight | after
local me, foe, brainA, brainB
local botRig, botRigA
local score = {0, 0}
local round = 0
local arenaIdx = 1
local locked = false
local V = Cfg.VIEW
local dot = Vector2.zero                 -- aim dot, viewport pixels
local yaw, pitch, camDist = 0, -0.12, V.dist
local function yawOf(v) return math.atan2(-v.X, -v.Z) end
local stateUntil = 0
local labelFrame, labelShown = 0, {phase = 0, zone = 0, tti = 1023}
local clipId = 0
local kit
local hud

_G.AkaDuel = {events = {}, rounds = {}}           -- for checks from Studio (read-only use)
local function log(text)
	if not text or text == "clash" then
		if text == "clash" then _G.AkaDuel.clashes = (_G.AkaDuel.clashes or 0) + 1 end
		return
	end
	table.insert(_G.AkaDuel.events, text)
	print("[duel] " .. text)
	if hud then hud:event(text) end
end

-- lighting per arena (attribute Look), matched by eye to the footage: overcast grey day, deep blue night
local LOOKS = {
	day = {clock = 14, bright = 2, amb = Color3.fromRGB(110, 112, 120), out = Color3.fromRGB(150, 152, 160),
		atm = Color3.fromRGB(205, 210, 220), decay = Color3.fromRGB(120, 128, 142), dens = 0.36, tint = Color3.new(1, 1, 1), sat = -0.15},
	night = {clock = 0, bright = 1.4, amb = Color3.fromRGB(60, 72, 130), out = Color3.fromRGB(90, 110, 190),
		atm = Color3.fromRGB(40, 58, 120), decay = Color3.fromRGB(20, 30, 80), dens = 0.42, tint = Color3.fromRGB(190, 205, 255), sat = -0.05},
	evening = {clock = 17.4, bright = 1.6, amb = Color3.fromRGB(120, 105, 110), out = Color3.fromRGB(160, 140, 150),
		atm = Color3.fromRGB(215, 190, 195), decay = Color3.fromRGB(130, 110, 125), dens = 0.34, tint = Color3.fromRGB(255, 236, 236), sat = -0.1},
}
local function applyLook(name)
	local L = LOOKS[name or "day"] or LOOKS.day
	Lighting.ClockTime, Lighting.Brightness = L.clock, L.bright
	Lighting.Ambient, Lighting.OutdoorAmbient = L.amb, L.out
	local atm = Lighting:FindFirstChildOfClass("Atmosphere")
	if atm then atm.Color, atm.Decay, atm.Density = L.atm, L.decay, L.dens end
	local cc = Lighting:FindFirstChildOfClass("ColorCorrectionEffect")
	if cc then cc.TintColor, cc.Saturation = L.tint, L.sat end
end

-- falling blossom petals round the camera (footage: pink flakes tumbling through the air)
local petals = {}
do
	local folder = Instance.new("Folder"); folder.Name = "DuelPetals"; folder.Parent = workspace
	for i = 1, 90 do
		local p = Instance.new("Part")
		p.Size = Vector3.new(0.5, 0.04, 0.5)
		p.Color = Color3.fromRGB(240, rng:NextInteger(165, 200), rng:NextInteger(190, 215))
		p.Anchored, p.CanCollide, p.CanQuery, p.CanTouch, p.CastShadow = true, false, false, false, false
		p.Material = Enum.Material.SmoothPlastic
		p.Parent = folder
		petals[i] = {part = p, pos = Vector3.zero, vel = Vector3.zero, spin = CFrame.identity, rot = CFrame.identity, ttl = 0}
	end
end
local function petalStep(dt)
	local c = cam.CFrame.Position
	for _, q in ipairs(petals) do
		q.ttl -= dt
		if q.ttl <= 0 or (q.pos - c).Magnitude > 45 then
			q.pos = c + Vector3.new(rng:NextNumber(-35, 35), rng:NextNumber(4, 22), rng:NextNumber(-35, 35))
			q.vel = Vector3.new(rng:NextNumber(1, 3), rng:NextNumber(-2.2, -1.2), rng:NextNumber(-1, 1))
			q.spin = CFrame.Angles(rng:NextNumber(-3, 3) * 0.02, rng:NextNumber(-3, 3) * 0.02, rng:NextNumber(-3, 3) * 0.02)
			q.rot = CFrame.Angles(rng:NextNumber(0, 6), rng:NextNumber(0, 6), 0)
			q.ttl = rng:NextNumber(6, 12)
		end
		q.pos += (q.vel + Vector3.new(math.sin(os.clock() * 1.3 + q.ttl) * 0.8, 0, 0)) * dt
		q.rot *= q.spin
		q.part.CFrame = CFrame.new(q.pos) * q.rot
	end
end
RunService.RenderStepped:Connect(petalStep)

-- rigs ----------------------------------------------------------------------
local WALK_ANIM = "rbxassetid://507777826"       -- Roblox's default R15 walk
local function newBotRig(name)
	local list = outfits:GetChildren()
	local rig = list[rng:NextInteger(1, #list)]:Clone()
	rig.Name = name
	local hum = rig:FindFirstChildOfClass("Humanoid")
	hum.AutoRotate = false
	hum.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.None
	rig.Parent = workspace
	local animator = hum:FindFirstChildOfClass("Animator") or Instance.new("Animator", hum)
	local anim = Instance.new("Animation"); anim.AnimationId = WALK_ANIM
	local ok, track = pcall(animator.LoadAnimation, animator, anim)
	rig:SetAttribute("HasWalk", ok)
	return rig, ok and track or nil
end

local function bladeKey(k) return k == "random" and Cfg.BLADE_ORDER[rng:NextInteger(1, #Cfg.BLADE_ORDER)] or k end

local function spawnCF(arena, which)
	local s = arena:FindFirstChild(which, true)
	local o = arena:FindFirstChild(which == "SpawnA" and "SpawnB" or "SpawnA", true)
	local p = s.Position + Vector3.new(0, s.Size.Y / 2 + 3.2, 0)
	local q = o.Position + Vector3.new(0, o.Size.Y / 2 + 3.2, 0)
	return CFrame.lookAt(p, Vector3.new(q.X, p.Y, q.Z))
end

-- death: the body falls backward over Cfg.ANIM.fall seconds (a cut can't stop it)
local function setDead(f, dead)
	f.root.Anchored = dead
	if dead then
		local goal = f.root.CFrame * CFrame.new(0, -2, 0) * CFrame.Angles(math.rad(-80), 0, 0)
		game:GetService("TweenService"):Create(f.root, TweenInfo.new(Cfg.ANIM.fall, Enum.EasingStyle.Quad,
			Enum.EasingDirection.In), {CFrame = goal}):Play()
	end
end

local tracks = {}
local function clearFighters()
	for _, f in ipairs({me, foe}) do if f then f:destroy() end end
	if botRig then botRig:Destroy() end
	if botRigA then botRigA:Destroy() end
	me, foe, brainA, brainB, botRig, botRigA = nil, nil, nil, nil, nil, nil
	tracks = {}
end

local function setupFighters()
	clearFighters()
	local char = player.Character or player.CharacterAdded:Wait()
	char:WaitForChild("HumanoidRootPart")
	char:WaitForChild("Humanoid")                       -- the body replicates part by part
	for _, n in ipairs({"RightUpperArm", "RightHand", "LeftUpperArm", "LeftHand", "UpperTorso", "LowerTorso", "Head"}) do
		char:WaitForChild(n)
	end
	if S.mode == "watch" then
		char.HumanoidRootPart.Anchored = true
		char:PivotTo(CFrame.new(0, 200, 0))
		local trackA
		botRigA, trackA = newBotRig("Bot A")
		me = Fighter.new(botRigA, bladeKey(S.myBlade), Cfg.BOT_NAMES[rng:NextInteger(1, #Cfg.BOT_NAMES)], swordFolder)
		tracks[me] = trackA
	else
		char.HumanoidRootPart.Anchored = false
		local hum = char.Humanoid
		hum.AutoRotate = false
		me = Fighter.new(char, bladeKey(S.myBlade), "You", swordFolder)
		me.isPlayer = true
		if not char:FindFirstChild("Animate") then          -- outfit bodies have no Animate script
			local animator = hum:FindFirstChildOfClass("Animator") or Instance.new("Animator", hum)
			local anim = Instance.new("Animation"); anim.AnimationId = WALK_ANIM
			local ok, tr = pcall(animator.LoadAnimation, animator, anim)
			if ok then tracks[me] = tr end
		end
	end
	local track
	botRig, track = newBotRig("Bot")
	local foeName
	repeat foeName = Cfg.BOT_NAMES[rng:NextInteger(1, #Cfg.BOT_NAMES)] until foeName ~= me.name
	foe = Fighter.new(botRig, bladeKey(S.botBlade), foeName, swordFolder)
	tracks[foe] = track
	brainB = Bot.new(foe, me, S.difficulty)
	if S.mode == "watch" then brainA = Bot.new(me, foe, S.difficulty) end
	hud:cueOn(botRig, foe.name, S.difficulty)
end

local function placeRound()
	local arena = arenas[arenaIdx]
	clipId = (clipId + 1) % 16383
	labelShown = {phase = 0, zone = 0, tti = 1023}
	if hud then hud:clearDeath() end
	for _, f in ipairs({me, foe}) do
		setDead(f, false)
		f:reset()
	end
	me.rig:PivotTo(spawnCF(arena, "SpawnA"))
	foe.rig:PivotTo(spawnCF(arena, "SpawnB"))
	for _, f in ipairs({me, foe}) do
		f.root.AssemblyLinearVelocity = Vector3.zero
		f.aim = f.root.CFrame.LookVector
		f.want = f.aim
		f.omega = Vector3.zero
		f:bow()                                            -- G: both bow before the round
	end
	yaw, pitch = yawOf(me.root.CFrame.LookVector), -0.12
	dot = cam.ViewportSize / 2 + Vector2.new(cam.ViewportSize.X * 0.06, 0)
	applyLook(arena:GetAttribute("Look"))
end

local function scoreText()
	local a = S.mode == "watch" and me and me.name or "You"
	return ("%s  %d - %d  %s   (first to %d)"):format(a, score[1], score[2], foe and foe.name or "", S.firstTo)
end
local streak, best = 0, 0

local function startMatch()
	if state ~= "menu" and state ~= "after" then return end
	hud:showMenu(false)
	if S.arena == "random" then arenaIdx = rng:NextInteger(1, #arenas)
	else
		for i, a in ipairs(arenas) do if a.Name == S.arena then arenaIdx = i end end
	end
	score = {0, 0}
	round = 0
	setupFighters()
	if S.record and not kit then kit = LabelKit.new("SynthCode") end
	if kit then if S.record then kit:black() else kit:hide() end end
	hud:setRecord(S.record)
	log(("match: %s (%s) vs %s (%s), %s, arena %s"):format(me.name, me.key, foe.name, foe.key, S.difficulty,
		arenas[arenaIdx].Name))
	state = "countdown"
	round = 1
	placeRound()
	stateUntil = os.clock() + Cfg.ROUND.countdown
end

local function openMenu()
	state = "menu"
	locked = false
	hud:showMenu(true)
end

hud = Hud.new(S, startMatch)
local names = {}
for _, a in ipairs(arenas) do table.insert(names, a.Name) end
hud:setArenas(names)
hud:update(nil, "Duel trainer  -  press G to start", "")

-- input -----------------------------------------------------------------------
-- the mouse moves the aim dot (cursor hidden and locked); the blade points at the dot
local lmbDown, lmbAt, lmbPos = false, 0, Vector2.zero
local frontView, tabHeld, uiHidden, calmShow, shake = false, false, false, 0, 0
local function playing() return me and me.isPlayer and state ~= "menu" end
pcall(function() game:GetService("StarterGui"):SetCoreGuiEnabled(Enum.CoreGuiType.PlayerList, false) end)   -- Tab = our board

local function nextArena()                               -- P: on to the next arena (the dojo's skip)
	if state == "menu" or not me then return end
	arenaIdx = arenaIdx % #arenas + 1
	log("arena: " .. arenas[arenaIdx].Name)
	state = "countdown"
	placeRound()
	stateUntil = os.clock() + Cfg.ROUND.countdown
end

local function boardLines()                              -- Tab: who is here and how it stands
	local n = #(_G.AkaDuel and _G.AkaDuel.rounds or {})
	return {
		("<b>%s</b>   round %d   %s"):format((arenas[arenaIdx].Name:gsub("^Arena%d+_", "")), round, S.difficulty),
		"",
		("%-12s %-14s %5s %7s %5s"):format("NAME", "BLADE", "WINS", "STREAK", "BEST"),
		("%-12s %-14s %5d %7d %5d"):format(me.name, me.key, score[1], streak, best),
		("%-12s %-14s %5d %7s %5s"):format(foe.name, foe.key, score[2], "-", "-"),
		"",
		("rounds this session: %d   first to %d"):format(n, S.firstTo),
	}
end

local function mouseAim()
	if not me or not me.isPlayer then return end
	-- the blade TIP goes to the dot (your 4 Dec recording: when a swing settles, the tip sits on the dot).
	-- The tip is one blade length from the grip (the sword hand, close in front of the chest), so aim at
	-- the point of the dot's line of sight at that distance; if the line passes too far away, aim at its
	-- closest point. The grip moves a little with the blade; it settles within a few frames.
	local ray = cam:ViewportPointToRay(dot.X, dot.Y)
	local sh = me:grip()
	local R = me.len
	local o, d = ray.Origin, ray.Direction.Unit
	local m = o - sh
	local b = m:Dot(d)
	local disc = b * b - (m:Dot(m) - R * R)
	local p
	if disc >= 0 then
		-- the far crossing is in front of you; in front view (L) the camera faces you, so the near one
		p = o + d * (frontView and (-b - math.sqrt(disc)) or (-b + math.sqrt(disc)))
	else
		p = o + d * math.max(0, -b)
	end
	local v = p - sh
	if v.Magnitude > 0.2 then me.want = v.Unit end
end

UIS.InputChanged:Connect(function(input)
	if not playing() then return end
	if input.UserInputType == Enum.UserInputType.MouseMovement then
		local v = cam.ViewportSize
		local d = Vector2.new(input.Delta.X, input.Delta.Y) * V.dotSens * (v.Y / 1440)
		dot = Vector2.new(math.clamp(dot.X + d.X, 0, v.X - 1), math.clamp(dot.Y + d.Y, 0, v.Y - 1))
	elseif input.UserInputType == Enum.UserInputType.MouseWheel then
		camDist = math.clamp(camDist - input.Position.Z * 1.2, V.distMin, V.distMax)
	end
end)

UIS.InputBegan:Connect(function(input, processed)
	if processed then return end
	local k = input.KeyCode
	if k == Enum.KeyCode.M then
		if state == "menu" then hud:showMenu(not hud.menu.Visible) else openMenu() end
		return
	elseif k == Enum.KeyCode.G then
		if state == "menu" or state == "after" then startMatch()   -- G bow starts a 1v1
		elseif me then me:bow() end
		return
	end
	if not playing() then return end
	if input.UserInputType == Enum.UserInputType.MouseButton1 then
		lmbDown, lmbAt, lmbPos = true, os.clock(), dot
	elseif input.UserInputType == Enum.UserInputType.MouseButton2 then
		locked = true                                       -- right click: lock on / cycle target (one bot)
	elseif k == Enum.KeyCode.E then me:grab()                         -- take hold of the hilt / let go / sheathe
	elseif k == Enum.KeyCode.X then
		if me.sheathed and locked and me:toggleSheathe(true) then calmShow = os.clock() + 0.9 end   -- "calm draw"
	elseif k == Enum.KeyCode.Z then me:toggleEquip()
	elseif k == Enum.KeyCode.K then me:hipSwap()
	elseif k == Enum.KeyCode.L then frontView = not frontView
	elseif k == Enum.KeyCode.Tab then tabHeld = true
	elseif k == Enum.KeyCode.P then nextArena()
	elseif k == Enum.KeyCode.H then uiHidden = not uiHidden; hud:setHidden(uiHidden)
	elseif k == Enum.KeyCode.LeftShift or k == Enum.KeyCode.RightShift then
		if state == "fight" then
			local hum = me.hum
			local dir = hum.MoveDirection.Magnitude > 0.1 and hum.MoveDirection or me.root.CFrame.LookVector
			me:dash(dir)
		end
	elseif k == Enum.KeyCode.F then if state == "fight" then log(Combat.kick(me, foe)) end
	elseif k == Enum.KeyCode.Q then locked = not locked
	elseif k == Enum.KeyCode.R then me:wipe()
	end
end)

UIS.InputEnded:Connect(function(input)
	if input.KeyCode == Enum.KeyCode.Tab then tabHeld = false end
	if input.UserInputType == Enum.UserInputType.MouseButton1 and lmbDown then
		lmbDown = false
		if me and me.isPlayer and me:armed() and os.clock() - lmbAt < 0.22
			and (dot - lmbPos).Magnitude < 40 then
			me:thrust()
		end
	end
end)

-- camera close behind you; it turns only when the dot is near the screen edge (or toward the
-- locked target); your own body is see-through
local function playerCamera(dt)
	local v = cam.ViewportSize
	local ox = (dot.X - v.X / 2) / (v.X / 2)
	local oy = (dot.Y - v.Y / 2) / (v.Y / 2)
	local function push(o) return math.abs(o) > V.edge and math.sign(o) * (math.abs(o) - V.edge) / (1 - V.edge) or 0 end
	if locked and foe then
		local want = yawOf(foe.root.Position - me.root.Position)
		local d = (want - yaw + math.pi) % (2 * math.pi) - math.pi
		yaw += math.clamp(d, -V.lockTurn * dt, V.lockTurn * dt)
	else
		yaw -= push(ox) * V.turnYaw * dt
	end
	pitch = math.clamp(pitch - push(oy) * V.turnPitch * dt, V.pitchMin, V.pitchMax)
	cam.CameraType = Enum.CameraType.Scriptable
	local focus = me.root.Position + Vector3.new(0, V.height, 0)
	local cy = frontView and yaw + math.pi or yaw          -- L: front view looks back at you
	cam.CFrame = CFrame.new(focus) * CFrame.Angles(0, cy, 0) * CFrame.Angles(pitch, 0, 0) * CFrame.new(0, 0, camDist)
	if shake > 0 then                                    -- a cut that landed (either way) shakes the view a little
		cam.CFrame *= CFrame.Angles((math.random() - 0.5) * shake * 0.05, (math.random() - 0.5) * shake * 0.05, 0)
		shake = math.max(0, shake - dt * 4)
	end
	for _, p in ipairs(me.ghost or me.body) do p.LocalTransparencyModifier = V.ghost end
end

local function watchJumps(f)
	f.hum.StateChanged:Connect(function(_, new)
		if new == Enum.HumanoidStateType.Jumping then f:addPoise(Cfg.POISE.jump) end   -- NOTES: jumping fills poise
	end)
end

-- movement --------------------------------------------------------------------
local function face(f, target)
	local p = f.root.Position
	local flat = Vector3.new(target.X, p.Y, target.Z)
	if (flat - p).Magnitude > 0.05 then f.root.CFrame = CFrame.lookAt(p, flat) end
end

local function moveFighter(f, dir, allowed)
	local now = os.clock()
	local hum = f.hum
	local speed = Cfg.WALK * f.cfg.walk * (f:staggered() and Cfg.STAGGER.walkMul or 1)
	if not allowed or f:busy() then speed = 0 end
	hum.WalkSpeed = speed
	hum.JumpHeight = (f:staggered() or not allowed or f:busy()) and 0 or 7.2        -- NOTES: no jump in stagger
	if dir then hum:Move(dir, false) end
	if now < f.dashUntil then
		local v = f.root.AssemblyLinearVelocity
		f.root.AssemblyLinearVelocity = Vector3.new(f.dashDir.X * Cfg.DASH.speed, v.Y, f.dashDir.Z * Cfg.DASH.speed)
	elseif f.pushUntil and now < f.pushUntil then
		local v = f.root.AssemblyLinearVelocity
		f.root.AssemblyLinearVelocity = Vector3.new(f.pushVel.X, v.Y, f.pushVel.Z)
	end
	local tr = tracks[f]
	if tr then
		local sp = Vector3.new(f.root.AssemblyLinearVelocity.X, 0, f.root.AssemblyLinearVelocity.Z).Magnitude
		if sp > 1 and not tr.IsPlaying then tr:Play(0.15) elseif sp <= 1 and tr.IsPlaying then tr:Stop(0.2) end
		if tr.IsPlaying then tr:AdjustSpeed(math.clamp(sp / 12, 0.4, 1.6)) end
	end
end

local function applyActs(f, act)
	if act.sheathe then f:toggleSheathe(false) end
	if act.dash then f:dash(act.dash) end
	if act.kick then log(Combat.kick(f, f == me and foe or me)) end
end

-- frame -----------------------------------------------------------------------
local jumpHooked = {}
RunService:BindToRenderStep("Duel", Enum.RenderPriority.Camera.Value + 1, function(dt)
	dt = math.min(dt, 1 / 20)
	if state == "menu" or not me or not foe then
		if kit and S.record then kit:black() end
		UIS.MouseBehavior = Enum.MouseBehavior.Default
		UIS.MouseIconEnabled = true
		hud:dot(nil)
		return
	end
	if not jumpHooked[me.hum] then jumpHooked[me.hum] = true; watchJumps(me) end
	if not jumpHooked[foe.hum] then jumpHooked[foe.hum] = true; watchJumps(foe) end
	local now = os.clock()
	local fighting = state == "fight"

	-- steering
	if me.isPlayer then
		mouseAim()
		if lmbDown and me.sheathed and locked and me.cfg.drawCut and now - lmbAt < 0.35      -- lock on to draw
			and (dot - lmbPos).Magnitude > Cfg.DRAW_CUT.minSwipe * (cam.ViewportSize.Y / 1440) then
			lmbDown = false
			me:drawCut(me.want)
		end
	end
	local moveB, actB = brainB:update(dt)
	local moveA, actA = Vector3.zero, {}
	if brainA then moveA, actA = brainA:update(dt) end
	if fighting then
		applyActs(foe, actB)
		if brainA then applyActs(me, actA) end
	end

	-- facing and movement
	if me.isPlayer then
		local look = CFrame.Angles(0, yaw, 0).LookVector          -- the body faces where the camera looks
		face(me, me.root.Position + look * 10)
		moveFighter(me, nil, state ~= "countdown")
	else
		face(me, foe.root.Position)
		moveFighter(me, moveA, fighting)
	end
	face(foe, me.root.Position)
	moveFighter(foe, moveB, fighting)

	-- blades, then what they hit
	me:step(dt); foe:step(dt)
	if fighting then
		local dbg = workspace:GetAttribute("DuelDebug")
		for _, pair in ipairs({{me, foe}, {foe, me}}) do
			local ev, kind = Combat.cuts(pair[1], pair[2])
			if ev and me.isPlayer then shake = kind == "slash" and 1 or 0.5 end
			if ev and dbg then
				local a = (pair[1] == foe and brainB.attack) or (pair[1] == me and brainA and brainA.attack)
				ev ..= (" [%s %.0f st/s%s]"):format(kind, pair[1].tipSpeed, a and (" t=%.2f"):format(now - a.t0) or " guard")
			end
			log(ev)
		end
		local cl = Combat.clash(me, foe)
		if cl == "clash" and dbg then print(("[duel] clash %.0f / %.0f"):format(me.tipSpeed, foe.tipSpeed)) end
		log(cl)
		if dbg and now >= (_G.AkaDuel.dbgAt or 0) then
			_G.AkaDuel.dbgAt = now + 2
			local d = (me.root.Position - foe.root.Position).Magnitude
			print(("[duel] dist %.1f  bot attack %s  bot tip %.0f  my poise %.0f bot poise %.0f"):format(d,
				tostring(brainB.attack ~= nil), foe.tipSpeed, me.poise, foe.poise))
		end
		me:tick(dt); foe:tick(dt)
	end
	for _, f in ipairs({me, foe}) do
		if f.events then
			for _, e in ipairs(f.events) do log(e) end
			f.events = nil
		end
	end

	-- rounds
	if state == "countdown" then
		local left = math.ceil(stateUntil - now)
		hud:update(me, scoreText(), left > 0 and tostring(left) or "Fight!")
		if now >= stateUntil then state = "fight"; hud:update(nil, nil, "") end
	elseif state == "fight" and (me.dead or foe.dead) then
		local winner = me.dead and (foe.dead and 0 or 2) or 1
		if winner > 0 then score[winner] += 1 end
		local prevStreak = streak
		streak = winner == 1 and streak + 1 or 0
		best = math.max(best, streak)
		hud:streak(streak, best)
		local loser = me.dead and me or foe
		setDead(loser, true)
		if me.dead and me.isPlayer then                 -- footage: grey screen, KILLED BY, YOU a : b THEM
			hud:death(foe.dead and "both fell" or foe.name, score[1], score[2])
		end
		if winner == 1 and streak >= 3 then log(("You are on a %d streak"):format(streak)) end
		if winner == 2 and prevStreak >= 3 then log(("%s ended your %d streak"):format(foe.name, prevStreak)) end
		if me.dead and foe.dead then setDead(me, true) end
		table.insert(_G.AkaDuel.rounds, {winner = winner, kind = loser.deathKind, blood = loser.blood,
			meBlade = me.key, foeBlade = foe.key})
		local msg = (loser == me and me.isPlayer) and ("You " .. (loser.deathKind == "bled out" and "bled out" or "were killed"))
			or (loser.name .. (loser.deathKind == "bled out" and " bled out" or " was killed"))
		hud:update(nil, scoreText(), msg)
		state = "after"
		stateUntil = now + Cfg.ROUND.after
	elseif state == "after" and now >= stateUntil then
		if score[1] >= S.firstTo or score[2] >= S.firstTo then
			local won = score[1] > score[2]
			local wname = won and me.name or foe.name
			log(("match over: %s wins %d - %d"):format(wname == "You" and "you" or wname, score[1], score[2]))
			hud:update(nil, scoreText(), wname == "You" and "You win" or (wname .. " wins"))
			openMenu()
		else
			round += 1
			state = "countdown"
			placeRound()
			stateUntil = now + Cfg.ROUND.countdown
			if kit and S.record then kit:black() end
		end
	end
	hud:update(me.isPlayer and me or nil, nil, nil)
	hud:board(tabHeld and boardLines() or nil)
	-- the game's prompts (your 4 Dec recording): over the bar, and at the top where the target's name goes
	local ctx, top
	if me.isPlayer and not me.dead then
		if now < calmShow then ctx = "calm draw"
		elseif me.unequipped then ctx = "Z  take out your sword"
		elseif me.sheathed and not locked then ctx = "Q  lock on to draw"; top = "Lock-on: looking for an opponent"
		elseif me.sheathed and not me.holding then ctx = "E  take hold of the sword"
		elseif me.sheathed then ctx = me.cfg.drawCut and "draw across - hold left click, swipe  ·  X calm draw" or "X calm draw"
		elseif not locked then top = "Q  lock on" end
	end
	hud:foe((locked or not me.isPlayer) and foe or nil, top)
	hud:context(ctx)
	hud:cue(brainB.cue, S.cue)

	-- camera: lock-on (you) or over Bot A's shoulder (watch)
	if not me.isPlayer then
		cam.CameraType = Enum.CameraType.Scriptable
		if workspace:GetAttribute("DuelWatchCam") == "side" then        -- side view of both fighters
			local a, b = me.root.Position, foe.root.Position
			local d = Vector3.new(b.X - a.X, 0, b.Z - a.Z)
			local side = d.Magnitude > 0.1 and Vector3.new(-d.Z, 0, d.X).Unit or Vector3.xAxis
			local mid = (a + b) / 2
			cam.CFrame = CFrame.lookAt(mid + side * (13 + d.Magnitude * 0.8) + Vector3.new(0, 1.2, 0), mid + Vector3.new(0, -0.3, 0))
		else
			local eye = (me.root.CFrame * CFrame.new(1.2, 3, 9)).Position
			cam.CFrame = CFrame.lookAt(eye, foe.rig.UpperTorso.Position)
		end
	else
		playerCamera(dt)
	end
	UIS.MouseBehavior = me.isPlayer and Enum.MouseBehavior.LockCenter or Enum.MouseBehavior.Default
	UIS.MouseIconEnabled = not me.isPlayer
	hud:dot(me.isPlayer and dot or nil, V)

	-- labels (record): the bot is 'opp', you are 'me'; phase / tti delayed one frame (IK solves later)
	-- clip id = a running round counter (never the test-pattern id 16383), frame = 20-bit counter
	if kit and S.record then
		if workspace:GetAttribute("SynthTestPattern") then
			kit:testPattern()                                -- synth_capture --locate works in Duel mode too
		elseif state == "fight" or state == "countdown" then
			labelFrame = (labelFrame + 1) % 1048576
			local L = labelShown
			kit:draw({frame = labelFrame, clip = clipId, zone = L.phase == 0 and 0 or L.zone,
				phase = L.phase, tti_ms = L.tti, arena = (arenaIdx - 1) % 8,
				opp = kit:fighterLabel(foe), me = kit:fighterLabel(me)})
			labelShown = brainB.label
		else
			kit:black()
		end
	end
end)

-- test hook: workspace attribute DuelAuto = "watch" / "you" starts a match without the menu
-- (optional DuelFirstTo, DuelMyBlade, DuelBotBlade = DuelConfig blade keys or "random", DuelRecord,
-- DuelArena = arena name, DuelDifficulty, DuelDebug = print hit speeds and distances,
-- DuelWatchCam = "side": watch mode films both fighters from the side)
local auto = workspace:GetAttribute("DuelAuto")
if auto == "watch" or auto == "you" then
	S.mode = auto
	S.firstTo = workspace:GetAttribute("DuelFirstTo") or S.firstTo
	S.myBlade = workspace:GetAttribute("DuelMyBlade") or S.myBlade
	S.botBlade = workspace:GetAttribute("DuelBotBlade") or S.botBlade
	S.record = workspace:GetAttribute("DuelRecord") == true
	S.arena = workspace:GetAttribute("DuelArena") or S.arena
	S.difficulty = workspace:GetAttribute("DuelDifficulty") or S.difficulty
	task.defer(startMatch)
end
