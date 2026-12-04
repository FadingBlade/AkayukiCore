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

local function setDead(f, dead)
	f.root.Anchored = dead
	if dead then
		f.rig:PivotTo(f.root.CFrame * CFrame.new(0, -2, 0) * CFrame.Angles(math.rad(-80), 0, 0))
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
		me = Fighter.new(botRigA, bladeKey(S.myBlade), "Bot A", swordFolder)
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
	foe = Fighter.new(botRig, bladeKey(S.botBlade), S.mode == "watch" and "Bot B" or "Bot", swordFolder)
	tracks[foe] = track
	brainB = Bot.new(foe, me, S.difficulty)
	if S.mode == "watch" then brainA = Bot.new(me, foe, S.difficulty) end
	hud:cueOn(botRig)
end

local function placeRound()
	local arena = arenas[arenaIdx]
	clipId = (clipId + 1) % 16383
	labelShown = {phase = 0, zone = 0, tti = 1023}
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
	end
	if arena:GetAttribute("ClockTime") then Lighting.ClockTime = arena:GetAttribute("ClockTime") end
end

local function scoreText()
	local a = S.mode == "watch" and "BOT A" or "YOU"
	local b = S.mode == "watch" and "BOT B" or "BOT"
	return ("%s  %d  -  %d  %s     first to %d  -  round %d"):format(a, score[1], score[2], b, S.firstTo, round)
end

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
local lmbDown, lmbAt, lmbPos = false, 0, Vector2.zero
local function mouseAim()
	if not me or not me.isPlayer then return end
	local loc = UIS:GetMouseLocation()
	local ray = cam:ViewportPointToRay(loc.X, loc.Y)
	local root = me.root.CFrame
	local sh = me:shoulder()
	local n = root.LookVector
	local p0 = sh + n * 3
	local den = ray.Direction:Dot(n)
	if math.abs(den) < 1e-4 then return end
	local t = (p0 - ray.Origin):Dot(n) / den
	if t <= 0 then return end
	local hit = ray.Origin + ray.Direction * t
	local d = hit - sh
	if d.Magnitude > 0.2 then me.want = d.Unit end
end

UIS.InputBegan:Connect(function(input, processed)
	if processed then return end
	local k = input.KeyCode
	if k == Enum.KeyCode.M then
		if state == "menu" then hud:showMenu(not hud.menu.Visible) else openMenu() end
		return
	elseif k == Enum.KeyCode.G then
		startMatch()
		return
	end
	if not me or not me.isPlayer or state == "menu" then return end
	if input.UserInputType == Enum.UserInputType.MouseButton1 then
		lmbDown, lmbAt, lmbPos = true, os.clock(), UIS:GetMouseLocation()
	elseif k == Enum.KeyCode.E then me:toggleSheathe(false)
	elseif k == Enum.KeyCode.X then if me.sheathed then me:toggleSheathe(true) end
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
	if input.UserInputType == Enum.UserInputType.MouseButton1 and lmbDown then
		lmbDown = false
		if me and me.isPlayer and not me.sheathed and os.clock() - lmbAt < 0.22
			and (UIS:GetMouseLocation() - lmbPos).Magnitude < 40 then
			me:thrust()
		end
	end
end)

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
		return
	end
	if not jumpHooked[me.hum] then jumpHooked[me.hum] = true; watchJumps(me) end
	if not jumpHooked[foe.hum] then jumpHooked[foe.hum] = true; watchJumps(foe) end
	local now = os.clock()
	local fighting = state == "fight"

	-- steering
	if me.isPlayer then
		mouseAim()
		if lmbDown and me.sheathed and me.cfg.drawCut and now - lmbAt < 0.35
			and (UIS:GetMouseLocation() - lmbPos).Magnitude > Cfg.DRAW_CUT.minSwipe then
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
		if locked or not fighting then face(me, foe.root.Position)
		else
			local look = cam.CFrame.LookVector
			face(me, me.root.Position + Vector3.new(look.X, 0, look.Z) * 10)
		end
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
		local loser = me.dead and me or foe
		setDead(loser, true)
		if me.dead and foe.dead then setDead(me, true) end
		table.insert(_G.AkaDuel.rounds, {winner = winner, kind = loser.deathKind, blood = loser.blood,
			meBlade = me.key, foeBlade = foe.key})
		local msg = (loser == me and me.isPlayer) and ("You " .. (loser.deathKind == "bled out" and "bled out" or "were killed outright"))
			or (loser.name .. (loser.deathKind == "bled out" and " bled out" or " was killed outright"))
		hud:update(nil, scoreText(), msg)
		state = "after"
		stateUntil = now + Cfg.ROUND.after
	elseif state == "after" and now >= stateUntil then
		if score[1] >= S.firstTo or score[2] >= S.firstTo then
			local won = score[1] > score[2]
			log(("match over: %s %d - %d"):format(S.mode == "watch" and (won and "Bot A wins" or "Bot B wins")
				or (won and "you win" or "the bot wins"), score[1], score[2]))
			hud:update(nil, scoreText(), S.mode == "watch" and "Match over" or (won and "You win" or "The bot wins"))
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
	hud:cue(brainB.cue, S.cue)

	-- camera: lock-on (you) or over Bot A's shoulder (watch)
	if not me.isPlayer then
		cam.CameraType = Enum.CameraType.Scriptable
		local eye = (me.root.CFrame * CFrame.new(1.2, 3, 9)).Position
		cam.CFrame = CFrame.lookAt(eye, foe.rig.UpperTorso.Position)
	elseif locked then
		cam.CameraType = Enum.CameraType.Scriptable
		local to = (foe.root.Position - me.root.Position)
		local flat = Vector3.new(to.X, 0, to.Z)
		flat = flat.Magnitude > 0.1 and flat.Unit or me.root.CFrame.LookVector
		local eye = me.root.Position - flat * 9 + Vector3.new(0, 4, 0) + flat:Cross(Vector3.yAxis) * -1.5
		cam.CFrame = CFrame.lookAt(eye, (me.root.Position + foe.root.Position) / 2 + Vector3.new(0, 1.5, 0))
	elseif cam.CameraType == Enum.CameraType.Scriptable then
		cam.CameraType = Enum.CameraType.Custom
	end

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
-- DuelDebug = print hit speeds and distances)
local auto = workspace:GetAttribute("DuelAuto")
if auto == "watch" or auto == "you" then
	S.mode = auto
	S.firstTo = workspace:GetAttribute("DuelFirstTo") or S.firstTo
	S.myBlade = workspace:GetAttribute("DuelMyBlade") or S.myBlade
	S.botBlade = workspace:GetAttribute("DuelBotBlade") or S.botBlade
	S.record = workspace:GetAttribute("DuelRecord") == true
	task.defer(startMatch)
end
