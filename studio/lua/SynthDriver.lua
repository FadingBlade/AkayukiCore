-- StarterPlayerScripts/SynthDriver (LocalScript). Design 13.3, reviewed and extended for Prompt 9.
-- Runs in Play mode. Each clip: an arena, two outfits, a blade type for each fighter (all 6 types),
-- a distance, lighting and a camera over your shoulder, then one swing: idle, pull-back, arc into a
-- zone of your fighter. Every frame the exact labels are drawn as the v2 barcode (SynthCode).
--
-- Needs in ReplicatedStorage: SynthCode, SwingLibrary (ModuleScripts), Blades (BladeBuilder),
-- Outfits (OutfitBuilder fills it at Play); in Workspace: Arenas (each child has SpawnA, SpawnB),
-- optionally Weather (ParticleEmitters). Players.CharacterAutoLoads and Workspace.StreamingEnabled off.
--
-- Workspace attributes (set them in the Properties panel, they are read every frame):
--   SynthTestPattern (bool)  draw the fixed known label instead (13.7 round trip; synth_capture --locate)
--   SynthPaused (bool)       freeze the current frame
--   SynthSeed (number)       rng seed, read at start (default 1)
--   SynthCodeCorner (string) "BL" (default) or "TL": where the barcode sits. TL is under the
--                            Roblox top-bar buttons in Play mode, so BL is the default.
--
-- Review of the design version (2 Dec 2026), what changed and why:
--  1. Barcode v2: 12-bit coordinates (11 bits clipped x at 2047, your screen is 2560 wide), blade type
--     per fighter, clip and arena ids, a format version; 2-bit visibility (2 visible / 1 hidden / 0 off).
--  2. Outfits are made by the server at Play: the design read the folder at once and could pick from
--     an empty list. Now waits for Outfits.Ready.
--  3. IKControl.SmoothTime defaults to 0.05 s, which made the hand trail the planned swing by ~3 frames
--     at 60 fps; set to 0 so the labelled timings are the rendered ones.
--  4. IK targets are set in this render step but solved after it, so the hand pose seen in frame N
--     follows the target of frame N-1. Keypoints are read from the parts (what is rendered), and the
--     phase / tti labels are delayed by one frame to match.
--  5. Fighters stood with the root part at the spawn part's centre (legs in the ground): now lifted by
--     the hip height above the spawn's top surface.
--  6. My guard target was relative to the hand itself, so it crept forward every frame until the arm
--     was straight; now a fixed point in front of my root part.
--  7. The blade pointed from the hand to the IK target, which collapses when the hand reaches the
--     target (blade flipped to the fallback). Now it points along shoulder -> hand, and the arc aims the
--     hand so that the TIP, not the hand, reaches the zone at tti 0.
--  8. Visibility: a keypoint hidden by the fighter's own body counted as visible (any hit on the own
--     rig passed). Now visible only if the ray reaches the keypoint's own part (or, for the head, its
--     hair/hat), or ends within 0.35 studs of the point.
--  9. Two-handed blades get a left-hand IK onto the grip; Dual blades a second katana in the left hand
--     (labels: the right-hand blade only, like your labelling guide); Tanto has the outline on.
-- 10. workspace.Weather missing no longer errors; the player character is never in frame.
-- 11. Boxes left the blade in; your labelling guide boxes the whole body + head, NOT the blade.
-- 12. On the frame a new clip is spawned the scene changed but the old barcode stayed up, so a capture
--     that missed the real frame could pair the new picture with the old labels. That frame now shows
--     an all-black barcode (fails the CRC; synth_capture counts it as a clip switch, not an error), and the new fighters' IK targets are set before their
--     first render (the first frame had the arm reaching for the world origin).
-- 13. The last arc frame (tti 0, contact) was never drawn; it is now.
-- 14. Weather emitter parts are excluded from the visibility rays.
-- 15. (found in Studio, 2 Dec) New places have Workspace.StreamingEnabled on: the client never got the
--     far-away arena parts and newClip failed on SpawnA. Streaming must be off in this place; the
--     driver now says so instead of failing somewhere else.
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Lighting = game:GetService("Lighting")
local StarterGui = game:GetService("StarterGui")
local RS = game:GetService("ReplicatedStorage")

local FPS = 60                    -- swing lengths are in frames at 60 fps; the label time base
local SEED = workspace:GetAttribute("SynthSeed") or 1
local rng = Random.new(SEED)
local cam = workspace.CurrentCamera
local Code = require(RS:WaitForChild("SynthCode"))
local swings = require(RS:WaitForChild("SwingLibrary"))
local blades = RS:WaitForChild("Blades")
local outfits = RS:WaitForChild("Outfits", 60)
assert(outfits, "ReplicatedStorage.Outfits never appeared: is OutfitBuilder in ServerScriptService?")
while not outfits:GetAttribute("Ready") do task.wait(0.1) end
assert(#outfits:GetChildren() > 0, "Outfits is empty: see the OutfitBuilder warnings in Output")
assert(not workspace.StreamingEnabled, "turn Workspace.StreamingEnabled off for this place (review 15)")
local arenas = workspace:WaitForChild("Arenas"):GetChildren()
table.sort(arenas, function(a, b) return a.Name < b.Name end)
assert(#arenas > 0 and #arenas <= 8, "need 1-8 arenas in Workspace.Arenas (arena id is 3 bits)")

local BLADE_MODEL = {[0] = "Katana", "KatanaDual", "KatanaIai", "Tachi", "TachiOneHand", "Tanto"}
local ZONES = {head = 1, torso = 2, left_arm = 3, right_arm = 4, legs = 5}
local ZONE_PART = {head = "Head", torso = "UpperTorso", left_arm = "LeftUpperArm",
	right_arm = "RightUpperArm", legs = "LeftUpperLeg"}
local ZONE_LIST = {"head", "torso", "left_arm", "right_arm", "legs"}
local KP_PART = {head = "Head", chest = "UpperTorso", hips = "LowerTorso",
	left_hand = "LeftHand", right_hand = "RightHand"}

pcall(StarterGui.SetCoreGuiEnabled, StarterGui, Enum.CoreGuiType.All, false)

-- label barcode -------------------------------------------------------------
local SQ, COLS, ROWS = Code.SQ, Code.COLS, Code.ROWS
local gui = Instance.new("ScreenGui")
gui.Name = "SynthCode"
gui.IgnoreGuiInset, gui.ResetOnSpawn, gui.DisplayOrder = true, false, 1000
pcall(function() gui.ScreenInsets = Enum.ScreenInsets.None end)
gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
local holder = Instance.new("Frame")
holder.BorderSizePixel, holder.BackgroundTransparency = 0, 1
holder.Size = UDim2.fromOffset(COLS * SQ, ROWS * SQ)
holder.Parent = gui
local squares = {}
for i = 0, COLS * ROWS - 1 do
	local f = Instance.new("Frame")
	f.BorderSizePixel, f.Size = 0, UDim2.fromOffset(SQ, SQ)
	f.Position = UDim2.fromOffset((i % COLS) * SQ, math.floor(i / COLS) * SQ)
	f.Parent = holder
	squares[i + 1] = f
end

local function codeOrigin()           -- top-left pixel of the barcode inside the viewport
	local v = cam.ViewportSize
	if workspace:GetAttribute("SynthCodeCorner") == "TL" then return 0, 0 end
	return 0, math.floor(v.Y) - ROWS * SQ
end

local function drawCode(lbl)
	local cx, cy = codeOrigin()
	holder.Position = UDim2.fromOffset(cx, cy)
	holder.Visible = true
	local colors = Code.colors(Code.encode(lbl))
	for i = 1, #squares do squares[i].BackgroundColor3 = colors[i] end
end

-- projection ----------------------------------------------------------------
local rayParams = RaycastParams.new()
rayParams.FilterType = Enum.RaycastFilterType.Exclude
if workspace:FindFirstChild("Weather") then rayParams.FilterDescendantsInstances = {workspace.Weather} end  -- review 14
local CORNERS = {}
for _, x in ipairs({-1, 1}) do for _, y in ipairs({-1, 1}) do for _, z in ipairs({-1, 1}) do
	table.insert(CORNERS, Vector3.new(x, y, z)) end end end

local function isOwnHeadwear(inst, rig)
	local acc = inst:FindFirstAncestorOfClass("Accessory")
	return acc ~= nil and acc:IsDescendantOf(rig)
end

-- screen x, y and vis (2 visible, 1 on screen but hidden, 0 off screen)
local function project(worldPos, part, rig, isHead)
	local p, onScreen = cam:WorldToViewportPoint(worldPos)
	local v = cam.ViewportSize
	if not onScreen or p.Z <= 0 or p.X < 0 or p.Y < 0 or p.X >= v.X or p.Y >= v.Y then return 0, 0, 0 end
	local origin = cam.CFrame.Position
	local hit = workspace:Raycast(origin, worldPos - origin, rayParams)
	local visible = hit == nil
		or (part ~= nil and hit.Instance == part)
		or (isHead and isOwnHeadwear(hit.Instance, rig))
		or (hit.Position - worldPos).Magnitude < 0.35
	return p.X, p.Y, visible and 2 or 1
end

local function box(f)                 -- whole body + head (accessories too), not the blade: review 11
	local x1, y1, x2, y2 = math.huge, math.huge, -math.huge, -math.huge
	for _, part in ipairs(f.rig:GetDescendants()) do
		if part:IsA("BasePart") and part.Transparency < 1 and not part:IsDescendantOf(f.sword)
			and not (f.sword2 and part:IsDescendantOf(f.sword2)) then
			for _, c in ipairs(CORNERS) do
				local p = cam:WorldToViewportPoint(part.CFrame:PointToWorldSpace(part.Size / 2 * c))
				if p.Z > 0 then
					x1, y1 = math.min(x1, p.X), math.min(y1, p.Y)
					x2, y2 = math.max(x2, p.X), math.max(y2, p.Y)
				end
			end
		end
	end
	if x1 == math.huge then return 0, 0, 0, 0 end
	local v = cam.ViewportSize
	return math.clamp(x1, 0, v.X), math.clamp(y1, 0, v.Y), math.clamp(x2, 0, v.X), math.clamp(y2, 0, v.Y)
end

-- fighters ------------------------------------------------------------------
local function ikTo(rig, root, effector, target)
	local ik = Instance.new("IKControl")
	ik.Type, ik.ChainRoot, ik.EndEffector, ik.Target = Enum.IKControlType.Position, root, effector, target
	ik.SmoothTime = 0                 -- review 3
	ik.Parent = rig.Humanoid
	return ik
end

local function spawnFighter(cf, bladeId)
	local list = outfits:GetChildren()
	local rig = list[rng:NextInteger(1, #list)]:Clone()
	local hum = rig:FindFirstChildOfClass("Humanoid")
	if not hum:FindFirstChildOfClass("Animator") then Instance.new("Animator").Parent = hum end
	rig.HumanoidRootPart.Anchored = true
	local lift = hum.HipHeight + rig.HumanoidRootPart.Size.Y / 2          -- review 5
	rig:PivotTo(cf + Vector3.new(0, lift, 0))
	rig.Parent = workspace
	local proto = blades[BLADE_MODEL[bladeId]]
	local sword = proto:Clone(); sword.Parent = rig
	local target = Instance.new("Attachment"); target.Parent = workspace.Terrain
	ikTo(rig, rig.RightUpperArm, rig.RightHand, target)
	local f = {rig = rig, sword = sword, target = target, blade = bladeId,
		len = proto:GetAttribute("Length") or 3}
	if proto:GetAttribute("Dual") then                                    -- review 9
		f.sword2 = proto:Clone(); f.sword2.Parent = rig
		f.target2 = Instance.new("Attachment"); f.target2.Parent = workspace.Terrain
		ikTo(rig, rig.LeftUpperArm, rig.LeftHand, f.target2)
	elseif proto:GetAttribute("TwoHanded") then
		ikTo(rig, rig.LeftUpperArm, rig.LeftHand, sword.Handle.LeftGrip)
	end
	return f
end

local function destroyFighter(f)
	f.rig:Destroy(); f.target:Destroy()
	if f.target2 then f.target2:Destroy() end
end

local function placeSword(f)          -- review 7: the blade continues the shoulder -> hand line
	local root = f.rig.HumanoidRootPart.CFrame
	local function put(sword, hand, shoulder)
		local dir = hand.Position - shoulder.Position
		dir = (dir.Magnitude > 0.2 and dir.Unit or root.LookVector) * 0.75 + root.LookVector * 0.25 + Vector3.new(0, 0.15, 0)
		sword:PivotTo(CFrame.lookAt(hand.Position, hand.Position + dir.Unit))
	end
	put(f.sword, f.rig.RightHand, f.rig.RightUpperArm)
	if f.sword2 then put(f.sword2, f.rig.LeftHand, f.rig.LeftUpperArm) end
end

local function guard(f)               -- review 6: fixed guard points in front of the root part
	local root = f.rig.HumanoidRootPart.CFrame
	f.target.WorldPosition = (root * CFrame.new(0.5, 0.2, -1.6)).Position
	if f.target2 then f.target2.WorldPosition = (root * CFrame.new(-0.6, 0.1, -1.5)).Position end
end

-- swings --------------------------------------------------------------------
local function pickSwing(bladeId)
	local name = Code.BLADES[bladeId + 1]
	local ok = {}
	for _, s in ipairs(swings) do
		if s.blade == nil or s.blade == name then table.insert(ok, s) end
	end
	if #ok == 0 then ok = swings end
	return ok[rng:NextInteger(1, #ok)]
end

local function planSwing(opp, me)
	local sw = pickSwing(opp.blade)
	local zone = ZONE_LIST[rng:NextInteger(1, #ZONE_LIST)]
	local root = opp.rig.HumanoidRootPart.CFrame
	local Z = me.rig[ZONE_PART[zone]].Position
	local shoulder = opp.rig.RightUpperArm.Position
	local S = shoulder + root.LookVector * 1.5
	local P = S + (S - Z).Unit * 1.5 + root.RightVector * sw.side * 2 + Vector3.new(0, sw.lift, 0)
	-- review 7: aim the hand so that the tip reaches Z (as far as the arm reaches)
	local toZ = Z - shoulder
	local H = shoulder + toZ.Unit * math.max(0.8, toZ.Magnitude - opp.len - 0.3)
	local C = (P + H) / 2 + root.RightVector * sw.bulge * 3
	return {zone = zone, S = S, P = P, C = C, Z = H, f = 0,
		n0 = math.floor(rng:NextNumber(0.2, 0.6) * FPS),
		n1 = math.max(2, math.floor(sw.pull_ms / 1000 * FPS + 0.5)),
		n2 = math.max(2, math.floor(sw.arc_ms / 1000 * FPS + 0.5))}
end

local function swingStep(s, opp)      -- sets the IK target; returns phase (0 idle, 1 pull-back, 2 arc), ms to contact
	s.f += 1
	local f = s.f
	if f <= s.n0 then
		opp.target.WorldPosition = s.S + Vector3.new(math.sin(f * 0.2) * 0.2, 0, 0)
		return 0, 1023
	end
	f -= s.n0
	if f <= s.n1 then
		local a = f / s.n1; a = a * a * (3 - 2 * a)
		opp.target.WorldPosition = s.S:Lerp(s.P, a)
		return 1, ((s.n1 - f) + s.n2) / FPS * 1000
	end
	f -= s.n1
	if f <= s.n2 then
		local a = f / s.n2
		opp.target.WorldPosition = (1 - a) ^ 2 * s.P + 2 * (1 - a) * a * s.C + a ^ 2 * s.Z
		return 2, (s.n2 - f) / FPS * 1000
	end
	return nil
end

-- world randomisation -------------------------------------------------------
local TINTS = {Color3.fromRGB(255, 190, 220), Color3.fromRGB(180, 200, 255), Color3.new(1, 1, 1)}
local function randomizeWorld()
	Lighting.ClockTime = rng:NextNumber(0, 24)
	local atm = Lighting:FindFirstChildOfClass("Atmosphere")
	if atm then atm.Density, atm.Haze = rng:NextNumber(0.2, 0.55), rng:NextNumber(0, 2) end
	local cc = Lighting:FindFirstChildOfClass("ColorCorrectionEffect")
	if cc then
		cc.TintColor = Color3.new(1, 1, 1):Lerp(TINTS[rng:NextInteger(1, #TINTS)], rng:NextNumber(0, 0.6))
		cc.Brightness = rng:NextNumber(-0.1, 0.1)
	end
	local weather = workspace:FindFirstChild("Weather")        -- review 10
	if weather then
		for _, e in ipairs(weather:GetDescendants()) do
			if e:IsA("ParticleEmitter") then e.Rate = rng:NextNumber(0, 300) end
		end
	end
	cam.FieldOfView = rng:NextNumber(65, 80)
end

-- main loop -----------------------------------------------------------------
cam.CameraType = Enum.CameraType.Scriptable
local frame, clip, arenaId = 0, 0, 0
local opp, me, swing, camOffset
local shown = {phase = 0, tti = 1023}    -- review 4: labels of the target set one frame earlier

local function newClip()
	if opp then destroyFighter(opp); destroyFighter(me) end
	local player = Players.LocalPlayer
	if player.Character then player.Character:Destroy() end   -- review 10 (CharacterAutoLoads should be off)
	clip = (clip + 1) % Code.TEST_CLIP                       -- never the test-pattern id
	arenaId = rng:NextInteger(1, #arenas)
	local arena = arenas[arenaId]
	local spawnA = arena.SpawnA
	local a = spawnA.Position + Vector3.new(0, spawnA.Size.Y / 2, 0)
	local b = a + CFrame.Angles(0, rng:NextNumber(0, 2 * math.pi), 0).LookVector * rng:NextNumber(3.5, 9)
	me = spawnFighter(CFrame.lookAt(a, b), rng:NextInteger(0, 5))
	opp = spawnFighter(CFrame.lookAt(b, a), rng:NextInteger(0, 5))
	camOffset = CFrame.new(rng:NextNumber(-0.5, 1.5), rng:NextNumber(2, 3.5), rng:NextNumber(7, 11))
	randomizeWorld()
	swing = planSwing(opp, me)
	shown = {phase = 0, tti = 1023}
	guard(me); guard(opp)              -- review 12: targets set before the first IK solve
	swingStep(swing, opp); swing.f = 0
	for _, sqf in ipairs(squares) do sqf.BackgroundColor3 = Color3.new() end   -- review 12: all-black barcode
	holder.Visible = true              -- = clip switch (synth_capture counts it apart from CRC errors)
end
newClip()

local function fighterLabel(f)
	local x1, y1, x2, y2 = box(f)
	local kp = {}
	for k, partName in pairs(KP_PART) do
		local part = f.rig[partName]
		local x, y, v = project(part.Position, part, f.rig, k == "head")
		kp[k] = {x, y, v}
	end
	local h = f.sword.Handle
	for k, att in pairs({hilt = h.Hilt, tip = h.Tip}) do
		local x, y, v = project(att.WorldPosition, nil, f.rig, false)
		kp[k] = {x, y, v}
	end
	return {blade = f.blade, box = {x1, y1, x2, y2}, kp = kp}
end

RunService:BindToRenderStep("SynthLabels", Enum.RenderPriority.Camera.Value + 1, function()
	if workspace:GetAttribute("SynthTestPattern") then
		local v = cam.ViewportSize
		local cx, cy = codeOrigin()
		drawCode(Code.testPattern(math.floor(v.X), math.floor(v.Y), cx, cy))
		return
	end
	if workspace:GetAttribute("SynthPaused") then return end
	if swing.done then newClip(); return end
	guard(me); guard(opp)              -- opp: left hand of dual blades; swingStep sets the right hand
	local phase, tti = swingStep(swing, opp)
	if phase == nil then               -- review 13: draw the contact frame, start the next clip after it
		swing.done = true
		phase, tti = 2, 0
	end
	frame += 1
	placeSword(opp); placeSword(me)
	local eye = (me.rig.HumanoidRootPart.CFrame * camOffset).Position
	cam.CFrame = CFrame.lookAt(eye, opp.rig.UpperTorso.Position)
	drawCode({frame = frame, clip = clip, zone = shown.phase == 0 and 0 or ZONES[swing.zone],
		phase = shown.phase, tti_ms = shown.tti, arena = arenaId - 1,
		opp = fighterLabel(opp), me = fighterLabel(me)})
	shown = {phase = phase, tti = tti}
end)
