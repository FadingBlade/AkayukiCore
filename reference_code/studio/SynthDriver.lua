-- REFERENCE CODE from docs/akayuki_design.md. Status: Luau for Roblox Studio; NOT run (no Studio here) - see doc 13.7 checks
-- StarterPlayerScripts/SynthDriver
local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local Lighting = game:GetService("Lighting")
local RS = game:GetService("ReplicatedStorage")

local FPS, SEED = 60, 1
local rng = Random.new(SEED)
local cam = workspace.CurrentCamera
local outfits = RS:WaitForChild("Outfits")
local katana = RS:WaitForChild("Katana")
local arenas = workspace:WaitForChild("Arenas"):GetChildren()
local swings = require(RS:WaitForChild("SwingLibrary"))   -- {pull_ms, arc_ms, side, lift, bulge}

local LEVELS = {0, 85, 170, 255}
local SQ, COLS, ROWS = 6, 48, 2
local ZONES = {head = 1, torso = 2, left_arm = 3, right_arm = 4, legs = 5}
local ZONE_PART = {head = "Head", torso = "UpperTorso", left_arm = "LeftUpperArm",
                   right_arm = "RightUpperArm", legs = "LeftUpperLeg"}
local ZONE_LIST = {"head", "torso", "left_arm", "right_arm", "legs"}
local GRIP = CFrame.new()   -- adjust so the Hilt attachment sits in the hand

-- label barcode -------------------------------------------------------------
local gui = Instance.new("ScreenGui")
gui.IgnoreGuiInset, gui.ResetOnSpawn, gui.DisplayOrder = true, false, 1000
gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
local squares = {}
for i = 0, COLS * ROWS - 1 do
    local f = Instance.new("Frame")
    f.BorderSizePixel, f.Size = 0, UDim2.fromOffset(SQ, SQ)
    f.Position = UDim2.fromOffset((i % COLS) * SQ, math.floor(i / COLS) * SQ)
    f.Parent = gui; squares[i + 1] = f
end

local function push(bits, v, n)
    v = math.clamp(math.floor(v), 0, 2 ^ n - 1)
    for i = n - 1, 0, -1 do table.insert(bits, bit32.band(bit32.rshift(v, i), 1)) end
end

local function crc32(bits)               -- same as zlib.crc32 over the bits packed MSB-first
    local crc = 0xFFFFFFFF
    for i = 1, #bits, 8 do
        local byte = 0
        for j = 0, 7 do byte = byte * 2 + (bits[i + j] or 0) end
        crc = bit32.bxor(crc, byte)
        for _ = 1, 8 do
            if bit32.band(crc, 1) == 1 then crc = bit32.bxor(bit32.rshift(crc, 1), 0xEDB88320)
            else crc = bit32.rshift(crc, 1) end
        end
    end
    return bit32.bxor(crc, 0xFFFFFFFF)
end

local function drawCode(payload)
    local bits = {}
    push(bits, bit32.band(crc32(payload), 0xFFFF), 16)
    for _, b in ipairs(payload) do table.insert(bits, b) end
    for i = 1, COLS * ROWS do
        local function b(k) return bits[(i - 1) * 6 + k] or 0 end
        squares[i].BackgroundColor3 = Color3.fromRGB(
            LEVELS[b(1) * 2 + b(2) + 1], LEVELS[b(3) * 2 + b(4) + 1], LEVELS[b(5) * 2 + b(6) + 1])
    end
end

-- projection ----------------------------------------------------------------
local rayParams = RaycastParams.new()
rayParams.FilterType = Enum.RaycastFilterType.Exclude
local CORNERS = {}
for _, x in ipairs({-1, 1}) do for _, y in ipairs({-1, 1}) do for _, z in ipairs({-1, 1}) do
    table.insert(CORNERS, Vector3.new(x, y, z)) end end end

local function project(worldPos, owner)   -- screen x, y, visible (on screen and not hidden by the world)
    local p, onScreen = cam:WorldToViewportPoint(worldPos)
    if not onScreen or p.Z <= 0 then return 0, 0, 0 end
    local origin = cam.CFrame.Position
    local hit = workspace:Raycast(origin, (worldPos - origin) * 0.98, rayParams)
    return p.X, p.Y, (hit == nil or hit.Instance:IsDescendantOf(owner)) and 1 or 0
end

local function box(model)
    local x1, y1, x2, y2 = math.huge, math.huge, -math.huge, -math.huge
    for _, part in ipairs(model:GetDescendants()) do
        if part:IsA("BasePart") and part.Transparency < 1 then
            for _, c in ipairs(CORNERS) do
                local p = cam:WorldToViewportPoint(part.CFrame:PointToWorldSpace(part.Size / 2 * c))
                x1, y1 = math.min(x1, p.X), math.min(y1, p.Y)
                x2, y2 = math.max(x2, p.X), math.max(y2, p.Y)
            end
        end
    end
    local v = cam.ViewportSize
    return math.clamp(x1, 0, v.X), math.clamp(y1, 0, v.Y), math.clamp(x2, 0, v.X), math.clamp(y2, 0, v.Y)
end

-- fighters ------------------------------------------------------------------
local function spawnFighter(cf)
    local list = outfits:GetChildren()
    local rig = list[rng:NextInteger(1, #list)]:Clone()
    rig.Parent = workspace; rig:PivotTo(cf)
    rig.HumanoidRootPart.Anchored = true
    local sword = katana:Clone(); sword.Parent = rig
    for _, p in ipairs(sword:GetDescendants()) do
        if p:IsA("BasePart") then p.Anchored, p.CanCollide = true, false end
    end
    local target = Instance.new("Attachment"); target.Parent = workspace.Terrain
    local ik = Instance.new("IKControl")
    ik.Type, ik.ChainRoot, ik.EndEffector, ik.Target = Enum.IKControlType.Position, rig.RightUpperArm, rig.RightHand, target
    ik.Parent = rig.Humanoid
    return {rig = rig, sword = sword, target = target}
end

local function placeSword(f)              -- the blade points from the hand toward the cursor target
    local hand = f.rig.RightHand.Position
    local dir = f.target.WorldPosition - hand
    if dir.Magnitude < 0.1 then dir = f.rig.HumanoidRootPart.CFrame.LookVector end
    f.sword:PivotTo(CFrame.lookAt(hand, hand + dir.Unit) * GRIP)
end

-- swings --------------------------------------------------------------------
local function planSwing(opp, me)
    local sw = swings[rng:NextInteger(1, #swings)]
    local zone = ZONE_LIST[rng:NextInteger(1, #ZONE_LIST)]
    local root = opp.rig.HumanoidRootPart.CFrame
    local Z = me.rig[ZONE_PART[zone]].Position
    local S = opp.rig.RightUpperArm.Position + root.LookVector * 1.5
    local P = S + (S - Z).Unit * 1.5 + root.RightVector * sw.side * 2 + Vector3.new(0, sw.lift, 0)
    local C = (P + Z) / 2 + root.RightVector * sw.bulge * 3
    return {zone = zone, S = S, P = P, C = C, Z = Z, f = 0,
            n0 = math.floor(rng:NextNumber(0.2, 0.6) * FPS),
            n1 = math.max(2, math.floor(sw.pull_ms / 1000 * FPS)),
            n2 = math.max(2, math.floor(sw.arc_ms / 1000 * FPS))}
end

local function swingStep(s, opp)          -- returns phase (0 idle, 1 pull-back, 2 arc) and ms to contact
    s.f += 1
    local f = s.f
    if f <= s.n0 then
        opp.target.WorldPosition = s.S + Vector3.new(math.sin(f * 0.2) * 0.2, 0, 0); return 0, 1023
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
    for _, e in ipairs(workspace.Weather:GetDescendants()) do
        if e:IsA("ParticleEmitter") then e.Rate = rng:NextNumber(0, 300) end
    end
    cam.FieldOfView = rng:NextNumber(65, 80)
end

-- main loop -----------------------------------------------------------------
cam.CameraType = Enum.CameraType.Scriptable
local frame, opp, me, swing, camOffset = 0, nil, nil, nil, nil

local function newClip()
    if opp then opp.rig:Destroy(); opp.target:Destroy(); me.rig:Destroy(); me.target:Destroy() end
    local arena = arenas[rng:NextInteger(1, #arenas)]
    local a = arena.SpawnA.Position
    local b = a + CFrame.Angles(0, rng:NextNumber(0, 2 * math.pi), 0).LookVector * rng:NextNumber(4, 11)
    me, opp = spawnFighter(CFrame.lookAt(a, b)), spawnFighter(CFrame.lookAt(b, a))
    camOffset = CFrame.new(rng:NextNumber(-0.5, 1.5), rng:NextNumber(2, 3.5), rng:NextNumber(7, 11))
    randomizeWorld()
    swing = planSwing(opp, me)
end
newClip()

RunService:BindToRenderStep("SynthLabels", Enum.RenderPriority.Camera.Value + 1, function()
    local phase, tti = swingStep(swing, opp)
    if phase == nil then newClip(); return end
    frame += 1
    me.target.WorldPosition = me.rig.RightHand.Position + me.rig.HumanoidRootPart.CFrame.LookVector * 1.5
    placeSword(opp); placeSword(me)
    local eye = (me.rig.HumanoidRootPart.CFrame * camOffset).Position
    cam.CFrame = CFrame.lookAt(eye, opp.rig.UpperTorso.Position)

    local bits = {}
    push(bits, frame % 2 ^ 20, 20)
    push(bits, phase == 0 and 0 or ZONES[swing.zone], 3)
    push(bits, phase, 2)
    push(bits, tti, 10)
    for _, f in ipairs({opp, me}) do
        local x1, y1, x2, y2 = box(f.rig)
        push(bits, x1, 11); push(bits, y1, 11); push(bits, x2, 11); push(bits, y2, 11)
        local pts = {f.rig.Head.Position, f.rig.UpperTorso.Position, f.rig.LowerTorso.Position,
                     f.rig.LeftHand.Position, f.rig.RightHand.Position,
                     f.sword.Handle.Hilt.WorldPosition, f.sword.Handle.Tip.WorldPosition}
        for _, wp in ipairs(pts) do
            local x, y, v = project(wp, f.rig)
            push(bits, x, 11); push(bits, y, 11); push(bits, v, 1)
        end
    end
    drawCode(bits)
end)
