-- TestArenaBuilder (Prompt 9): a plain test arena so the pipeline can run before you build the real
-- look-alike arenas (checklist step 1). Run once in Edit mode (Command Bar). Generic parts only.
-- Creates or replaces only: Workspace.Arenas.Arena0_Test, Workspace.Weather.TestSnow, and adds an
-- Atmosphere / ColorCorrectionEffect to Lighting if there is none. Sets Players.CharacterAutoLoads
-- = false (SynthDriver needs no character; with one, it would stand in the frames) and
-- Workspace.StreamingEnabled = false (with streaming the client never gets far-away arenas).
-- Delete Arena0_Test once your own arenas exist (the arena id in the labels is the sorted index).
local Lighting = game:GetService("Lighting")
local ORIGIN = Vector3.new(300, 0, 0)

local arenas = workspace:FindFirstChild("Arenas") or Instance.new("Folder")
arenas.Name = "Arenas"; arenas.Parent = workspace
local old = arenas:FindFirstChild("Arena0_Test")
if old then old:Destroy() end
local m = Instance.new("Model"); m.Name = "Arena0_Test"

local function part(name, size, pos, color, material, parent)
	local p = Instance.new("Part")
	p.Name, p.Size, p.Position, p.Color = name, size, ORIGIN + pos, color
	p.Material = material or Enum.Material.SmoothPlastic
	p.Anchored, p.TopSurface, p.BottomSurface = true, Enum.SurfaceType.Smooth, Enum.SurfaceType.Smooth
	p.Parent = parent or m
	return p
end

part("Floor", Vector3.new(80, 1, 80), Vector3.new(0, 0.5, 0), Color3.fromRGB(235, 238, 245), Enum.Material.Snow)
local a = part("SpawnA", Vector3.new(2, 0.2, 2), Vector3.new(0, 1.1, 6), Color3.new(1, 1, 1))
local b = part("SpawnB", Vector3.new(2, 0.2, 2), Vector3.new(0, 1.1, -6), Color3.new(1, 1, 1))
for _, s in ipairs({a, b}) do s.Transparency, s.CanCollide, s.CanQuery = 1, false, false end
-- a blocky gate, two lanterns, a few blocky trees, a fence line (generic shapes)
local red = Color3.fromRGB(170, 40, 35)
part("GateL", Vector3.new(1, 10, 1), Vector3.new(-6, 6, -25), red, Enum.Material.Wood)
part("GateR", Vector3.new(1, 10, 1), Vector3.new(6, 6, -25), red, Enum.Material.Wood)
part("GateTop", Vector3.new(16, 1, 1.4), Vector3.new(0, 11.5, -25), red, Enum.Material.Wood)
part("GateBar", Vector3.new(13, 0.6, 0.8), Vector3.new(0, 9.5, -25), red, Enum.Material.Wood)
for i, x in ipairs({-14, 14}) do
	part("LanternBase" .. i, Vector3.new(1.2, 3, 1.2), Vector3.new(x, 2.5, -12), Color3.fromRGB(120, 120, 115), Enum.Material.Slate)
	local l = part("LanternLight" .. i, Vector3.new(1.6, 1.2, 1.6), Vector3.new(x, 4.6, -12), Color3.fromRGB(255, 220, 160), Enum.Material.Neon)
	local pl = Instance.new("PointLight"); pl.Range, pl.Brightness = 14, 1.2; pl.Parent = l
end
for i, p in ipairs({Vector3.new(-25, 0, 10), Vector3.new(22, 0, -5), Vector3.new(-18, 0, -30), Vector3.new(28, 0, 25)}) do
	part("TreeTrunk" .. i, Vector3.new(1.4, 6, 1.4), p + Vector3.new(0, 4, 0), Color3.fromRGB(80, 55, 40), Enum.Material.Wood)
	part("TreeTop" .. i, Vector3.new(7, 4, 7), p + Vector3.new(0, 8.5, 0), Color3.fromRGB(245, 175, 200), Enum.Material.Grass)
end
for i = -3, 3 do
	part("Fence" .. i, Vector3.new(0.5, 3, 0.5), Vector3.new(i * 5, 2, 38), Color3.fromRGB(100, 75, 55), Enum.Material.Wood)
end
part("FenceRail", Vector3.new(31, 0.4, 0.4), Vector3.new(0, 3, 38), Color3.fromRGB(100, 75, 55), Enum.Material.Wood)
m.Parent = arenas

local weather = workspace:FindFirstChild("Weather") or Instance.new("Folder")
weather.Name = "Weather"; weather.Parent = workspace
local oldSnow = weather:FindFirstChild("TestSnow")
if oldSnow then oldSnow:Destroy() end
local sky = Instance.new("Part")
sky.Name, sky.Size, sky.Position = "TestSnow", Vector3.new(90, 1, 90), ORIGIN + Vector3.new(0, 40, 0)
sky.Anchored, sky.CanCollide, sky.CanQuery, sky.CanTouch, sky.Transparency = true, false, false, false, 1
local e = Instance.new("ParticleEmitter")
e.Texture = "rbxasset://textures/particles/sparkles_main.dds"
e.EmissionDirection = Enum.NormalId.Bottom
e.Speed, e.Lifetime, e.Rate = NumberRange.new(6, 10), NumberRange.new(5, 8), 150
e.Size = NumberSequence.new(0.25)
e.Color = ColorSequence.new(Color3.new(1, 1, 1))
e.Parent = sky
sky.Parent = weather

if not Lighting:FindFirstChildOfClass("Atmosphere") then
	local atm = Instance.new("Atmosphere"); atm.Density, atm.Haze = 0.35, 1; atm.Parent = Lighting
end
if not Lighting:FindFirstChildOfClass("ColorCorrectionEffect") then
	Instance.new("ColorCorrectionEffect").Parent = Lighting
end
game:GetService("Players").CharacterAutoLoads = false
workspace.StreamingEnabled = false     -- the client must have every arena (SynthDriver review 15)
return "test arena at " .. tostring(ORIGIN) .. "; arenas: " .. #arenas:GetChildren()
