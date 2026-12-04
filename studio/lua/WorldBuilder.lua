-- WorldBuilder: the training grounds for the duel trainer and the synthetic clips. Run once in Edit
-- mode (Command Bar, or through the Studio MCP; it yields between chunks so Studio stays responsive).
-- Look matched by eye to your footage (raw_20261202_190229, ext_pro_render): a wide open snowy plain,
-- tree belts made of tumbled cubes (pink blossom or snow-laden dark), a big multi-tier castle and long
-- halls in the distance, grey faceted mountains, overcast light by day and a deep blue night.
-- Everything is built from plain parts and terrain with original shapes (design 13: generic
-- look-alikes; nothing is taken from Akayuki's map).
--   Arena1_Plain       open plain, castle to the north                          (overcast day)
--   Arena2_PlainNight  open plain at night, lanterns with light pools, gates     (night)
--   Arena3_Shrine      wide shrine plaza, rows of lanterns, gate path, hall      (overcast day)
--   Arena4_Orchard     blossom orchard round a frozen pond                       (evening)
-- Ground level y = 2 (2 studs above the template Baseplate, which stays as it is).
-- Each arena: SpawnA / SpawnB (invisible, no collision, no query) near the middle, attribute Look =
-- "day" / "night" / "evening" (the duel trainer sets the lighting from it), snow in Workspace.Weather.
-- Creates or replaces only: Workspace.Arenas.Arena<n>_* (all arenas it or TestArenaBuilder made),
-- Workspace.Weather.Snow_* / TestSnow, the terrain in the four arena squares, Terrain.Clouds, and
-- Lighting's Atmosphere / ColorCorrection / Sky if there are none (it then sets the day look).
-- Sets Players.CharacterAutoLoads = false, Workspace.StreamingEnabled = false,
-- StarterPlayer.EnableMouseLockOption = false (Shift is the dash).
local Lighting = game:GetService("Lighting")
local Terrain = workspace.Terrain
local rng = Random.new(1234)          -- fixed seed: the same world every time it is rebuilt
local M = Enum.Material

local arenas = workspace:FindFirstChild("Arenas") or Instance.new("Folder")
arenas.Name = "Arenas"; arenas.Parent = workspace
local weather = workspace:FindFirstChild("Weather") or Instance.new("Folder")
weather.Name = "Weather"; weather.Parent = workspace
for _, a in ipairs(arenas:GetChildren()) do if a.Name:match("^Arena%d+_") then a:Destroy() end end
for _, w in ipairs(weather:GetChildren()) do if w.Name:match("^Snow_") or w.Name == "TestSnow" then w:Destroy() end end

local C = {
	snow = Color3.fromRGB(238, 240, 245), stone = Color3.fromRGB(168, 168, 166), darkStone = Color3.fromRGB(110, 110, 114),
	wood = Color3.fromRGB(96, 70, 52), darkWood = Color3.fromRGB(48, 38, 34), red = Color3.fromRGB(150, 36, 32),
	paper = Color3.fromRGB(255, 226, 170), plaster = Color3.fromRGB(226, 224, 218), roof = Color3.fromRGB(64, 68, 78),
	blossom = {Color3.fromRGB(236, 178, 200), Color3.fromRGB(222, 160, 186), Color3.fromRGB(242, 196, 212)},
	needle = {Color3.fromRGB(58, 70, 68), Color3.fromRGB(70, 82, 78), Color3.fromRGB(48, 58, 58)},
	mountain = Color3.fromRGB(120, 128, 140),
}

local O = Vector3.zero               -- current arena origin
local cur                            -- current arena model
local made = 0
local function tick()                -- yield now and then (Studio freezes while a script runs)
	made += 1
	if made % 250 == 0 then task.wait() end
end
local function part(name, size, pos, color, mat, parent, cls)
	local p = Instance.new(cls or "Part")
	p.Name, p.Size, p.Color, p.Material = name, size, color, mat or M.SmoothPlastic
	p.CFrame = typeof(pos) == "CFrame" and (CFrame.new(O) * pos) or CFrame.new(O + pos)
	p.Anchored, p.TopSurface, p.BottomSurface = true, Enum.SurfaceType.Smooth, Enum.SurfaceType.Smooth
	p.Parent = parent or cur
	tick()
	return p
end
local function model(name, parent)
	local m = Instance.new("Model"); m.Name = name; m.Parent = parent or cur
	return m
end
local function rot() return CFrame.Angles(rng:NextNumber(0, 6.28), rng:NextNumber(0, 6.28), rng:NextNumber(0, 6.28)) end
local function pick(t) return t[rng:NextInteger(1, #t)] end

-- trees: a trunk and a crown of tumbled cubes (the blocky look in the footage) ----------------------
local function cubeTree(pos, kind, h)
	local m = model(kind == "blossom" and "BlossomTree" or "SnowTree")
	h = h or rng:NextNumber(7, 12)
	local lean = CFrame.Angles(rng:NextNumber(-0.12, 0.12), 0, rng:NextNumber(-0.12, 0.12))
	local top = (CFrame.new(pos) * lean * CFrame.new(0, h, 0)).Position
	local trunk = part("Trunk", Vector3.new(1.2, h + 1, 1.2), CFrame.new(pos) * lean * CFrame.new(0, h / 2, 0), C.darkWood, M.Wood, m)
	trunk.CanCollide = true
	local n = rng:NextInteger(6, 10)
	local spread = h * 0.42
	for i = 1, n do
		local off = Vector3.new(rng:NextNumber(-1, 1), rng:NextNumber(-0.35, 0.8), rng:NextNumber(-1, 1)) * spread
		local s = rng:NextNumber(2.6, 4.6) * (h / 9)
		local c = part("Leaves", Vector3.new(s, s, s), CFrame.new(top + off) * rot(),
			kind == "blossom" and pick(C.blossom) or pick(C.needle), kind == "blossom" and M.SmoothPlastic or M.Slate, m)
		c.CanCollide, c.CastShadow = false, true
		if rng:NextNumber() < (kind == "blossom" and 0.35 or 0.7) then           -- snow lying on the crown
			local w = part("Snow", Vector3.new(s * 0.9, s * 0.45, s * 0.9), CFrame.new(top + off + Vector3.new(0, s * 0.45, 0)) * rot(), C.snow, M.Snow, m)
			w.CanCollide = false
		end
	end
	return m
end

local function treeBelt(r0, r1, count, blossomShare, gapAngle)
	for i = 1, count do
		local a = rng:NextNumber(0, math.pi * 2)
		if not gapAngle or math.abs(((a - gapAngle + math.pi) % (2 * math.pi)) - math.pi) > 0.35 then
			local r = rng:NextNumber(r0, r1)
			cubeTree(Vector3.new(math.cos(a) * r, 0, math.sin(a) * r), rng:NextNumber() < blossomShare and "blossom" or "snow")
		end
	end
end

-- props -------------------------------------------------------------------------------------------------
local function lantern(pos, lit, s, parent)              -- tall stone lantern
	s = s or 1.6
	local m = model("StoneLantern", parent)
	part("Base", Vector3.new(2.2, 0.6, 2.2) * s, pos + Vector3.new(0, 0.3 * s, 0), C.stone, M.Concrete, m)
	part("Post", Vector3.new(0.8, 2.6, 0.8) * s, pos + Vector3.new(0, 1.9 * s, 0), C.stone, M.Concrete, m)
	part("Plate", Vector3.new(1.8, 0.35, 1.8) * s, pos + Vector3.new(0, 3.35 * s, 0), C.stone, M.Concrete, m)
	local box = part("Light", Vector3.new(1.3, 1.2, 1.3) * s, pos + Vector3.new(0, 4.1 * s, 0), lit and C.paper or C.stone,
		lit and M.Neon or M.Concrete, m)
	part("Cap", Vector3.new(2.4, 0.5, 2.4) * s, CFrame.new(pos + Vector3.new(0, 4.95 * s, 0)) * CFrame.Angles(0, math.rad(45), 0), C.stone, M.Concrete, m)
	part("Knob", Vector3.new(0.5, 0.6, 0.5) * s, pos + Vector3.new(0, 5.5 * s, 0), C.stone, M.Concrete, m)
	part("CapSnow", Vector3.new(2.0, 0.18, 2.0) * s, CFrame.new(pos + Vector3.new(0, 5.25 * s, 0)) * CFrame.Angles(0, math.rad(45), 0), C.snow, M.Snow, m)
	if lit then
		local l = Instance.new("PointLight"); l.Range, l.Brightness, l.Color = 22, 1.6, C.paper; l.Parent = box
	end
	return m
end

local function gate(pos, yaw, w, h, color, parent)    -- two posts, a wide top beam, a cross beam
	local m = model("Gate", parent)
	local cf = CFrame.new(pos) * CFrame.Angles(0, yaw, 0)
	local function at(v) return cf * CFrame.new(v) end
	part("PostL", Vector3.new(1.2, h, 1.2), at(Vector3.new(-w / 2, h / 2, 0)), color, M.Wood, m)
	part("PostR", Vector3.new(1.2, h, 1.2), at(Vector3.new(w / 2, h / 2, 0)), color, M.Wood, m)
	part("Top", Vector3.new(w + 5, 1.1, 1.8), at(Vector3.new(0, h + 0.6, 0)), C.darkWood, M.Wood, m)
	part("TopSnow", Vector3.new(w + 4.6, 0.25, 1.6), at(Vector3.new(0, h + 1.25, 0)), C.snow, M.Snow, m)
	part("Beam", Vector3.new(w + 2, 0.8, 0.9), at(Vector3.new(0, h - 1.8, 0)), color, M.Wood, m)
	return m
end

local function roofOver(center, w, d, h, parent)       -- wide eaves: two sloped halves + ridge + snow
	local m = model("Roof", parent)
	local half = d / 2 + 2
	part("RoofN", Vector3.new(w + 4, h, half), CFrame.new(center + Vector3.new(0, h / 2, -half / 2)) * CFrame.Angles(0, math.pi, 0),
		C.roof, M.Slate, m, "WedgePart")
	part("RoofS", Vector3.new(w + 4, h, half), CFrame.new(center + Vector3.new(0, h / 2, half / 2)), C.roof, M.Slate, m, "WedgePart")
	part("Ridge", Vector3.new(w + 4.4, 0.8, 1), center + Vector3.new(0, h + 0.3, 0), C.darkWood, M.Wood, m)
	part("SnowN", Vector3.new(w + 3, 0.3, half * 0.8), CFrame.new(center + Vector3.new(0, h * 0.55, -half * 0.45))
		* CFrame.Angles(math.atan2(h, half), 0, 0), C.snow, M.Snow, m)
	part("SnowS", Vector3.new(w + 3, 0.3, half * 0.8), CFrame.new(center + Vector3.new(0, h * 0.55, half * 0.45))
		* CFrame.Angles(-math.atan2(h, half), 0, 0), C.snow, M.Snow, m)
	return m
end

local function hall(center, w, d, floors, yaw, parent)  -- long plaster hall with dark beams, 1-2 floors
	local m = model("Hall", parent)
	local cf = CFrame.new(center) * CFrame.Angles(0, yaw or 0, 0)
	local H = 8
	part("Base", Vector3.new(w + 3, 2, d + 3), cf * CFrame.new(0, 1, 0), C.darkStone, M.Concrete, m)
	for f = 0, floors - 1 do
		local y = 2 + f * (H + 1.5)
		local fw, fd = w - f * 4, d - f * 3
		part("Walls", Vector3.new(fw, H, fd), cf * CFrame.new(0, y + H / 2, 0), C.plaster, M.Plaster, m)
		part("Band", Vector3.new(fw + 0.2, 1.2, fd + 0.2), cf * CFrame.new(0, y + H - 1.8, 0), C.darkWood, M.Wood, m)
		for i = 0, math.floor(fw / 5) do
			local x = -fw / 2 + i * fw / math.floor(fw / 5)
			part("Beam", Vector3.new(0.6, H, 0.3), cf * CFrame.new(x, y + H / 2, fd / 2 + 0.1), C.darkWood, M.Wood, m)
		end
		if f < floors - 1 then
			part("Eave", Vector3.new(fw + 5, 0.8, fd + 5), cf * CFrame.new(0, y + H + 0.4, 0), C.roof, M.Slate, m)
			part("EaveSnow", Vector3.new(fw + 4, 0.25, fd + 4), cf * CFrame.new(0, y + H + 0.95, 0), C.snow, M.Snow, m)
		else
			roofOver((cf * CFrame.new(0, y + H, 0)).Position, fw, fd, 5.5, m)
		end
	end
	return m
end

local function castle(center, s, parent)              -- multi-tier keep on a stone base
	local m = model("Castle", parent)
	part("BaseLow", Vector3.new(70, 10, 60) * s, center + Vector3.new(0, 5 * s, 0), C.darkStone, M.Cobblestone, m)
	part("BaseHigh", Vector3.new(58, 8, 48) * s, center + Vector3.new(0, 14 * s, 0), C.darkStone, M.Cobblestone, m)
	local y = 18 * s
	local w, d = 42 * s, 34 * s
	for tier = 1, 5 do
		local h = (tier == 1 and 12 or 9) * s
		part("Tier", Vector3.new(w, h, d), center + Vector3.new(0, y + h / 2, 0), C.plaster, M.Plaster, m)
		for i = -2, 2 do                                -- window band
			part("Windows", Vector3.new(w * 0.12, h * 0.22, d + 0.3), center + Vector3.new(i * w * 0.18, y + h * 0.62, 0),
				C.darkWood, M.Wood, m)
		end
		part("Eave", Vector3.new(w + 8 * s, 1.4 * s, d + 8 * s), center + Vector3.new(0, y + h + 0.7 * s, 0), C.roof, M.Slate, m)
		part("Eave2", Vector3.new(w + 4 * s, 1.2 * s, d + 4 * s), center + Vector3.new(0, y + h + 2 * s, 0), C.roof, M.Slate, m)
		part("Snow", Vector3.new(w + 7 * s, 0.4 * s, d + 7 * s), center + Vector3.new(0, y + h + 1.55 * s, 0), C.snow, M.Snow, m)
		y += h + 2.6 * s
		w, d = w * 0.78, d * 0.78
	end
	roofOver(center + Vector3.new(0, y, 0), w + 4 * s, d + 4 * s, 7 * s, m)
	return m
end

local function mountains(r, n, hMin, hMax)            -- faceted grey ranges: clusters of tilted blocks + snow caps
	for i = 1, n do
		-- north and south arcs only: the arenas sit 400 studs apart along X
		local half = math.ceil(n / 2)
		local a = (i <= half and math.rad(28) or math.rad(208)) + ((i - 1) % half) / math.max(1, half - 1) * math.rad(124)
			+ rng:NextNumber(-0.05, 0.05)
		local base = Vector3.new(math.cos(a), 0, math.sin(a)) * (r + rng:NextNumber(-20, 30))
		for k = 1, 3 do
			local h = rng:NextNumber(hMin, hMax) * (k == 1 and 1 or 0.7)
			local p = base + Vector3.new(rng:NextNumber(-30, 30), -h * 0.32, rng:NextNumber(-20, 20))
			local cf = CFrame.new(p) * CFrame.Angles(math.rad(45), rng:NextNumber(0, 6.28), math.rad(35.26))
			local b = part("Peak", Vector3.new(h, h, h), cf, C.mountain, M.Slate, nil)
			b.CanCollide, b.CastShadow = false, false
			local top = p + Vector3.new(0, h * 0.866, 0)    -- the cube stands on a corner: its top corner
			local cap = part("PeakSnow", Vector3.new(h * 0.36, h * 0.36, h * 0.36), CFrame.new(top - Vector3.new(0, h * 0.2, 0))
				* (cf - cf.Position), C.snow, M.Snow, nil)
			cap.CanCollide, cap.CastShadow = false, false
		end
	end
end

local function spawns(dist, y)
	for i, name in ipairs({"SpawnA", "SpawnB"}) do
		local p = part(name, Vector3.new(2, 0.2, 2), Vector3.new(0, (y or 0) + 0.1, i == 1 and dist or -dist), Color3.new(1, 1, 1))
		p.Transparency, p.CanCollide, p.CanQuery, p.CanTouch = 1, false, false, false
	end
end

-- terrain: a flat snow plain, gentle rises at the edge
local SIZE = 320
local function terrainFor()
	Terrain:FillBlock(CFrame.new(O + Vector3.new(0, 40, 0)), Vector3.new(SIZE, 100, SIZE), M.Air)
	Terrain:FillBlock(CFrame.new(O + Vector3.new(0, -6, 0)), Vector3.new(SIZE, 12, SIZE), M.Snow)
	for i = 1, 16 do
		local a = (i / 16) * math.pi * 2 + rng:NextNumber(-0.1, 0.1)
		local r = rng:NextNumber(SIZE * 0.36, SIZE * 0.45)
		Terrain:FillBall(O + Vector3.new(math.cos(a) * r, -14, math.sin(a) * r), rng:NextNumber(22, 34), M.Snow)
	end
	task.wait()
end

local function snowfall(name, rate)
	local sky = Instance.new("Part")
	sky.Name, sky.Size, sky.Position = name, Vector3.new(160, 1, 160), O + Vector3.new(0, 50, 0)
	sky.Anchored, sky.CanCollide, sky.CanQuery, sky.CanTouch, sky.Transparency = true, false, false, false, 1
	local e = Instance.new("ParticleEmitter")
	e.Texture = "rbxasset://textures/particles/sparkles_main.dds"
	e.EmissionDirection = Enum.NormalId.Bottom
	e.Speed, e.Lifetime, e.Rate = NumberRange.new(4, 7), NumberRange.new(8, 12), rate
	e.Size = NumberSequence.new(0.18)
	e.SpreadAngle = Vector2.new(20, 20)
	e.Color = ColorSequence.new(Color3.new(1, 1, 1))
	e.Parent = sky
	sky.Parent = weather
end

local function begin(name, origin, look)
	O = origin
	cur = Instance.new("Model"); cur.Name = name
	cur:SetAttribute("Look", look)
	cur.Parent = arenas
	terrainFor()
	return cur
end

-- Arena1: open plain, castle to the north ---------------------------------------------------------
begin("Arena1_Plain", Vector3.new(700, 2, 0), "day")
spawns(7)
castle(Vector3.new(0, 0, -150), 1)
hall(Vector3.new(-62, 0, -122), 46, 16, 2, math.rad(12))
hall(Vector3.new(62, 0, -122), 46, 16, 2, math.rad(-12))
treeBelt(55, 100, 95, 0.45, math.rad(-90))
treeBelt(100, 140, 40, 0.3)
for _, p in ipairs({Vector3.new(-24, 0, -30), Vector3.new(26, 0, -34), Vector3.new(-38, 0, 18), Vector3.new(34, 0, 26)}) do lantern(p, false) end
gate(Vector3.new(0, 0, -52), 0, 10, 12, C.red)
do                                                  -- a notice board at the edge of the field
	local b = model("NoticeBoard")
	part("Board", Vector3.new(6, 3, 0.4), Vector3.new(-46, 3.4, 4), C.wood, M.Wood, b)
	part("LegL", Vector3.new(0.4, 3.4, 0.4), Vector3.new(-48.6, 1.7, 4), C.darkWood, M.Wood, b)
	part("LegR", Vector3.new(0.4, 3.4, 0.4), Vector3.new(-43.4, 1.7, 4), C.darkWood, M.Wood, b)
	part("Paper", Vector3.new(4.6, 2, 0.1), Vector3.new(-46, 3.4, 4.25), Color3.fromRGB(240, 236, 222), M.SmoothPlastic, b)
end
mountains(330, 14, 70, 120)
snowfall("Snow_Plain", 40)
task.wait()

-- Arena2: open plain at night ---------------------------------------------------------------------
begin("Arena2_PlainNight", Vector3.new(1100, 2, 0), "night")
spawns(7)
castle(Vector3.new(-40, 0, -160), 0.9)
treeBelt(50, 95, 95, 0.35)
treeBelt(95, 135, 40, 0.25)
for _, p in ipairs({Vector3.new(-40, 0, -22), Vector3.new(-30, 0, 40), Vector3.new(38, 0, -30), Vector3.new(44, 0, 18),
	Vector3.new(0, 0, -46), Vector3.new(-8, 0, 48)}) do lantern(p, true) end
gate(Vector3.new(-6, 0, -64), math.rad(8), 10, 12, C.red)
for i = 0, 3 do lantern(Vector3.new(-12 + i * 3.5, 0, -72 - i * 2), true, 1) end
mountains(330, 14, 70, 120)
snowfall("Snow_PlainNight", 30)
task.wait()

-- Arena3: shrine plaza ----------------------------------------------------------------------------
begin("Arena3_Shrine", Vector3.new(1500, 2, 0), "day")
part("Plaza", Vector3.new(70, 0.6, 80), Vector3.new(0, 0.3, 0), Color3.fromRGB(196, 194, 190), M.Cobblestone)
spawns(7, 0.6)
hall(Vector3.new(0, 0, -62), 40, 18, 1)
for z = -30, 30, 12 do lantern(Vector3.new(-26, 0.6, z), true); lantern(Vector3.new(26, 0.6, z), true) end
for i = 0, 4 do gate(Vector3.new(0, 0, 46 + i * 10), 0, 11, 12, C.red) end
treeBelt(55, 100, 60, 0.6, math.rad(90))
treeBelt(100, 140, 30, 0.4)
castle(Vector3.new(90, 0, -170), 0.7)
mountains(330, 12, 70, 115)
snowfall("Snow_Shrine", 50)
task.wait()

-- Arena4: blossom orchard round a frozen pond ------------------------------------------------------
begin("Arena4_Orchard", Vector3.new(1900, 2, 0), "evening")
Terrain:FillBlock(CFrame.new(O + Vector3.new(0, -2, -42)), Vector3.new(44, 4, 28), M.Glacier)   -- frozen pond
spawns(7)
for i = 1, 70 do                                    -- orchard rows with gaps, the middle kept clear
	local x, z = rng:NextNumber(-110, 110), rng:NextNumber(-110, 110)
	if math.abs(x) > 26 or math.abs(z) > 26 then
		if not (math.abs(x) < 26 and z < -26 and z > -58) then cubeTree(Vector3.new(x, 0, z), rng:NextNumber() < 0.8 and "blossom" or "snow") end
	end
end
for _, p in ipairs({Vector3.new(-24, 0, -40), Vector3.new(24, 0, -40), Vector3.new(-30, 0, 20), Vector3.new(30, 0, 20)}) do lantern(p, true, 1.3) end
hall(Vector3.new(-80, 0, 70), 30, 14, 1, math.rad(30))
mountains(330, 14, 70, 120)
snowfall("Snow_Orchard", 30)

-- sky, clouds, light (day look in Edit mode; the trainer switches per arena) -------------------------
local clouds = Terrain:FindFirstChildOfClass("Clouds") or Instance.new("Clouds")
clouds.Cover, clouds.Density, clouds.Color = 0.82, 0.7, Color3.fromRGB(215, 218, 224)
clouds.Parent = Terrain
if not Lighting:FindFirstChildOfClass("Atmosphere") then Instance.new("Atmosphere").Parent = Lighting end
if not Lighting:FindFirstChildOfClass("ColorCorrectionEffect") then Instance.new("ColorCorrectionEffect").Parent = Lighting end
if not Lighting:FindFirstChildOfClass("Sky") then Instance.new("Sky").Parent = Lighting end
local atm = Lighting:FindFirstChildOfClass("Atmosphere")
atm.Density, atm.Offset, atm.Haze, atm.Glare = 0.36, 0.1, 1.4, 0
atm.Color, atm.Decay = Color3.fromRGB(205, 210, 220), Color3.fromRGB(120, 128, 142)
Lighting.ClockTime, Lighting.Brightness = 14, 2
Lighting.Ambient, Lighting.OutdoorAmbient = Color3.fromRGB(110, 112, 120), Color3.fromRGB(150, 152, 160)
local cc = Lighting:FindFirstChildOfClass("ColorCorrectionEffect")
cc.Saturation, cc.Contrast, cc.TintColor, cc.Brightness = -0.15, 0.05, Color3.new(1, 1, 1), 0

game:GetService("Players").CharacterAutoLoads = false
workspace.StreamingEnabled = false
game:GetService("StarterPlayer").EnableMouseLockOption = false

local n = 0
local names = {}
for _, a in ipairs(arenas:GetChildren()) do n += #a:GetDescendants(); table.insert(names, a.Name) end
table.sort(names)
return ("WorldBuilder: %d arenas (%s), %d instances"):format(#names, table.concat(names, ", "), n)
