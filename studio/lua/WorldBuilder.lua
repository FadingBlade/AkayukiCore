-- WorldBuilder: the training grounds for the duel trainer and the synthetic clips. Run once in Edit
-- mode (Command Bar, or through the Studio MCP). Original look: snowy Japanese-style training grounds
-- built from plain parts and terrain (design 13: generic look-alikes, nothing taken from Akayuki's map).
-- Four arenas, each a flat fighting area of about 40 studs with scenery around it:
--   Arena1_Courtyard  dojo courtyard, stone paving, fence, cherry trees, lanterns     (day)
--   Arena2_Forest     clearing in a snowy pine forest, rocks, a small wayside shrine  (morning)
--   Arena3_Shrine     shrine terrace at night, rows of lit lanterns, steps, gate      (night)
--   Arena4_Bridge     wide wooden deck over a frozen pond, railings, willows          (evening)
-- Each arena has SpawnA / SpawnB (invisible, no collision, no query), a ClockTime attribute (the duel
-- trainer sets the time of day from it) and snow in Workspace.Weather.
-- Creates or replaces only: Workspace.Arenas.Arena1-4_*, Workspace.Weather.Snow_*, the terrain in the
-- four arena squares, and Lighting's Atmosphere / ColorCorrection / Sky if there are none. Removes
-- Arena0_Test and Weather.TestSnow (made by TestArenaBuilder in Prompt 9). Sets
-- Players.CharacterAutoLoads = false, Workspace.StreamingEnabled = false and
-- StarterPlayer.EnableMouseLockOption = false (Shift is the dash).
local Lighting = game:GetService("Lighting")
local Terrain = workspace.Terrain
local rng = Random.new(1234)          -- fixed seed: the same world every time it is rebuilt

local arenas = workspace:FindFirstChild("Arenas") or Instance.new("Folder")
arenas.Name = "Arenas"; arenas.Parent = workspace
local weather = workspace:FindFirstChild("Weather") or Instance.new("Folder")
weather.Name = "Weather"; weather.Parent = workspace
for _, n in ipairs({"Arena0_Test"}) do local o = arenas:FindFirstChild(n); if o then o:Destroy() end end
do local o = weather:FindFirstChild("TestSnow"); if o then o:Destroy() end end

local C = {
	snow = Color3.fromRGB(236, 240, 247), stone = Color3.fromRGB(150, 150, 148), darkStone = Color3.fromRGB(95, 96, 100),
	wood = Color3.fromRGB(110, 78, 55), darkWood = Color3.fromRGB(62, 44, 34), red = Color3.fromRGB(165, 38, 34),
	paper = Color3.fromRGB(255, 226, 170), blossom = Color3.fromRGB(246, 178, 202), pine = Color3.fromRGB(46, 84, 62),
	roof = Color3.fromRGB(58, 62, 72), plaster = Color3.fromRGB(232, 226, 210), ice = Color3.fromRGB(190, 220, 240),
}
local M = Enum.Material

local O = Vector3.zero               -- current arena origin
local cur                            -- current arena model
local function part(name, size, pos, color, mat, parent, shape)
	local p = Instance.new(shape == "wedge" and "WedgePart" or "Part")
	if shape == "ball" then p.Shape = Enum.PartType.Ball elseif shape == "cyl" then p.Shape = Enum.PartType.Cylinder end
	p.Name, p.Size, p.Color, p.Material = name, size, color, mat or M.SmoothPlastic
	p.CFrame = typeof(pos) == "CFrame" and (CFrame.new(O) * pos) or CFrame.new(O + pos)
	p.Anchored, p.TopSurface, p.BottomSurface = true, Enum.SurfaceType.Smooth, Enum.SurfaceType.Smooth
	p.Parent = parent or cur
	return p
end
local function model(name, parent)
	local m = Instance.new("Model"); m.Name = name; m.Parent = parent or cur
	return m
end
local function deco(p)                -- scenery the fighters never stand on: no collision with feet
	p.CanTouch = false
	return p
end

-- props -------------------------------------------------------------------------
local function lantern(pos, lit, parent)              -- stone lantern
	local m = model("StoneLantern", parent)
	part("Base", Vector3.new(1.6, 0.5, 1.6), pos + Vector3.new(0, 0.25, 0), C.darkStone, M.Slate, m)
	part("Post", Vector3.new(0.7, 2.4, 0.7), pos + Vector3.new(0, 1.7, 0), C.stone, M.Slate, m)
	local box = part("Light", Vector3.new(1.3, 1.1, 1.3), pos + Vector3.new(0, 3.45, 0), lit and C.paper or C.stone,
		lit and M.Neon or M.Slate, m)
	part("Cap", Vector3.new(2.2, 0.45, 2.2), pos + Vector3.new(0, 4.25, 0), C.darkStone, M.Slate, m)
	part("CapSnow", Vector3.new(2.0, 0.2, 2.0), pos + Vector3.new(0, 4.55, 0), C.snow, M.Snow, m)
	if lit then
		local l = Instance.new("PointLight"); l.Range, l.Brightness, l.Color = 16, 1.4, C.paper; l.Parent = box
	end
	return m
end

local function hangingLantern(pos, parent)            -- paper lantern on a cord
	local m = model("PaperLantern", parent)
	part("Cord", Vector3.new(0.08, 1.2, 0.08), pos + Vector3.new(0, 1.1, 0), C.darkWood, M.Fabric, m)
	local b = part("Paper", Vector3.new(1.1, 1.5, 1.1), pos, C.red, M.Neon, m, "cyl")
	b.CFrame = CFrame.new(O + pos) * CFrame.Angles(0, 0, math.rad(90))
	b.Color = Color3.fromRGB(230, 90, 60)
	local l = Instance.new("PointLight"); l.Range, l.Brightness, l.Color = 12, 1, Color3.fromRGB(255, 170, 110); l.Parent = b
	return m
end

local function cherry(pos, h, parent)                 -- blocky cherry tree
	local m = model("CherryTree", parent)
	h = h or rng:NextNumber(7, 10)
	part("Trunk", Vector3.new(1.3, h, 1.3), pos + Vector3.new(0, h / 2, 0), C.darkWood, M.Wood, m)
	for i = 1, 5 do
		local off = Vector3.new(rng:NextNumber(-3, 3), rng:NextNumber(-0.8, 1.6), rng:NextNumber(-3, 3))
		local s = rng:NextNumber(4, 6.5)
		deco(part("Blossom", Vector3.new(s, s * 0.6, s), pos + Vector3.new(0, h, 0) + off, C.blossom, M.LeafyGrass, m))
	end
	deco(part("SnowOnTop", Vector3.new(5, 0.4, 5), pos + Vector3.new(0, h + 2.1, 0), C.snow, M.Snow, m))
	return m
end

local function pine(pos, h, parent)                   -- stacked-tier pine
	local m = model("Pine", parent)
	h = h or rng:NextNumber(14, 22)
	part("Trunk", Vector3.new(1.4, h * 0.45, 1.4), pos + Vector3.new(0, h * 0.225, 0), C.darkWood, M.Wood, m)
	local tiers = 4
	for i = 1, tiers do
		local w = (tiers - i + 1) * 2.4 + 1
		local y = h * 0.3 + (i - 1) * h * 0.17
		local t = deco(part("Needles", Vector3.new(w, h * 0.16, w), pos + Vector3.new(0, y, 0), C.pine, M.Grass, m))
		t.CFrame = t.CFrame * CFrame.Angles(0, math.rad(rng:NextNumber(0, 90)), 0)
		deco(part("Snow", Vector3.new(w * 0.8, 0.35, w * 0.8), pos + Vector3.new(0, y + h * 0.08 + 0.15, 0), C.snow, M.Snow, m))
	end
	return m
end

local function rock(pos, s, parent)
	local r = part("Rock", Vector3.new(s, s * 0.7, s * 0.9), CFrame.new(pos + Vector3.new(0, s * 0.25, 0))
		* CFrame.Angles(rng:NextNumber(-0.3, 0.3), rng:NextNumber(0, 6), rng:NextNumber(-0.3, 0.3)), C.darkStone, M.Rock, parent)
	return r
end

local function gate(pos, yaw, w, h, color, parent)    -- generic two-post gate with two cross beams
	local m = model("Gate", parent)
	local cf = CFrame.new(pos) * CFrame.Angles(0, yaw, 0)
	local function at(v) return cf * CFrame.new(v) end
	part("PostL", Vector3.new(1.1, h, 1.1), at(Vector3.new(-w / 2, h / 2, 0)), color, M.Wood, m)
	part("PostR", Vector3.new(1.1, h, 1.1), at(Vector3.new(w / 2, h / 2, 0)), color, M.Wood, m)
	part("Top", Vector3.new(w + 4, 1, 1.6), at(Vector3.new(0, h + 0.6, 0)), C.darkWood, M.Wood, m)
	part("TopSnow", Vector3.new(w + 3.6, 0.25, 1.4), at(Vector3.new(0, h + 1.2, 0)), C.snow, M.Snow, m)
	part("Beam", Vector3.new(w + 1.5, 0.7, 0.8), at(Vector3.new(0, h - 1.6, 0)), color, M.Wood, m)
	return m
end

local function fence(a, b, parent)                    -- wooden fence from a to b (y ignored)
	local m = model("Fence", parent)
	local d = Vector3.new(b.X - a.X, 0, b.Z - a.Z)
	local n = math.max(1, math.floor(d.Magnitude / 4))
	for i = 0, n do
		local p = a + d * (i / n)
		part("Post", Vector3.new(0.5, 3.2, 0.5), Vector3.new(p.X, 1.6, p.Z), C.wood, M.Wood, m)
	end
	local mid = (a + b) / 2
	for _, y in ipairs({1.3, 2.6}) do
		local r = part("Rail", Vector3.new(0.3, 0.3, d.Magnitude), Vector3.zero, C.wood, M.Wood, m)
		r.CFrame = CFrame.lookAt(O + Vector3.new(mid.X, y, mid.Z), O + Vector3.new(b.X, y, b.Z))
	end
	return m
end

local function roof(center, w, d, h, parent)          -- two sloped halves + ridge
	local m = model("Roof", parent)
	local half = d / 2 + 1
	local r1 = part("RoofN", Vector3.new(w + 2, h, half), Vector3.zero, C.roof, M.Slate, m, "wedge")
	r1.CFrame = CFrame.new(O + center + Vector3.new(0, h / 2, -half / 2)) * CFrame.Angles(0, math.pi, 0)
	local r2 = part("RoofS", Vector3.new(w + 2, h, half), Vector3.zero, C.roof, M.Slate, m, "wedge")
	r2.CFrame = CFrame.new(O + center + Vector3.new(0, h / 2, half / 2))
	part("Ridge", Vector3.new(w + 2.4, 0.6, 0.8), center + Vector3.new(0, h + 0.2, 0), C.darkWood, M.Wood, m)
	part("RidgeSnow", Vector3.new(w + 2, 0.3, 1.6), center + Vector3.new(0, h + 0.55, 0), C.snow, M.Snow, m)
	return m
end

local function hall(center, w, d, parent)             -- dojo-like hall: plaster walls, posts, roof
	local m = model("Hall", parent)
	local H = 9
	part("Platform", Vector3.new(w + 2, 1.2, d + 2), center + Vector3.new(0, 0.6, 0), C.darkStone, M.Slate, m)
	part("WallBack", Vector3.new(w, H, 0.6), center + Vector3.new(0, 1.2 + H / 2, -d / 2), C.plaster, M.Plaster, m)
	part("WallL", Vector3.new(0.6, H, d), center + Vector3.new(-w / 2, 1.2 + H / 2, 0), C.plaster, M.Plaster, m)
	part("WallR", Vector3.new(0.6, H, d), center + Vector3.new(w / 2, 1.2 + H / 2, 0), C.plaster, M.Plaster, m)
	for i = 0, 4 do
		local x = -w / 2 + i * w / 4
		part("Post", Vector3.new(0.9, H, 0.9), center + Vector3.new(x, 1.2 + H / 2, d / 2), C.darkWood, M.Wood, m)
	end
	part("Lintel", Vector3.new(w + 1, 0.9, 1), center + Vector3.new(0, 1.2 + H, d / 2), C.darkWood, M.Wood, m)
	for i = 1, 3 do                                   -- sliding screens, half open
		local x = -w / 2 + (i - 0.5) * w / 3.4
		part("Screen", Vector3.new(w / 4.5, H - 1.5, 0.2), center + Vector3.new(x, 1.2 + (H - 1.5) / 2, d / 2 - 0.6),
			Color3.fromRGB(245, 238, 220), M.Fabric, m)
	end
	part("Floor", Vector3.new(w - 0.6, 0.2, d - 0.6), center + Vector3.new(0, 1.3, 0), Color3.fromRGB(196, 170, 120), M.WoodPlanks, m)
	roof(center + Vector3.new(0, 1.2 + H + 0.4, 0), w, d, 5, m)
	return m
end

local function spawns(dist, yaw)
	local f = CFrame.Angles(0, yaw or 0, 0).LookVector
	for i, name in ipairs({"SpawnA", "SpawnB"}) do
		local p = part(name, Vector3.new(2, 0.2, 2), f * (i == 1 and dist or -dist) + Vector3.new(0, 1.1, 0), Color3.new(1, 1, 1))
		p.Transparency, p.CanCollide, p.CanQuery, p.CanTouch = 1, false, false, false
	end
end

-- terrain: snow ground for the arena square, a ring of snowy hills and mountains behind
local function terrainFor(size)
	local half = size / 2
	Terrain:FillBlock(CFrame.new(O + Vector3.new(0, 20, 0)), Vector3.new(size, 60, size), M.Air)
	Terrain:FillBlock(CFrame.new(O + Vector3.new(0, -6, 0)), Vector3.new(size, 12, size), M.Snow)
	for i = 1, 22 do                                  -- hills ring
		local a = (i / 22) * math.pi * 2 + rng:NextNumber(-0.1, 0.1)
		local r = rng:NextNumber(half * 0.72, half * 0.9)
		local s = rng:NextNumber(14, 26)
		Terrain:FillBall(O + Vector3.new(math.cos(a) * r, -s * 0.35, math.sin(a) * r), s, M.Snow)
	end
	for i = 1, 8 do                                   -- rocky peaks behind the hills
		local a = (i / 8) * math.pi * 2 + rng:NextNumber(-0.2, 0.2)
		local r = half * 0.92
		local s = rng:NextNumber(22, 34)
		local c = O + Vector3.new(math.cos(a) * r, s * 0.2, math.sin(a) * r)
		Terrain:FillBall(c, s, M.Rock)
		Terrain:FillBall(c + Vector3.new(0, s * 0.45, 0), s * 0.62, M.Snow)
	end
end

local function snowfall(name, rate)
	local old = weather:FindFirstChild(name); if old then old:Destroy() end
	local sky = Instance.new("Part")
	sky.Name, sky.Size, sky.Position = name, Vector3.new(110, 1, 110), O + Vector3.new(0, 45, 0)
	sky.Anchored, sky.CanCollide, sky.CanQuery, sky.CanTouch, sky.Transparency = true, false, false, false, 1
	local e = Instance.new("ParticleEmitter")
	e.Texture = "rbxasset://textures/particles/sparkles_main.dds"
	e.EmissionDirection = Enum.NormalId.Bottom
	e.Speed, e.Lifetime, e.Rate = NumberRange.new(5, 9), NumberRange.new(6, 9), rate
	e.Size = NumberSequence.new(0.22)
	e.SpreadAngle = Vector2.new(15, 15)
	e.Color = ColorSequence.new(Color3.new(1, 1, 1))
	e.Parent = sky
	sky.Parent = weather
end

local function begin(name, origin, clock)
	local old = arenas:FindFirstChild(name); if old then old:Destroy() end
	O = origin
	cur = Instance.new("Model"); cur.Name = name
	cur:SetAttribute("ClockTime", clock)
	terrainFor(240)
	return cur
end

-- Arena1: dojo courtyard ---------------------------------------------------------------
begin("Arena1_Courtyard", Vector3.new(700, 0, 0), 14)
part("Paving", Vector3.new(46, 1, 46), Vector3.new(0, 0.5, 0), Color3.fromRGB(175, 172, 168), M.Cobblestone)
part("PavingSnow", Vector3.new(50, 0.4, 50), Vector3.new(0, 0.2, 0), C.snow, M.Snow)
spawns(7)
hall(Vector3.new(0, 1, -36), 34, 16)
gate(Vector3.new(0, 1, 30), 0, 10, 11, C.red)
fence(Vector3.new(-26, 0, -26), Vector3.new(-26, 0, 26))
fence(Vector3.new(26, 0, -26), Vector3.new(26, 0, 26))
fence(Vector3.new(-26, 0, 26), Vector3.new(-6, 0, 26))
fence(Vector3.new(6, 0, 26), Vector3.new(26, 0, 26))
for _, x in ipairs({-18, 18}) do lantern(Vector3.new(x, 1, -24), true); lantern(Vector3.new(x, 1, 22), true) end
for _, p in ipairs({Vector3.new(-34, 0, -8), Vector3.new(36, 0, 6), Vector3.new(-32, 0, 22), Vector3.new(33, 0, -22),
	Vector3.new(-14, 0, 40), Vector3.new(16, 0, 42)}) do cherry(p) end
local rack = model("WeaponRack")                     -- a training rack with practice poles
part("RackFrame", Vector3.new(8, 0.5, 1), Vector3.new(-20, 4, -12), C.darkWood, M.Wood, rack)
part("RackLegL", Vector3.new(0.5, 4, 0.5), Vector3.new(-23.8, 2, -12), C.darkWood, M.Wood, rack)
part("RackLegR", Vector3.new(0.5, 4, 0.5), Vector3.new(-16.2, 2, -12), C.darkWood, M.Wood, rack)
for i = 0, 4 do
	local p = part("Pole", Vector3.new(0.25, 5, 0.25), CFrame.new(Vector3.new(-22.5 + i * 1.3, 3.4, -11.6)) * CFrame.Angles(0.25, 0, 0),
		Color3.fromRGB(190, 160, 110), M.Wood, rack)
	p.CanCollide = false
end
for i, p in ipairs({Vector3.new(20, 0, -10), Vector3.new(22, 0, 10)}) do   -- straw practice posts
	local d = model("StrawPost")
	part("Post", Vector3.new(0.6, 5.5, 0.6), p + Vector3.new(0, 3.75, 0), C.wood, M.Wood, d)
	part("Straw", Vector3.new(1.6, 3.5, 1.6), p + Vector3.new(0, 4.2, 0), Color3.fromRGB(196, 170, 100), M.Fabric, d, "cyl").CFrame =
		CFrame.new(O + p + Vector3.new(0, 4.2, 0)) * CFrame.Angles(0, 0, math.rad(90))
end
cur.Parent = arenas
snowfall("Snow_Courtyard", 120)

-- Arena2: forest clearing ------------------------------------------------------------
begin("Arena2_Forest", Vector3.new(1100, 0, 0), 9)
part("Clearing", Vector3.new(44, 1, 44), CFrame.new(0, 0.5, 0) * CFrame.Angles(0, math.rad(45), 0), C.snow, M.Snow)
spawns(7, math.rad(20))
for i = 1, 34 do
	local a = rng:NextNumber(0, math.pi * 2)
	local r = rng:NextNumber(30, 85)
	pine(Vector3.new(math.cos(a) * r, 0, math.sin(a) * r))
end
for i = 1, 12 do
	local a = rng:NextNumber(0, math.pi * 2)
	rock(Vector3.new(math.cos(a), 0, math.sin(a)) * rng:NextNumber(24, 40), rng:NextNumber(2, 5))
end
do                                                    -- small wayside shrine on a stone base
	local s = model("WaysideShrine")
	local b = Vector3.new(-26, 0, -18)
	part("Base", Vector3.new(4, 1.2, 4), b + Vector3.new(0, 0.6, 0), C.darkStone, M.Slate, s)
	part("Box", Vector3.new(2.6, 2.6, 2.4), b + Vector3.new(0, 2.5, 0), C.wood, M.Wood, s)
	part("Roof", Vector3.new(3.6, 0.5, 3.4), b + Vector3.new(0, 4.05, 0), C.roof, M.Slate, s)
	part("RoofSnow", Vector3.new(3.3, 0.25, 3.1), b + Vector3.new(0, 4.4, 0), C.snow, M.Snow, s)
end
gate(Vector3.new(0, 0, 28), math.rad(-15), 8, 9, C.red)
lantern(Vector3.new(-6, 0, 24), false); lantern(Vector3.new(7, 0, 22), false)
local log = part("FallenLog", Vector3.new(14, 2, 2), CFrame.new(18, 1, 14) * CFrame.Angles(0, math.rad(30), 0) *
	CFrame.Angles(0, 0, math.rad(90)), C.darkWood, M.Wood, nil, "cyl")
log.CFrame = CFrame.new(O + Vector3.new(18, 1, 14)) * CFrame.Angles(0, math.rad(30), 0)
log.Shape = Enum.PartType.Cylinder
cur.Parent = arenas
snowfall("Snow_Forest", 180)

-- Arena3: shrine terrace at night -----------------------------------------------------
begin("Arena3_Shrine", Vector3.new(1500, 0, 0), 21.5)
part("Terrace", Vector3.new(44, 2, 50), Vector3.new(0, 1, 0), Color3.fromRGB(160, 158, 152), M.Slate)
part("TerraceSnow", Vector3.new(40, 0.3, 46), Vector3.new(0, 2.05, 0), C.snow, M.Snow)
spawns(7)
for _, p in ipairs(cur:GetChildren()) do if p.Name:match("^Spawn") then p.Position += Vector3.new(0, 1, 0) end end
hall(Vector3.new(0, 2, -36), 26, 14)
for i = 0, 5 do                                       -- steps down to the front
	part("Step", Vector3.new(16, 0.4 + i * 0.0, 2), Vector3.new(0, 1.8 - i * 0.4, 26 + i * 2), C.stone, M.Slate)
end
for i = 0, 3 do gate(Vector3.new(0, 0, 40 + i * 9), 0, 9, 10, C.red) end
for z = -18, 18, 9 do
	lantern(Vector3.new(-20, 2, z), true); lantern(Vector3.new(20, 2, z), true)
end
for x = -12, 12, 6 do hangingLantern(Vector3.new(x, 11, -27.5)) end
for _, p in ipairs({Vector3.new(-34, 0, 0), Vector3.new(34, 0, -10), Vector3.new(-30, 0, 30), Vector3.new(30, 0, 30)}) do
	cherry(p, 9)
end
for i = 1, 16 do
	local a = rng:NextNumber(0, math.pi * 2)
	pine(Vector3.new(math.cos(a), 0, math.sin(a)) * rng:NextNumber(45, 80))
end
cur.Parent = arenas
snowfall("Snow_Shrine", 90)

-- Arena4: bridge deck over a frozen pond ----------------------------------------------
begin("Arena4_Bridge", Vector3.new(1900, 0, 0), 17.2)
Terrain:FillBlock(CFrame.new(O + Vector3.new(0, -2, 0)), Vector3.new(80, 4, 70), M.Glacier)   -- frozen pond (top voxel layer)
part("Deck", Vector3.new(22, 1, 48), Vector3.new(0, 1.5, 0), C.wood, M.WoodPlanks)
part("DeckSnow", Vector3.new(18, 0.2, 44), Vector3.new(0, 2.05, 0), C.snow, M.Snow)
spawns(8)
for _, p in ipairs(cur:GetChildren()) do if p.Name:match("^Spawn") then p.Position += Vector3.new(0, 1, 0) end end
for _, x in ipairs({-11, 11}) do
	for z = -24, 24, 6 do
		part("RailPost", Vector3.new(0.6, 3, 0.6), Vector3.new(x, 3.5, z), C.red, M.Wood)
		part("Pile", Vector3.new(1, 4, 1), Vector3.new(x, -0.5, z), C.darkWood, M.Wood)
	end
	part("Rail", Vector3.new(0.5, 0.5, 49), Vector3.new(x, 4.9, 0), C.red, M.Wood)
	part("RailSnow", Vector3.new(0.6, 0.15, 48), Vector3.new(x, 5.2, 0), C.snow, M.Snow)
end
for _, z in ipairs({-30, 30}) do
	part("Landing", Vector3.new(26, 2, 10), Vector3.new(0, 1, z), C.darkStone, M.Slate)
	lantern(Vector3.new(-9, 2, z), true); lantern(Vector3.new(9, 2, z), true)
end
for i, p in ipairs({Vector3.new(-30, 0, -20), Vector3.new(32, 0, 12), Vector3.new(-28, 0, 24)}) do
	local w = model("Willow")
	part("Trunk", Vector3.new(1.5, 9, 1.5), p + Vector3.new(0, 4.5, 0), C.darkWood, M.Wood, w)
	deco(part("Crown", Vector3.new(9, 3, 9), p + Vector3.new(0, 9.5, 0), Color3.fromRGB(120, 140, 110), M.LeafyGrass, w))
	for j = 1, 8 do
		local a = j / 8 * math.pi * 2
		local f = deco(part("Fronds", Vector3.new(0.6, 6, 0.6), p + Vector3.new(math.cos(a) * 4, 6.5, math.sin(a) * 4),
			Color3.fromRGB(130, 150, 115), M.LeafyGrass, w))
		f.CanCollide = false
	end
end
for i = 1, 10 do rock(Vector3.new(rng:NextNumber(-38, 38), 0, rng:NextNumber(-34, 34)) * Vector3.new(1, 0, 1)
	+ Vector3.new(0, 0, 0), rng:NextNumber(1.5, 3.5)) end
for _, p in ipairs({Vector3.new(36, 0, -28), Vector3.new(-40, 0, -2), Vector3.new(40, 0, 32)}) do cherry(p) end
cur.Parent = arenas
snowfall("Snow_Bridge", 140)

-- rocks inside the bridge deck area would block the fight: keep the deck clear
for _, r in ipairs(arenas.Arena4_Bridge:GetChildren()) do
	if r.Name == "Rock" and math.abs(r.Position.X - O.X) < 14 then r:Destroy() end
end

-- lighting ---------------------------------------------------------------------------
if not Lighting:FindFirstChildOfClass("Atmosphere") then
	local atm = Instance.new("Atmosphere"); atm.Density, atm.Haze = 0.35, 1; atm.Parent = Lighting
end
if not Lighting:FindFirstChildOfClass("ColorCorrectionEffect") then Instance.new("ColorCorrectionEffect").Parent = Lighting end
if not Lighting:FindFirstChildOfClass("Sky") then Instance.new("Sky").Parent = Lighting end
game:GetService("Players").CharacterAutoLoads = false
workspace.StreamingEnabled = false
game:GetService("StarterPlayer").EnableMouseLockOption = false

local n = 0
for _, a in ipairs(arenas:GetChildren()) do n += #a:GetDescendants() end
local names = {}
for _, a in ipairs(arenas:GetChildren()) do table.insert(names, a.Name) end
table.sort(names)
return ("WorldBuilder: %d arenas (%s), %d instances"):format(#names, table.concat(names, ", "), n)
