-- BladeBuilder (Prompt 9). Run ONCE in Edit mode (paste into the Command Bar, or Claude runs it
-- through Studio MCP). Builds ReplicatedStorage.Blades: one generic look-alike model per blade type
-- (pose/common.py BLADE_TYPES order). Nothing is copied from Akayuki: plain parts, sizes from
-- docs/game_notes.md where known (katana 2.9-3.1 studs, tachi 3.20-3.45), the rest are guesses to
-- adjust by eye against your footage (marked GUESS).
--
-- Each model: PrimaryPart Handle (the grip), pivot = where the RIGHT hand holds it, blade along -Z.
-- Attachments in Handle: Hilt (where the blade meets the guard: the 'hilt' keypoint), Tip (end of
-- the steel: the 'tip' keypoint), LeftGrip (left hand for two-handed blades), TrailA/TrailB (Trail).
-- Attributes: BladeId (0-5), TwoHanded, Dual (a second copy goes in the left hand), Length.
-- Re-running replaces ReplicatedStorage.Blades (only that folder).
--
-- STYLE (4 Dec 2026): "detailed" = curved steel in segments with a lighter edge line, a brass collar
-- (habaki), an iron guard, a wrapped grip (light base, dark diamond wrap) and a pommel cap. Same
-- attachments, attributes, lengths and grip point as before, so SynthDriver / DuelFighter / labels
-- work unchanged (Tip sits on the curved tip). "plain" = the original single-box blade.
local STYLE = "detailed"
local SORI = 0.03          -- GUESS: tip rise per stud of blade (curvature), spine side (+Y); edge is -Y
local RS = game:GetService("ReplicatedStorage")

local SPECS = {
	-- name, id, blade length, grip length, guard size, two-handed, dual, blade colour
	{"Katana", 0, 3.0, 0.9, 0.5, true, false, Color3.fromRGB(205, 210, 218)},
	{"KatanaDual", 1, 3.0, 0.8, 0.45, false, true, Color3.fromRGB(205, 210, 218)},
	{"KatanaIai", 2, 3.0, 0.9, 0.5, true, false, Color3.fromRGB(215, 215, 225)},
	{"Tachi", 3, 3.35, 1.0, 0.55, true, false, Color3.fromRGB(195, 200, 210)},
	{"TachiOneHand", 4, 3.35, 0.8, 0.55, false, false, Color3.fromRGB(195, 200, 210)},
	{"Tanto", 5, 1.1, 0.45, 0.3, false, false, Color3.fromRGB(210, 210, 215)},   -- GUESS: tanto length
}
local GUARD_Z = -0.2      -- guard sits just in front of the right hand

local function part(name, size, cf, color, material, shape)
	local p = Instance.new("Part")
	p.Name, p.Size, p.CFrame, p.Color = name, size, cf, color
	p.Material = material or Enum.Material.SmoothPlastic
	if shape then p.Shape = shape end
	p.Anchored, p.CanCollide, p.CanTouch, p.CanQuery = true, false, false, false
	p.CastShadow = true
	return p
end

local old = RS:FindFirstChild("Blades")
if old then old:Destroy() end
local folder = Instance.new("Folder")
folder.Name = "Blades"

for _, s in ipairs(SPECS) do
	local name, id, L, grip, guard, twoHanded, dual, steel = table.unpack(s)
	local m = Instance.new("Model")
	m.Name = name
	-- Handle: from the guard back to the pommel (+Z)
	local hz = GUARD_Z + grip / 2
	local detailed = STYLE == "detailed"
	local handle = part("Handle", Vector3.new(0.17, 0.17, grip), CFrame.new(0, 0, hz),
		detailed and Color3.fromRGB(226, 220, 204) or Color3.fromRGB(35, 30, 30), Enum.Material.Fabric)
	handle.Parent = m
	local g = part("Guard", Vector3.new(0.06, guard, guard), CFrame.new(0, 0, GUARD_Z - 0.03) * CFrame.Angles(0, math.rad(90), 0),
		detailed and Color3.fromRGB(38, 36, 34) or Color3.fromRGB(60, 55, 45), Enum.Material.Metal, Enum.PartType.Cylinder)
	g.Parent = m
	local z0 = GUARD_Z - 0.06                                   -- where the steel starts
	local rise = detailed and SORI * L or 0
	local function along(t) return Vector3.new(0, 0.01 + rise * t * t, z0 - L * t) end   -- blade centre line
	if detailed then
		-- steel: segments along a gentle curve, tapering; the edge (-Y) gets a lighter line
		local N = math.max(4, math.floor(L * 3))
		for i = 0, N - 1 do
			local t0, t1 = i / N, (i + 1) / N
			local a, b = along(t0), along(t1)
			local w = 0.16 - 0.04 * (t0 + t1) / 2
			local len = (b - a).Magnitude + 0.01
			local cf = CFrame.lookAt((a + b) / 2, b, Vector3.yAxis)
			local seg = part(i == 0 and "Blade" or ("Blade" .. i), Vector3.new(0.04, w, len), cf, steel, Enum.Material.Metal)
			seg.Reflectance = 0.2
			seg.Parent = m
			local edge = part("Edge" .. i, Vector3.new(0.044, 0.035, len), cf * CFrame.new(0, -w / 2 + 0.017, 0),
				Color3.fromRGB(238, 240, 245), Enum.Material.Metal)
			edge.Reflectance = 0.35
			edge.Parent = m
		end
		-- point (kissaki): a short wedge closing the last segment toward the edge
		local tip = along(1)
		local dir = (along(1) - along(0.97)).Unit
		local k = Instance.new("WedgePart")
		k.Name, k.Size, k.Color, k.Material, k.Reflectance = "Kissaki", Vector3.new(0.04, 0.12, 0.16), steel, Enum.Material.Metal, 0.2
		k.CFrame = CFrame.lookAt(tip + dir * 0.08, tip + dir, Vector3.yAxis) * CFrame.Angles(0, math.pi, 0)
		k.Anchored, k.CanCollide, k.CanTouch, k.CanQuery = true, false, false, false
		k.Parent = m
		-- collar, wrap, pommel
		part("Habaki", Vector3.new(0.08, 0.2, 0.1), CFrame.new(0, 0.01, z0 + 0.02), Color3.fromRGB(176, 140, 70), Enum.Material.Metal).Parent = m
		local wraps = math.max(2, math.floor(grip / 0.16))
		for i = 1, wraps do
			local z = GUARD_Z + 0.06 + (i - 0.5) * (grip - 0.16) / wraps
			for _, sx in ipairs({1, -1}) do
				part("Wrap", Vector3.new(0.19, 0.05, 0.13), CFrame.new(0, 0, z) * CFrame.Angles(math.rad(45) * sx, 0, 0),
					Color3.fromRGB(24, 24, 30), Enum.Material.Fabric).Parent = m
			end
		end
		part("Pommel", Vector3.new(0.2, 0.19, 0.08), CFrame.new(0, 0, GUARD_Z + grip + 0.02), Color3.fromRGB(38, 36, 34), Enum.Material.Metal).Parent = m
	else
		local blade = part("Blade", Vector3.new(0.05, 0.16, L), CFrame.new(0, 0.01, GUARD_Z - 0.06 - L / 2),
			steel, Enum.Material.Metal)
		blade.Reflectance = 0.15
		blade.Parent = m
	end
	local function att(n, pos)
		local a = Instance.new("Attachment")
		if typeof(pos) == "number" then pos = Vector3.new(0, 0, pos) end
		a.Name, a.Position, a.Parent = n, pos - Vector3.new(0, 0, hz), handle
		return a
	end
	att("Hilt", GUARD_Z - 0.06)
	att("Tip", detailed and along(1) or (GUARD_Z - 0.06 - L))
	att("LeftGrip", GUARD_Z + math.min(0.5, grip - 0.15))
	local a0, a1 = att("TrailA", detailed and along(0.35) or (GUARD_Z - 0.06 - 0.35 * L)), att("TrailB", detailed and along(1) or (GUARD_Z - 0.06 - L))
	local trail = Instance.new("Trail")
	trail.Attachment0, trail.Attachment1 = a0, a1
	trail.Lifetime, trail.MinLength = 0.12, 0
	trail.Color = ColorSequence.new(Color3.fromRGB(235, 40, 50))   -- GUESS: compare with the real trail
	trail.Transparency = NumberSequence.new(0.2, 1)
	trail.LightEmission = 0.3
	trail.Parent = handle
	if id == 5 then   -- TANTO OUTLINE on (CLAUDE.md fixed settings); GUESS: outline colour
		local h = Instance.new("Highlight")
		h.FillTransparency, h.OutlineTransparency = 1, 0
		h.OutlineColor = Color3.new(1, 1, 1)
		h.DepthMode = Enum.HighlightDepthMode.Occluded
		h.Parent = m
	end
	m.PrimaryPart = handle
	m.WorldPivot = CFrame.new()          -- right-hand grip point
	m:SetAttribute("BladeId", id)
	m:SetAttribute("TwoHanded", twoHanded)
	m:SetAttribute("Dual", dual)
	m:SetAttribute("Length", L)
	m.Parent = folder
end
folder.Parent = RS
return "built ReplicatedStorage.Blades: " .. #folder:GetChildren() .. " models"
