-- ReplicatedStorage/Cosmetics (ModuleScript). The range of looks fighters and blades have in the game
-- (assets/cosmetics.json, from the shop screens, 7 Dec 2026, v1.4.6), for the Studio look-alikes:
--   * PALETTE: the 20 body colours (exact swatch values), used by OutfitBuilder per body part.
--   * OUTFIT_SHAPES / HEAD_SHAPES: how often each kind of outfit and head item appears in the shop
--     (one per catalogue item), with generic colour schemes. DuelOutfit builds plain-part look-alikes.
--   * KATANA_SKINS / TACHI_SKINS: blade colours; skinBlade() recolours a BladeBuilder blade.
-- Generic shapes and colours only: nothing is copied or extracted from Akayuki (studio/CHECKLIST.md).
-- tests/verify/t31_cosmetics.py checks that this file agrees with assets/cosmetics.json.
local C = {}

local function rgb(r, g, b) return Color3.fromRGB(r, g, b) end

-- the 20 body colours, index 0-19 in the json = 1-20 here
C.PALETTE = {
	rgb(245, 222, 196), rgb(234, 200, 160), rgb(214, 170, 128), rgb(180, 132, 92), rgb(138, 94, 62),
	rgb(92, 62, 44), rgb(38, 48, 82), rgb(24, 30, 52), rgb(30, 30, 34), rgb(44, 44, 50),
	rgb(88, 96, 108), rgb(150, 148, 144), rgb(206, 198, 182), rgb(70, 52, 40), rgb(150, 112, 56),
	rgb(46, 72, 60), rgb(92, 104, 64), rgb(130, 30, 36), rgb(74, 44, 70), rgb(140, 70, 44),
}
C.SKIN_TONES = 6          -- the first 6 swatches are skin tones

-- one entry per shop item of that shape (so the mix follows the shop: 1 plain, 3 robes, 6 armours)
C.OUTFIT_SHAPES = {plain = 1, robe = 3, armour = 6}
C.HEAD_SHAPES = {bare = 1, scarf = 1, wide_hat = 1, hood = 1, glasses = 1, helmet = 4, lower_mask = 2,
	half_mask = 2, helmet_crest = 4, helmet_face = 3, full_mask = 4, pumpkin = 1}

-- colour schemes read by eye from the shop pictures: {main, second, trim}
C.ROBE_SCHEMES = {
	{rgb(20, 20, 24), rgb(20, 20, 24), rgb(200, 196, 186)},      -- black, light collar (Kimono)
	{rgb(14, 14, 16), rgb(14, 14, 16), rgb(40, 40, 44)},         -- almost all black (Hakama)
	{rgb(22, 20, 22), rgb(22, 20, 22), rgb(226, 222, 214)},      -- black, white trim (Shinobi)
}
C.ARMOUR_SCHEMES = {
	{rgb(96, 18, 22), rgb(40, 14, 16), rgb(150, 120, 60)},      -- dark red plates (Yoroi)
	{rgb(30, 26, 28), rgb(110, 24, 28), rgb(60, 56, 50)},       -- dark, dull red plates (Oni Yoroi)
	{rgb(150, 26, 32), rgb(22, 20, 22), rgb(170, 140, 70)},     -- red and black (Aka Yoroi)
	{rgb(18, 18, 20), rgb(28, 28, 32), rgb(50, 50, 56)},        -- all black (Kuro Yoroi)
	{rgb(70, 86, 48), rgb(24, 26, 22), rgb(130, 120, 70)},      -- olive green and black (Green Samurai)
	{rgb(36, 42, 58), rgb(24, 26, 34), rgb(90, 96, 110)},       -- dark navy-grey (Kage Yoroi)
}
C.HELMET_COLOURS = {rgb(20, 20, 22), rgb(20, 20, 22), rgb(34, 52, 110), rgb(120, 24, 30),
	rgb(150, 152, 158), rgb(100, 40, 30), rgb(110, 112, 118)}
C.CREST_COLOURS = {rgb(196, 160, 60), rgb(220, 120, 40)}             -- gold, orange
C.MASK_COLOURS = {red = rgb(170, 28, 34), black = rgb(24, 22, 24), white = rgb(226, 222, 214),
	green = rgb(60, 90, 56), skull = rgb(140, 26, 30)}

-- blade skins: colour of the steel, of the edge line and of the grip wrap. rgb measured from the
-- shop pictures where the json has it; BY EYE where it doesn't (Blue Moon, Candy Cane, Evergreen).
-- style: solid / stripes (two colours alternating along the blade) / branch (pine needles)
C.KATANA_SKINS = {
	{name = "Forged", family = "red", color = rgb(142, 21, 27), edge = rgb(199, 31, 35), grip = rgb(24, 20, 20)},
	{name = "Blue Moon", family = "dark_blue", color = rgb(20, 28, 60), edge = rgb(40, 50, 90), grip = rgb(14, 14, 18)},   -- BY EYE
	{name = "Akayuki", family = "red", color = rgb(148, 24, 29), edge = rgb(210, 210, 214), grip = rgb(70, 16, 20)},
	{name = "Shoots and Leaves", family = "green", color = rgb(25, 139, 80), edge = rgb(98, 171, 130), grip = rgb(24, 22, 20)},
	{name = "Discombobulate", family = "purple", color = rgb(134, 79, 188), edge = rgb(220, 134, 224), grip = rgb(50, 50, 120)},
	{name = "Communiblade", family = "orange", color = rgb(188, 89, 51), edge = rgb(218, 120, 67), grip = rgb(30, 22, 20)},
	{name = "Candy Cane", family = "striped", style = "stripes", color = rgb(170, 30, 40), color2 = rgb(235, 232, 225),
		edge = nil, grip = rgb(30, 80, 50)},                                                                               -- BY EYE
}
C.TACHI_SKINS = {
	{name = "Forged", family = "steel", color = rgb(176, 178, 184), edge = rgb(213, 214, 217), grip = rgb(60, 40, 90)},
	{name = "Izanami's Woe", family = "red", color = rgb(254, 51, 33), edge = rgb(255, 121, 74), grip = rgb(70, 16, 20)},
	{name = "Evergreen", family = "branch", style = "branch", color = rgb(28, 60, 36), edge = rgb(36, 74, 44),
		grip = rgb(50, 36, 26), material = Enum.Material.Grass},                                                          -- BY EYE
}

function C.pickWeighted(rng, weights)
	local total, keys = 0, {}
	for k, w in pairs(weights) do table.insert(keys, k); total += w end
	table.sort(keys)                     -- pairs() order isn't fixed: sort so a seed gives the same pick
	local x = rng:NextNumber() * total
	for _, k in ipairs(keys) do
		x -= weights[k]
		if x <= 0 then return k end
	end
	return keys[#keys]
end

function C.pick(rng, t) return t[rng:NextInteger(1, #t)] end

-- six body colours from the palette. GUESS (no player statistics): heads mostly skin tones, arms
-- mostly match the torso, both legs mostly one colour (like your own: torso = arms, legs alike).
function C.bodyColours(rng)
	local P = C.PALETTE
	local head = rng:NextNumber() < 0.7 and P[rng:NextInteger(1, C.SKIN_TONES)] or C.pick(rng, P)
	local torso = C.pick(rng, P)
	local arm = rng:NextNumber() < 0.7 and torso or C.pick(rng, P)
	local leg = C.pick(rng, P)
	local leg2 = rng:NextNumber() < 0.85 and leg or C.pick(rng, P)
	return {head = head, torso = torso, left_arm = arm, right_arm = arm, left_leg = leg, right_leg = leg2}
end

-- BladeBuilder blade -> recoloured like a skin. bladeId: 0-2 katana family, 3-4 tachi family, 5 tanto
-- (no tanto skins in the shop: left as built). skin: a skin table to force one (dual blades: the same
-- skin twice), or nil to pick; with STEEL_SHARE the BladeBuilder steel stays as one more option.
-- Only colours / material change (plus needle parts for "branch"): the Hilt / Tip attachments, the
-- length and the grip point stay, so labels are unchanged. -> the skin table, or nil (steel kept)
C.STEEL_SHARE = 0.15          -- GUESS: share of blades left as plain BladeBuilder steel
function C.skinBlade(sword, bladeId, rng, skin)
	local list = (bladeId == 3 or bladeId == 4) and C.TACHI_SKINS or (bladeId <= 2 and C.KATANA_SKINS) or nil
	if list == nil then return nil end
	if skin == nil then
		if rng:NextNumber() < C.STEEL_SHARE then return nil end
		skin = C.pick(rng, list)
	end
	local steelParts = {}
	for _, p in ipairs(sword:GetChildren()) do
		if p:IsA("BasePart") then
			local n = p.Name
			local i = tonumber(n:match("%d+$")) or 0
			if n == "Blade" or n:match("^Blade%d+$") or n == "Kissaki" then
				p.Color = (skin.style == "stripes" and i % 2 == 1) and skin.color2 or skin.color
				p.Material = skin.material or Enum.Material.Metal
				if skin.style == "branch" then p.Reflectance = 0 end
				if n ~= "Kissaki" then table.insert(steelParts, p) end
			elseif n:match("^Edge%d+$") then
				if skin.style == "stripes" then
					p.Color = i % 2 == 1 and skin.color2 or skin.color
				else
					p.Color = skin.edge or skin.color
				end
				if skin.style == "branch" then p.Reflectance = 0; p.Material = skin.material end
			elseif n == "Wrap" and skin.grip then
				p.Color = skin.grip
			end
		end
	end
	if skin.style == "branch" then           -- needle tufts sticking out on both sides of each segment
		for _, seg in ipairs(steelParts) do
			for _, side in ipairs({1, -1}) do
				local t = Instance.new("Part")
				t.Name = "Needles"
				t.Size = Vector3.new(0.03, 0.3, math.max(0.1, seg.Size.Z * 0.8))
				t.CFrame = seg.CFrame * CFrame.new(0, side * 0.14, 0) * CFrame.Angles(side * math.rad(35), 0, 0)
				t.Color, t.Material = skin.color, skin.material or Enum.Material.Grass
				t.Anchored, t.CanCollide, t.CanTouch, t.CanQuery, t.Massless = true, false, false, false, true
				t.Parent = sword
			end
		end
	end
	sword:SetAttribute("Skin", skin.name)
	return skin
end

return C
