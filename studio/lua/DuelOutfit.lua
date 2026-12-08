-- ReplicatedStorage/DuelOutfit (ModuleScript). Dresses an R15 rig for the duel trainer: kimono top with
-- a contrasting collar, obi (sash), wide sleeves, flared hakama trousers, and hair / a headband / a hood.
-- Generic clothing built from plain parts (design 13: own look, nothing copied from the game). Colours are
-- random per fighter from a dark palette (your footage: mostly black / navy / charcoal fighters).
-- Shells sit nearly flush (your 4 Dec recording: the fighters' clothes lie flat on blocky bodies), so
-- the silhouette keeps the classic proportions; only the collar, obi and a slight hakama flare stand out.
--
-- Every piece: a child of the body part it sits on, welded to it, Massless, no collision, no queries,
-- attribute Cloth = true. DuelFighter leaves Cloth parts out of the hit list (cuts land on the body),
-- ghosts them with your body, hides them with a severed limb and drops them with the falling piece.
--
-- LOOK (7 Dec 2026): "catalogue" = the mix of outfits and head items in the game's shop
-- (ReplicatedStorage.Cosmetics, from assets/cosmetics.json): plain bodies (Gi), robes, and armour with
-- plates, shoulder guards and a plated skirt; bare heads, scarves, wide straw hats, hoods, glasses,
-- helmets with or without crests / face masks, half and full masks (some with horns, ears or a nose),
-- and a pumpkin head. Generic plain-part shapes in the shop's colours. "plain" = the earlier robe-only
-- look, unchanged (same seed, same clothes). Falls back to "plain" if Cosmetics isn't installed.
local O = {}
local LOOK = "catalogue"
local Cos
if LOOK == "catalogue" then
	local m = game:GetService("ReplicatedStorage"):WaitForChild("Cosmetics", 5)
	if m then Cos = require(m) else warn("DuelOutfit: ReplicatedStorage.Cosmetics missing: plain look") end
end

local DARK = {Color3.fromRGB(18, 18, 22), Color3.fromRGB(18, 18, 22), Color3.fromRGB(24, 26, 44), Color3.fromRGB(24, 26, 44),
	Color3.fromRGB(46, 46, 52), Color3.fromRGB(38, 42, 82), Color3.fromRGB(86, 20, 26), Color3.fromRGB(60, 48, 38)}
local LIGHT = {Color3.fromRGB(226, 222, 212), Color3.fromRGB(150, 150, 156), Color3.fromRGB(196, 186, 160)}
local HAKAMA = {Color3.fromRGB(20, 20, 24), Color3.fromRGB(46, 46, 52), Color3.fromRGB(30, 34, 60),
	Color3.fromRGB(118, 118, 124), Color3.fromRGB(64, 50, 40)}
local HAIR = {Color3.fromRGB(14, 12, 12), Color3.fromRGB(30, 22, 18), Color3.fromRGB(58, 36, 24)}

local function pick(rng, t) return t[rng:NextInteger(1, #t)] end

local function piece(host, name, size, offset, color, material, shape)
	local p = Instance.new("Part")
	p.Name, p.Size, p.Color = name, size, color
	p.Material = material or Enum.Material.Fabric
	if shape then p.Shape = shape end
	p.CanCollide, p.CanQuery, p.CanTouch, p.Massless, p.Anchored = false, false, false, true, false
	p.CastShadow = true
	p.CFrame = host.CFrame * offset
	p:SetAttribute("Cloth", true)
	local w = Instance.new("WeldConstraint")
	w.Part0, w.Part1, w.Parent = host, p, p
	p.Parent = host
	return p
end

-- kimono top, collar, obi, sleeves and hakama on an R15 rig (the earlier look; armour goes over it)
local function robe(rig, top, trim, obi, pants)
	local function bp(n) return rig:FindFirstChild(n) end
	local ut, lt = bp("UpperTorso"), bp("LowerTorso")
	-- kimono top: a shell over the upper torso, the collar as a V of two strips on the chest
	local s = ut.Size
	piece(ut, "Kimono", s + Vector3.new(0.04, 0.02, 0.04), CFrame.new(0, -0.01, 0), top)
	for _, sx in ipairs({1, -1}) do
		piece(ut, "Collar", Vector3.new(0.16, s.Y * 0.85, 0.04),
			CFrame.new(sx * s.X * 0.13, 0.02, -s.Z / 2 - 0.035) * CFrame.Angles(0, 0, sx * math.rad(24)), trim, Enum.Material.SmoothPlastic)
	end
	-- obi at the waist, hakama hips
	local l = lt.Size
	piece(lt, "Hakama", l + Vector3.new(0.06, 0.02, 0.06), CFrame.new(0, -0.01, 0), pants)
	piece(lt, "Obi", Vector3.new(l.X + 0.1, 0.28, l.Z + 0.1), CFrame.new(0, l.Y / 2 - 0.05, 0), obi)

	-- wide sleeves hanging from the upper arms
	for _, side in ipairs({"Left", "Right"}) do
		local ua = bp(side .. "UpperArm")
		if ua then
			local a = ua.Size
			piece(ua, "Sleeve", Vector3.new(a.X + 0.06, a.Y + 0.04, a.Z + 0.1), CFrame.new(0, -0.02, 0.02), top)
		end
		-- hakama legs: a shell on the thigh, a wide flared one on the shin with two pleat lines
		local ul, ll = bp(side .. "UpperLeg"), bp(side .. "LowerLeg")
		if ul then
			local u = ul.Size
			piece(ul, "HakamaLeg", Vector3.new(u.X + 0.06, u.Y + 0.04, u.Z + 0.06), CFrame.new(0, 0.01, 0), pants)
		end
		if ll then
			local d = ll.Size
			piece(ll, "HakamaHem", Vector3.new(d.X + 0.16, d.Y + 0.06, d.Z + 0.18), CFrame.new(0, -0.03, 0), pants)
			for _, px in ipairs({-0.12, 0.12}) do
				piece(ll, "Pleat", Vector3.new(0.03, d.Y + 0.04, 0.03), CFrame.new(px, -0.03, -(d.Z + 0.18) / 2 - 0.005),
					pants:Lerp(Color3.new(0, 0, 0), 0.45), Enum.Material.SmoothPlastic)
			end
		end
	end
end

-- head: hair with a topknot, a headband, or a hood (the earlier look). r: a number in [0, 1)
local function oldHead(head, rng, r)
	local h = head.Size
	if r < 0.22 then
		piece(head, "Hood", h + Vector3.new(0.08, 0.06, 0.08), CFrame.new(0, 0.02, 0.01), pick(rng, DARK))
		piece(head, "Mask", Vector3.new(h.X * 0.9, h.Y * 0.4, 0.04), CFrame.new(0, -h.Y * 0.2, -h.Z / 2 - 0.05), pick(rng, DARK))
	else
		local hair = pick(rng, HAIR)
		piece(head, "Hair", Vector3.new(h.X + 0.04, h.Y * 0.3, h.Z + 0.04), CFrame.new(0, h.Y * 0.36, 0.02), hair, Enum.Material.SmoothPlastic)
		piece(head, "HairBack", Vector3.new(h.X + 0.04, h.Y * 0.55, 0.08), CFrame.new(0, h.Y * 0.12, h.Z / 2), hair, Enum.Material.SmoothPlastic)
		piece(head, "Topknot", Vector3.new(0.28, 0.18, 0.18), CFrame.new(0, h.Y * 0.56, 0.12) * CFrame.Angles(0, 0, math.rad(90)),
			hair, Enum.Material.SmoothPlastic, Enum.PartType.Cylinder)
		if r < 0.55 then
			piece(head, "Headband", Vector3.new(h.X + 0.06, 0.12, h.Z + 0.06), CFrame.new(0, h.Y * 0.18, 0),
				rng:NextNumber() < 0.5 and Color3.fromRGB(230, 228, 220) or Color3.fromRGB(150, 20, 26), Enum.Material.Fabric)
		end
	end
end

-- catalogue look ---------------------------------------------------------------------------------
local function helmet(head, rng, col)
	local h = head.Size
	piece(head, "Helmet", Vector3.new(h.X + 0.14, h.Y * 0.45, h.Z + 0.14), CFrame.new(0, h.Y * 0.33, 0), col, Enum.Material.Metal)
	-- neck guard: flared plates round the back and sides, below the bowl
	piece(head, "NeckGuard", Vector3.new(h.X + 0.45, h.Y * 0.32, h.Z * 0.55 + 0.25), CFrame.new(0, h.Y * 0.05, h.Z * 0.28), col, Enum.Material.Metal)
	for _, sx in ipairs({1, -1}) do         -- small turned-back flaps at the front corners
		piece(head, "Flap", Vector3.new(0.06, h.Y * 0.3, 0.3), CFrame.new(sx * (h.X / 2 + 0.2), h.Y * 0.18, -h.Z * 0.3)
			* CFrame.Angles(0, sx * math.rad(35), 0), col, Enum.Material.Metal)
	end
end

local function crest(head, rng)
	local h = head.Size
	local col = Cos.pick(rng, Cos.CREST_COLOURS)
	for _, sx in ipairs({1, -1}) do         -- a V of two thin plates over the brow
		piece(head, "Crest", Vector3.new(0.05, h.Y * 0.8, 0.12), CFrame.new(sx * h.X * 0.2, h.Y * 0.85, -h.Z * 0.45)
			* CFrame.Angles(0, 0, -sx * math.rad(25)), col, Enum.Material.Metal)
	end
end

local function horns(head, col, long)
	local h = head.Size
	for _, sx in ipairs({1, -1}) do
		piece(head, "Horn", Vector3.new(0.12, long and h.Y * 0.7 or h.Y * 0.4, 0.12), CFrame.new(sx * h.X * 0.32, h.Y * (long and 0.75 or 0.6), -h.Z * 0.1)
			* CFrame.Angles(0, 0, -sx * math.rad(20)), col, Enum.Material.SmoothPlastic)
	end
end

local function faceMask(head, col, name, height, y)
	local h = head.Size
	return piece(head, name, Vector3.new(h.X * 0.94, h.Y * height, 0.08), CFrame.new(0, h.Y * y, -h.Z / 2 - 0.045), col, Enum.Material.SmoothPlastic)
end

local function teeth(head, y)
	local h = head.Size
	piece(head, "Teeth", Vector3.new(h.X * 0.5, 0.07, 0.03), CFrame.new(0, h.Y * y, -h.Z / 2 - 0.1), Cos.MASK_COLOURS.white, Enum.Material.SmoothPlastic)
end

local function catalogueHead(head, rng)
	local h = head.Size
	local shape = Cos.pickWeighted(rng, Cos.HEAD_SHAPES)
	local M = Cos.MASK_COLOURS
	if shape == "bare" then
		oldHead(head, rng, rng:NextNumber(0.22, 1))         -- hair, sometimes a headband (no hood)
	elseif shape == "scarf" then
		oldHead(head, rng, 0.99)
		piece(head, "Scarf", Vector3.new(h.X + 0.12, h.Y * 0.38, h.Z + 0.12), CFrame.new(0, -h.Y * 0.36, 0), M.black)
	elseif shape == "wide_hat" then                       -- wide flat cone: a big disc and a low crown
		local straw = Color3.fromRGB(196, 160, 90)
		piece(head, "HatBrim", Vector3.new(0.1, h.X * 2.6, h.X * 2.6), CFrame.new(0, h.Y * 0.6, 0) * CFrame.Angles(0, 0, math.rad(90)),
			straw, Enum.Material.Fabric, Enum.PartType.Cylinder)
		piece(head, "HatCrown", Vector3.new(0.3, h.X * 1.3, h.X * 1.3), CFrame.new(0, h.Y * 0.75, 0) * CFrame.Angles(0, 0, math.rad(90)),
			straw, Enum.Material.Fabric, Enum.PartType.Cylinder)
	elseif shape == "hood" then
		oldHead(head, rng, 0)                               -- hood + lower mask
	elseif shape == "glasses" then
		oldHead(head, rng, 0.99)
		piece(head, "Glasses", Vector3.new(h.X * 0.8, 0.08, 0.04), CFrame.new(0, h.Y * 0.08, -h.Z / 2 - 0.03), M.black, Enum.Material.SmoothPlastic)
	elseif shape == "helmet" or shape == "helmet_crest" or shape == "helmet_face" then
		helmet(head, rng, Cos.pick(rng, Cos.HELMET_COLOURS))
		if shape == "helmet_crest" or (shape == "helmet_face" and rng:NextNumber() < 0.5) then crest(head, rng) end
		if shape == "helmet_face" then
			local col = Cos.pick(rng, {M.red, M.skull, M.green})
			faceMask(head, col, "FaceMask", 0.62, -0.14)
			if col ~= M.green then teeth(head, -0.3) end
			if rng:NextNumber() < 0.4 then horns(head, M.white, false) end
		end
	elseif shape == "lower_mask" then
		oldHead(head, rng, 0.99)
		faceMask(head, rng:NextNumber() < 0.5 and M.red or M.black, "Menpo", 0.42, -0.24)
		teeth(head, -0.2)
	elseif shape == "half_mask" then
		oldHead(head, rng, 0.99)
		local sx = rng:NextNumber() < 0.5 and 1 or -1
		piece(head, "HalfMask", Vector3.new(h.X * 0.48, h.Y * 0.85, 0.07), CFrame.new(sx * h.X * 0.23, 0, -h.Z / 2 - 0.04),
			rng:NextNumber() < 0.5 and M.black or M.white, Enum.Material.SmoothPlastic)
	elseif shape == "full_mask" then
		oldHead(head, rng, 0.99)
		local kind = rng:NextInteger(1, 4)                  -- horned red / red with a nose / white / white with ears
		local col = (kind <= 2) and M.red or M.white
		faceMask(head, col, "FullMask", 0.9, 0)
		if kind == 1 then horns(head, M.white, true); teeth(head, -0.3)
		elseif kind == 2 then
			piece(head, "Nose", Vector3.new(0.12, 0.12, 0.45), CFrame.new(0, 0, -h.Z / 2 - 0.3), M.red, Enum.Material.SmoothPlastic)
		elseif kind == 4 then
			for _, sx in ipairs({1, -1}) do
				piece(head, "Ear", Vector3.new(0.08, 0.35, 0.25), CFrame.new(sx * h.X * 0.3, h.Y * 0.62, -h.Z * 0.2), M.white, Enum.Material.SmoothPlastic)
			end
		end
	else -- pumpkin: a ball bigger than the head, round it
		piece(head, "Pumpkin", Vector3.new(h.X * 1.5, h.X * 1.5, h.X * 1.5), CFrame.new(0, 0.05, 0),
			Color3.fromRGB(214, 110, 30), Enum.Material.SmoothPlastic, Enum.PartType.Ball)
	end
end

local function armour(rig, rng, sc)
	local main, second, trim = sc[1], sc[2], sc[3]
	robe(rig, second, trim, second, second)
	local function bp(n) return rig:FindFirstChild(n) end
	local ut, lt = bp("UpperTorso"), bp("LowerTorso")
	local s, l = ut.Size, lt.Size
	piece(ut, "Cuirass", s + Vector3.new(0.16, -0.08, 0.18), CFrame.new(0, -0.04, 0), main, Enum.Material.SmoothPlastic)
	for i = 1, 2 do                       -- lacing lines across the front plate
		piece(ut, "Lacing", Vector3.new(s.X + 0.18, 0.04, 0.03), CFrame.new(0, -s.Y * 0.1 * i, -(s.Z + 0.18) / 2 - 0.01),
			trim, Enum.Material.Fabric)
	end
	for _, side in ipairs({"Left", "Right"}) do
		local ua = bp(side .. "UpperArm")
		if ua then                         -- shoulder guard: a flat plate standing out from the arm
			local a = ua.Size
			local sx = side == "Left" and -1 or 1
			piece(ua, "Sode", Vector3.new(0.12, a.Y * 0.75, a.Z + 0.35), CFrame.new(sx * (a.X / 2 + 0.08), a.Y * 0.08, 0), main, Enum.Material.SmoothPlastic)
		end
		local ll = bp(side .. "LowerLeg")
		if ll and rng:NextNumber() < 0.5 then
			local d = ll.Size
			piece(ll, "Shin", Vector3.new(d.X * 0.8, d.Y * 0.6, 0.06), CFrame.new(0, 0, -(d.Z + 0.18) / 2 - 0.04), main, Enum.Material.Metal)
		end
	end
	-- plated skirt: front, back and side plates hanging from the waist
	for _, z in ipairs({-1, 1}) do
		piece(lt, "Kusazuri", Vector3.new(l.X + 0.24, 0.75, 0.08), CFrame.new(0, -l.Y / 2 - 0.2, z * (l.Z / 2 + 0.1)), main, Enum.Material.SmoothPlastic)
	end
	for _, x in ipairs({-1, 1}) do
		piece(lt, "Kusazuri", Vector3.new(0.08, 0.75, l.Z + 0.24), CFrame.new(x * (l.X / 2 + 0.1), -l.Y / 2 - 0.2, 0), main, Enum.Material.SmoothPlastic)
	end
end

-- rig: R15 model; seed: number (same seed = same clothes)
function O.dress(rig, seed)
	if rig:GetAttribute("Dressed") then return end
	local rng = Random.new(seed or os.clock() * 1000)
	local head = rig:FindFirstChild("Head")
	if not (rig:FindFirstChild("UpperTorso") and rig:FindFirstChild("LowerTorso") and head) then return end
	if Cos then
		local shape = Cos.pickWeighted(rng, Cos.OUTFIT_SHAPES)
		if shape == "robe" then
			local sc = Cos.pick(rng, Cos.ROBE_SCHEMES)
			robe(rig, sc[1], sc[3], sc[2], sc[2])
		elseif shape == "armour" then
			armour(rig, rng, Cos.pick(rng, Cos.ARMOUR_SCHEMES))
		end                                 -- "plain": no clothes, the body colours show (Gi)
		catalogueHead(head, rng)
		rig:SetAttribute("Look", shape)
	else
		local top, trim, obi = pick(rng, DARK), pick(rng, LIGHT), pick(rng, DARK)
		local pants = pick(rng, HAKAMA)
		if rng:NextNumber() < 0.25 then top, trim = pick(rng, LIGHT), pick(rng, DARK) end   -- some light kimonos
		robe(rig, top, trim, obi, pants)
		oldHead(head, rng, rng:NextNumber())
	end
	rig:SetAttribute("Dressed", true)
end

-- every Cloth part of a rig (for ghosting your own body)
function O.parts(rig)
	local out = {}
	for _, d in ipairs(rig:GetDescendants()) do
		if d:IsA("BasePart") and d:GetAttribute("Cloth") then table.insert(out, d) end
	end
	return out
end

return O
