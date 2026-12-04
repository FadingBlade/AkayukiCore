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
local O = {}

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

-- rig: R15 model; seed: number (same seed = same clothes)
function O.dress(rig, seed)
	if rig:GetAttribute("Dressed") then return end
	local rng = Random.new(seed or os.clock() * 1000)
	local top, trim, obi = pick(rng, DARK), pick(rng, LIGHT), pick(rng, DARK)
	local pants = pick(rng, HAKAMA)
	if rng:NextNumber() < 0.25 then top, trim = pick(rng, LIGHT), pick(rng, DARK) end   -- some light kimonos
	local function bp(n) return rig:FindFirstChild(n) end
	local ut, lt, head = bp("UpperTorso"), bp("LowerTorso"), bp("Head")
	if not (ut and lt and head) then return end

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

	-- head: hair with a topknot, a headband, or a hood
	local h = head.Size
	local r = rng:NextNumber()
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
