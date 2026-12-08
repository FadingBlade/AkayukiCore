-- ServerScriptService/OutfitBuilder (Script). Design 13.2, reviewed for Prompt 9.
-- Builds 40+ randomised R15 fighters in ReplicatedStorage.Outfits when Play starts.
-- CreateHumanoidModelFromDescription is server-only, so this is a Script, not a LocalScript.
--
-- Fill the ID lists with catalog items YOU pick (hair, hats/masks, kimonos, armour, plain clothes,
-- some Christmas items until 25 Dec: game notes 1.4.4). Generic catalog items only, nothing taken
-- from Akayuki. With empty lists you still get 40 rigs that differ only in skin and body scale.
--
-- Changes from the design version (review, 2 Dec 2026):
--  * empty lists: the design set HairAccessory = "0" and Shirt/Pants = 0, which can make every
--    CreateHumanoidModelFromDescription fail inside the pcall and leave Outfits EMPTY (SynthDriver
--    then errors in rng:NextInteger(1, 0)). Unset fields are now left at their defaults.
--  * the folder is filled first and parented last, with a Ready attribute, so the client never
--    sees a half-filled folder (SynthDriver waits for Ready).
--  * failures are counted and printed, not swallowed silently.
--  * body scale and a few colours vary too (more variety for the detector).
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local rng = Random.new(7)
local COUNT = 48
-- BODY (4 Dec 2026): "classic" = the blocky proportions the fighters have in your recording
-- (raw_20261204_181428: square torso, 1-stud limbs, default head; BodyTypeScale 0, ProportionScale 0,
-- all scales 1). "varied" = the earlier mix (default body type, height / width / depth varied).
local BODY = "classic"
-- COLOURS (7 Dec 2026): "game" = each body part gets one of the game's 20 body colours
-- (ReplicatedStorage.Cosmetics.PALETTE, from your shop screens; Gi fighters show exactly these).
-- "random" = the earlier random skin tone + random cloth colour. Falls back to "random" (with a warning)
-- if the Cosmetics module isn't installed.
local COLOURS = "game"
local Cosmetics
if COLOURS == "game" then
	local m = RS:WaitForChild("Cosmetics", 5)
	if m then Cosmetics = require(m) else warn("OutfitBuilder: ReplicatedStorage.Cosmetics missing: random colours") end
end

local SHIRTS = { --[[ catalog shirt IDs ]] }
local PANTS = { --[[ catalog pants IDs ]] }
local HAIR = { --[[ hair accessory IDs ]] }
local HATS = { --[[ hat / mask accessory IDs, optional ]] }
local FACE = { --[[ face accessory IDs, optional ]] }

local function pick(t) return #t > 0 and t[rng:NextInteger(1, #t)] or nil end

local old = RS:FindFirstChild("Outfits")
if old then old:Destroy() end
local folder = Instance.new("Folder")
folder.Name = "Outfits"

local made, failed = 0, 0
for i = 1, COUNT do
	local d = Instance.new("HumanoidDescription")
	if Cosmetics then
		local c = Cosmetics.bodyColours(rng)
		d.HeadColor, d.TorsoColor = c.head, c.torso
		d.LeftArmColor, d.RightArmColor, d.LeftLegColor, d.RightLegColor = c.left_arm, c.right_arm, c.left_leg, c.right_leg
	else
		local skin = Color3.fromHSV(rng:NextNumber(0.03, 0.1), rng:NextNumber(0.2, 0.6), rng:NextNumber(0.35, 1))
		d.HeadColor, d.TorsoColor = skin, skin
		d.LeftArmColor, d.RightArmColor, d.LeftLegColor, d.RightLegColor = skin, skin, skin, skin
		if rng:NextNumber() < 0.5 then      -- some fighters with dark / coloured clothes-like torso and legs
			local cloth = Color3.fromHSV(rng:NextNumber(), rng:NextNumber(0, 0.7), rng:NextNumber(0.1, 0.9))
			d.TorsoColor, d.LeftLegColor, d.RightLegColor = cloth, cloth, cloth
		end
	end
	if BODY == "classic" then
		d.BodyTypeScale, d.ProportionScale = 0, 0
		d.HeightScale, d.WidthScale, d.DepthScale, d.HeadScale = 1, 1, 1, 1
	else
		d.HeightScale = rng:NextNumber(0.95, 1.05)
		d.WidthScale = rng:NextNumber(0.9, 1.0)
		d.DepthScale = rng:NextNumber(0.9, 1.0)
	end
	local shirt, pants, hair = pick(SHIRTS), pick(PANTS), pick(HAIR)
	if shirt then d.Shirt = shirt end
	if pants then d.Pants = pants end
	if hair then d.HairAccessory = tostring(hair) end
	local hat, face = pick(HATS), pick(FACE)
	if hat and rng:NextNumber() < 0.4 then d.HatAccessory = tostring(hat) end
	if face and rng:NextNumber() < 0.3 then d.FaceAccessory = tostring(face) end
	local ok, model = pcall(Players.CreateHumanoidModelFromDescription, Players, d, Enum.HumanoidRigType.R15)
	if ok and model then
		model.Name = "Fighter" .. i
		local hum = model:FindFirstChildOfClass("Humanoid")
		if hum then
			hum.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.None   -- no name tag / health bar
			hum.HealthDisplayType = Enum.HumanoidHealthDisplayType.AlwaysOff
		end
		model.Parent = folder
		made += 1
	else
		failed += 1
		warn("OutfitBuilder: outfit " .. i .. " failed: " .. tostring(model))
	end
end
folder:SetAttribute("Ready", true)
folder.Parent = RS
print(("OutfitBuilder: %d outfits in ReplicatedStorage.Outfits, %d failed"):format(made, failed))
