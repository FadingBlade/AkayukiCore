-- REFERENCE CODE from docs/akayuki_design.md. Status: Luau for Roblox Studio; NOT run (no Studio here) - see doc 13.7 checks
-- ServerScriptService/OutfitBuilder
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local rng = Random.new(7)

local SHIRTS = { --[[ catalog shirt IDs ]] }
local PANTS = { --[[ catalog pants IDs ]] }
local HAIR = { --[[ hair accessory IDs ]] }
local HATS = { --[[ hat / mask accessory IDs, optional ]] }

local folder = Instance.new("Folder"); folder.Name = "Outfits"; folder.Parent = RS
local function pick(t) return #t > 0 and t[rng:NextInteger(1, #t)] or 0 end

for i = 1, 40 do
    local d = Instance.new("HumanoidDescription")
    local skin = Color3.fromHSV(rng:NextNumber(0.03, 0.1), rng:NextNumber(0.2, 0.6), rng:NextNumber(0.35, 1))
    d.HeadColor, d.TorsoColor = skin, skin
    d.LeftArmColor, d.RightArmColor, d.LeftLegColor, d.RightLegColor = skin, skin, skin, skin
    d.Shirt, d.Pants = pick(SHIRTS), pick(PANTS)
    d.HairAccessory = tostring(pick(HAIR))
    if rng:NextNumber() < 0.4 then d.HatAccessory = tostring(pick(HATS)) end
    local ok, model = pcall(Players.CreateHumanoidModelFromDescription, Players, d, Enum.HumanoidRigType.R15)
    if ok then model.Name = "Fighter" .. i; model.Parent = folder end
end
