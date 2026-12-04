-- ServerScriptService/ModeServer (Script). Gives you a fighter body in Duel mode.
-- workspace attribute AkaMode: "Synth" (default: no character, SynthDriver films bot clips) or "Duel"
-- (the duel trainer: you play). Players.CharacterAutoLoads stays false for Synth, so in Duel mode this
-- script makes the character itself: a clone of one of the R15 outfits (your own avatar might be R6,
-- and the trainer needs R15 arm parts for the blade IK). Respawns it if it falls out of the world.
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
if (workspace:GetAttribute("AkaMode") or "Synth") ~= "Duel" then return end

local outfits = RS:WaitForChild("Outfits", 60)
while outfits and not outfits:GetAttribute("Ready") do task.wait(0.1) end
local rng = Random.new()

local function spawnAt()
	local arenas = workspace:FindFirstChild("Arenas")
	local list = arenas and arenas:GetChildren() or {}
	table.sort(list, function(a, b) return a.Name < b.Name end)
	local s = list[1] and list[1]:FindFirstChild("SpawnA", true)
	return s and CFrame.new(s.Position + Vector3.new(0, 4, 0)) or CFrame.new(0, 10, 0)
end

local function give(player)
	if not outfits or #outfits:GetChildren() == 0 then
		warn("ModeServer: no outfits; using LoadCharacter (needs an R15 avatar)")
		player:LoadCharacter()
		return
	end
	local list = outfits:GetChildren()
	local char = list[rng:NextInteger(1, #list)]:Clone()
	char.Name = player.Name
	local hum = char:FindFirstChildOfClass("Humanoid")
	hum.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.None
	char:PivotTo(spawnAt())
	char.Parent = workspace
	player.Character = char
	local root = char:FindFirstChild("HumanoidRootPart")
	if root then pcall(root.SetNetworkOwner, root, player) end
	hum.Died:Connect(function()
		task.wait(2)
		if player.Parent then give(player) end
	end)
end

Players.PlayerAdded:Connect(give)
for _, p in ipairs(Players:GetPlayers()) do task.spawn(give, p) end
