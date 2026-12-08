-- InstallFromDisk (Prompt 9): copies the Luau files from the repo into the open place, so Studio
-- always runs exactly what is in studio/lua/. Start the file server first:
--     .venv-lab\Scripts\python studio\serve_lua.py
-- then paste this whole file into Studio's Command Bar (View > Command Bar) and press Enter.
-- It only creates or replaces the scripts listed in TARGETS; nothing else in the place is touched.
-- Duel trainer: the Duel* modules, DuelClient and ModeServer (they do nothing unless workspace
-- attribute AkaMode = "Duel"). The arenas are built separately by WorldBuilder.lua (Edit mode).
local HS = game:GetService("HttpService")
local BASE = "http://127.0.0.1:34999/"
local TARGETS = {
	{"SynthCode.lua", game:GetService("ReplicatedStorage"), "SynthCode", "ModuleScript"},
	{"Cosmetics.lua", game:GetService("ReplicatedStorage"), "Cosmetics", "ModuleScript"},
	{"SwingLibrary.lua", game:GetService("ReplicatedStorage"), "SwingLibrary", "ModuleScript"},
	{"OutfitBuilder.lua", game:GetService("ServerScriptService"), "OutfitBuilder", "Script"},
	{"LabelKit.lua", game:GetService("ReplicatedStorage"), "LabelKit", "ModuleScript"},
	{"SynthDriver.lua", game:GetService("StarterPlayer"):WaitForChild("StarterPlayerScripts"), "SynthDriver", "LocalScript"},
	{"DuelConfig.lua", game:GetService("ReplicatedStorage"), "DuelConfig", "ModuleScript"},
	{"DuelOutfit.lua", game:GetService("ReplicatedStorage"), "DuelOutfit", "ModuleScript"},
	{"DuelFighter.lua", game:GetService("ReplicatedStorage"), "DuelFighter", "ModuleScript"},
	{"DuelCombat.lua", game:GetService("ReplicatedStorage"), "DuelCombat", "ModuleScript"},
	{"DuelBot.lua", game:GetService("ReplicatedStorage"), "DuelBot", "ModuleScript"},
	{"DuelHud.lua", game:GetService("ReplicatedStorage"), "DuelHud", "ModuleScript"},
	{"DuelClient.lua", game:GetService("StarterPlayer"):WaitForChild("StarterPlayerScripts"), "DuelClient", "LocalScript"},
	{"ModeServer.lua", game:GetService("ServerScriptService"), "ModeServer", "Script"},
}
local done = {}
for _, t in ipairs(TARGETS) do
	local file, parent, name, class = table.unpack(t)
	local src = HS:GetAsync(BASE .. file, true)
	local s = parent:FindFirstChild(name)
	if s and s.ClassName ~= class then error(parent.Name .. "." .. name .. " exists but is a " .. s.ClassName) end
	if not s then
		s = Instance.new(class); s.Name = name; s.Parent = parent
	end
	s.Source = src
	table.insert(done, ("%s.%s (%d bytes)"):format(parent.Name, name, #src))
end
print("InstallFromDisk: " .. table.concat(done, ", "))
return table.concat(done, ", ")
