-- InstallFromDisk (Prompt 9): copies the Luau files from the repo into the open place, so Studio
-- always runs exactly what is in studio/lua/. Start the file server first:
--     .venv-lab\Scripts\python studio\serve_lua.py
-- then paste this whole file into Studio's Command Bar (View > Command Bar) and press Enter.
-- It only creates or replaces these four scripts; nothing else in the place is touched.
local HS = game:GetService("HttpService")
local BASE = "http://127.0.0.1:34999/"
local TARGETS = {
	{"SynthCode.lua", game:GetService("ReplicatedStorage"), "SynthCode", "ModuleScript"},
	{"SwingLibrary.lua", game:GetService("ReplicatedStorage"), "SwingLibrary", "ModuleScript"},
	{"OutfitBuilder.lua", game:GetService("ServerScriptService"), "OutfitBuilder", "Script"},
	{"SynthDriver.lua", game:GetService("StarterPlayer"):WaitForChild("StarterPlayerScripts"), "SynthDriver", "LocalScript"},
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
