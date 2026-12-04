-- ReplicatedStorage/DuelHud (ModuleScript). The duel trainer's screen: 20-segment blood bar with the
-- poise line above it and dash pills (same information as the game's HUD, own plain look), score
-- banner, event feed, centre messages, stagger vignette, the bot's next-cut cue, and the M menu.
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local Cfg = require(RS:WaitForChild("DuelConfig"))

local H = {}
H.__index = H

local function frame(parent, props)
	local f = Instance.new("Frame")
	f.BorderSizePixel = 0
	for k, v in pairs(props) do f[k] = v end
	f.Parent = parent
	return f
end

local function label(parent, props)
	local t = Instance.new("TextLabel")
	t.BackgroundTransparency, t.TextColor3, t.Font = 1, Color3.new(1, 1, 1), Enum.Font.GothamBold
	t.TextStrokeTransparency = 0.4
	for k, v in pairs(props) do t[k] = v end
	t.Parent = parent
	return t
end

local function button(parent, text, props, onClick)
	local b = Instance.new("TextButton")
	b.Text, b.Font, b.TextSize, b.TextColor3 = text, Enum.Font.GothamBold, 15, Color3.new(1, 1, 1)
	b.BackgroundColor3, b.BorderSizePixel, b.AutoButtonColor = Color3.fromRGB(45, 45, 52), 0, true
	for k, v in pairs(props) do b[k] = v end
	local c = Instance.new("UICorner"); c.CornerRadius = UDim.new(0, 6); c.Parent = b
	b.Parent = parent
	b.MouseButton1Click:Connect(onClick)
	return b
end

function H.new(settings, onStart)
	local self = setmetatable({}, H)
	self.settings = settings
	local gui = Instance.new("ScreenGui")
	gui.Name, gui.ResetOnSpawn, gui.IgnoreGuiInset, gui.DisplayOrder = "DuelHud", false, true, 10
	gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
	self.gui = gui

	-- blood bar (bottom centre), poise line above it, dash pills on the left
	local N = Cfg.BLOOD_SEGMENTS
	local bar = frame(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -28),
		Size = UDim2.fromOffset(N * 17, 16), BackgroundTransparency = 1})
	self.segs = {}
	for i = 1, N do
		self.segs[i] = frame(bar, {Position = UDim2.fromOffset((i - 1) * 17, 0), Size = UDim2.fromOffset(15, 16),
			BackgroundColor3 = Color3.fromRGB(200, 20, 30)})
	end
	local poiseBack = frame(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -48),
		Size = UDim2.fromOffset(N * 17 - 2, 4), BackgroundColor3 = Color3.fromRGB(40, 30, 20), BackgroundTransparency = 0.3})
	self.poise = frame(poiseBack, {Size = UDim2.fromScale(0, 1), BackgroundColor3 = Color3.fromRGB(255, 140, 20)})
	self.pills = {}
	for i = 1, 3 do
		self.pills[i] = frame(gui, {AnchorPoint = Vector2.new(1, 1),
			Position = UDim2.new(0.5, -(N * 17) / 2 - 10 - (i - 1) * 16, 1, -28),
			Size = UDim2.fromOffset(12, 16), BackgroundColor3 = Color3.fromRGB(120, 200, 255)})
	end
	self.bladeName = label(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -54),
		Size = UDim2.fromOffset(300, 18), TextSize = 13, Text = ""})

	-- score banner, event feed, centre text, hints
	self.banner = label(gui, {AnchorPoint = Vector2.new(0.5, 0), Position = UDim2.new(0.5, 0, 0, 12),
		Size = UDim2.fromOffset(520, 30), TextSize = 22, Text = ""})
	self.feed = {}
	for i = 1, 6 do
		self.feed[i] = label(gui, {AnchorPoint = Vector2.new(1, 0), Position = UDim2.new(1, -16, 0, 60 + (i - 1) * 22),
			Size = UDim2.fromOffset(420, 20), TextSize = 15, TextXAlignment = Enum.TextXAlignment.Right, Text = ""})
	end
	self.feedLines = {}
	self.center = label(gui, {AnchorPoint = Vector2.new(0.5, 0.5), Position = UDim2.fromScale(0.5, 0.38),
		Size = UDim2.fromOffset(700, 60), TextSize = 40, Text = ""})
	self.hint = label(gui, {AnchorPoint = Vector2.new(0, 1), Position = UDim2.new(0, 300, 1, -6),
		Size = UDim2.fromOffset(900, 18), TextSize = 12, TextXAlignment = Enum.TextXAlignment.Left,
		TextTransparency = 0.25, Text = "M menu  G bow / start  mouse = blade  hold LMB + swipe = draw-cut  LMB = thrust  "
		.. "E sheathe  X calm draw  Shift dash  F kick  Q lock-on  R wipe  Space jump"})
	self.vignette = frame(gui, {Size = UDim2.fromScale(1, 1), BackgroundColor3 = Color3.new(0, 0, 0),
		BackgroundTransparency = 1, ZIndex = 0})
	local grad = Instance.new("UIGradient")
	grad.Transparency = NumberSequence.new({NumberSequenceKeypoint.new(0, 0), NumberSequenceKeypoint.new(0.35, 1),
		NumberSequenceKeypoint.new(0.65, 1), NumberSequenceKeypoint.new(1, 0)})
	grad.Parent = self.vignette

	self:buildMenu(onStart)
	return self
end

function H:buildMenu(onStart)
	local s = self.settings
	local m = frame(self.gui, {AnchorPoint = Vector2.new(0.5, 0.5), Position = UDim2.fromScale(0.5, 0.5),
		Size = UDim2.fromOffset(640, 470), BackgroundColor3 = Color3.fromRGB(20, 20, 26), BackgroundTransparency = 0.08})
	local c = Instance.new("UICorner"); c.CornerRadius = UDim.new(0, 10); c.Parent = m
	self.menu = m
	label(m, {Position = UDim2.fromOffset(0, 10), Size = UDim2.new(1, 0, 0, 30), TextSize = 24,
		Text = "Duel trainer"})
	local y = 52
	local groups = {}
	local function row(title, key, options, names)
		label(m, {Position = UDim2.fromOffset(16, y), Size = UDim2.fromOffset(120, 26), TextSize = 14,
			TextXAlignment = Enum.TextXAlignment.Left, Text = title})
		groups[key] = {}
		local w = math.floor((640 - 150 - 10) / #options) - 6
		for i, opt in ipairs(options) do
			local b
			b = button(m, names and names[i] or tostring(opt), {Position = UDim2.fromOffset(140 + (i - 1) * (w + 6), y),
				Size = UDim2.fromOffset(w, 26), TextSize = 12}, function()
				s[key] = opt
				self:refreshMenu()
			end)
			groups[key][i] = {b = b, v = opt}
		end
		y += 34
	end
	local bladeNames = {"Katana", "Dual", "Iai", "Tachi", "Tachi 1H", "Tanto"}
	row("Your blade", "myBlade", Cfg.BLADE_ORDER, bladeNames)
	local botOpts = table.clone(Cfg.BLADE_ORDER); table.insert(botOpts, "random")
	local botNames = table.clone(bladeNames); table.insert(botNames, "Random")
	row("Bot blade", "botBlade", botOpts, botNames)
	row("Difficulty", "difficulty", {"Easy", "Normal", "Hard"})
	row("First to", "firstTo", {1, 3, 5, 10})
	row("Mode", "mode", {"you", "watch"}, {"You vs bot", "Bot vs bot (watch)"})
	row("Bot cue", "cue", {true, false}, {"Show next cut", "Off (live help off)"})
	row("Record labels", "record", {false, true}, {"Off", "Barcode on (synth_capture)"})
	self.arenaRowY = y
	self.groups = groups
	self.arenaButtons = {}
	button(m, "Start  (G)", {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -14),
		Size = UDim2.fromOffset(220, 38), BackgroundColor3 = Color3.fromRGB(150, 30, 35), TextSize = 18}, onStart)
end

function H:setArenas(names)
	local s, m = self.settings, self.menu
	label(m, {Position = UDim2.fromOffset(16, self.arenaRowY), Size = UDim2.fromOffset(120, 26), TextSize = 14,
		TextXAlignment = Enum.TextXAlignment.Left, Text = "Arena"})
	local opts = table.clone(names); table.insert(opts, "random")
	self.groups.arena = {}
	local w = math.floor((640 - 150 - 10) / #opts) - 6
	for i, n in ipairs(opts) do
		local short = n:gsub("^Arena%d+_", "")
		local b = button(m, short, {Position = UDim2.fromOffset(140 + (i - 1) * (w + 6), self.arenaRowY),
			Size = UDim2.fromOffset(w, 26), TextSize = 11}, function() s.arena = n; self:refreshMenu() end)
		self.groups.arena[i] = {b = b, v = n}
	end
	self:refreshMenu()
end

function H:refreshMenu()
	for key, list in pairs(self.groups) do
		for _, it in ipairs(list) do
			it.b.BackgroundColor3 = (self.settings[key] == it.v) and Color3.fromRGB(150, 30, 35) or Color3.fromRGB(45, 45, 52)
		end
	end
end

function H:showMenu(on) self.menu.Visible = on end

-- record mode: keep the game-like HUD (blood, poise, dashes, score) but hide the trainer's own text
function H:setRecord(on)
	self.hint.Visible = not on
	for _, l in ipairs(self.feed) do l.Visible = not on end
end

function H:event(text)
	if not text or text == "clash" then return end
	table.insert(self.feedLines, 1, text)
	while #self.feedLines > #self.feed do table.remove(self.feedLines) end
	for i, l in ipairs(self.feed) do l.Text = self.feedLines[i] or "" end
end

function H:update(f, score, msg)
	if f then
		local b = math.ceil(f.blood - 1e-6)
		for i, s in ipairs(self.segs) do
			s.BackgroundColor3 = i <= b and Color3.fromRGB(200, 20, 30) or Color3.fromRGB(45, 20, 22)
		end
		self.poise.Size = UDim2.fromScale(f.poise / 100, 1)
		for i, p in ipairs(self.pills) do
			p.Visible = i <= f.cfg.dashes
			p.BackgroundTransparency = i <= f.dashes and 0 or 0.75
		end
		local bleeding = next(f.cuts) ~= nil or f.grazes > 0
		self.bladeName.Text = f.key:gsub("_", " ") .. (f.sheathed and "  (sheathed)" or "") .. (bleeding and "  BLEEDING" or "")
		self.vignette.BackgroundTransparency = f:staggered() and 0.35 or 1
	end
	if score then self.banner.Text = score end
	if msg then self.center.Text = msg end
end

-- the bot's next-cut cue (PvE bots show where their next cut comes from, 1.4.3)
function H:cueOn(botRig)
	if self.cueGui then self.cueGui:Destroy() end
	local bb = Instance.new("BillboardGui")
	bb.Size, bb.StudsOffset, bb.AlwaysOnTop = UDim2.fromOffset(60, 60), Vector3.new(0, 3.2, 0), true
	bb.Adornee = botRig:FindFirstChild("Head")
	bb.Parent = self.gui
	self.cueLabel = label(bb, {Size = UDim2.fromScale(1, 1), TextSize = 42, Text = "",
		TextColor3 = Color3.fromRGB(255, 80, 80)})
	self.cueGui = bb
end

-- the bot faces you: its right side is on the left of your screen
local ARROW = {left = ">", right = "<", over = "^", low = "v"}
function H:cue(side, enabled)
	if self.cueLabel then self.cueLabel.Text = (enabled and side) and ARROW[side] or "" end
end

return H
