-- ReplicatedStorage/DuelHud (ModuleScript). The duel trainer's screen: 20-segment blood bar with the
-- poise line above it and dash pills (same information as the game's HUD, own plain look), score
-- banner, event feed, centre messages, stagger vignette, the bot's next-cut cue, and the M menu.
-- Also: the game's prompts over the bar ("Q lock on to draw", "E take hold of the sword", "calm draw")
-- and at the top ("Q lock on"), "Staggered" over the bar, a grey death screen with KILLED BY and the
-- score, the Tab board, and H to hide the HUD (the aim dot and the menu stay).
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

local FEED_NAME = Color3.fromRGB(235, 70, 110)          -- names in the feed and the top banner
local function esc(t) return (t:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;")) end
local function colourNames(text)
	local out = esc(text)
	for _, n in ipairs(Cfg.BOT_NAMES) do
		out = out:gsub("%f[%a]" .. n .. "%f[%A]", ('<font color="#EB466E">%s</font>'):format(n))
	end
	return out
end

-- layout follows the game's HUD in your footage, in its own plain look: 20 dark blood squares at the
-- bottom centre, the orange poise line and white dash bars above them, the opponent's name and poise at
-- the top, STREAK / BEST at the top right, the kill feed on the right, your aim dot
function H.new(settings, onStart)
	local self = setmetatable({}, H)
	self.settings = settings
	local gui = Instance.new("ScreenGui")
	gui.Name, gui.ResetOnSpawn, gui.IgnoreGuiInset, gui.DisplayOrder = "DuelHud", false, true, 10
	gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
	self.gui = gui
	local top = Instance.new("ScreenGui")                 -- aim dot and menu: still shown when H hides the HUD
	top.Name, top.ResetOnSpawn, top.IgnoreGuiInset, top.DisplayOrder = "DuelHudTop", false, true, 12
	top.Parent = gui.Parent
	self.top = top
	local vs = workspace.CurrentCamera.ViewportSize
	local u = math.max(0.5, vs.Y / 1440)                  -- 1 at 1440p
	self.u = u

	local N = Cfg.BLOOD_SEGMENTS
	local seg, gap = math.floor(36 * u), math.max(2, math.floor(5 * u))
	local barW = N * seg + (N - 1) * gap
	local bar = frame(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -math.floor(40 * u)),
		Size = UDim2.fromOffset(barW, seg), BackgroundTransparency = 1})
	self.segs = {}
	for i = 1, N do
		local f = frame(bar, {Position = UDim2.fromOffset((i - 1) * (seg + gap), 0), Size = UDim2.fromOffset(seg, seg),
			BackgroundColor3 = Color3.fromRGB(22, 22, 24)})
		local st = Instance.new("UIStroke"); st.Color, st.Thickness, st.Transparency = Color3.fromRGB(215, 215, 215), 1, 0.35
		st.Parent = f
		self.segs[i] = f
	end
	self.poise = frame(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -math.floor(40 * u) - seg - math.floor(8 * u)),
		Size = UDim2.fromOffset(0, math.max(2, math.floor(4 * u))), BackgroundColor3 = Color3.fromRGB(255, 150, 40)})
	self.poiseMax = barW * 0.45
	self.pills = {}
	local pw, ph = math.floor(44 * u), math.max(2, math.floor(5 * u))
	for i = 1, 3 do
		self.pills[i] = frame(gui, {AnchorPoint = Vector2.new(0.5, 1),
			Position = UDim2.new(0.5, (i - 2) * (pw + math.floor(12 * u)), 1, -math.floor(40 * u) - seg - math.floor(20 * u)),
			Size = UDim2.fromOffset(pw, ph), BackgroundColor3 = Color3.fromRGB(245, 245, 245)})
	end
	self.bladeName = label(gui, {AnchorPoint = Vector2.new(0, 1), Position = UDim2.new(0.5, barW / 2 + math.floor(14 * u), 1, -math.floor(40 * u)),
		Size = UDim2.fromOffset(400 * u, seg), TextSize = math.floor(22 * u), Font = Enum.Font.GothamMedium,
		TextXAlignment = Enum.TextXAlignment.Left, TextTransparency = 0.2, Text = ""})

	-- opponent at the top centre: name, poise line, round score under it
	self.foeName = label(gui, {AnchorPoint = Vector2.new(0.5, 0), Position = UDim2.new(0.5, 0, 0, math.floor(18 * u)),
		Size = UDim2.fromOffset(600 * u, 34 * u), TextSize = math.floor(30 * u), Font = Enum.Font.GothamMedium,
		TextColor3 = FEED_NAME, Text = ""})
	local fb = frame(gui, {AnchorPoint = Vector2.new(0.5, 0), Position = UDim2.new(0.5, 0, 0, math.floor(56 * u)),
		Size = UDim2.fromOffset(math.floor(260 * u), math.max(2, math.floor(4 * u))), BackgroundColor3 = Color3.fromRGB(90, 90, 95),
		BackgroundTransparency = 0.3})
	self.foePoise = frame(fb, {Size = UDim2.fromScale(0, 1), BackgroundColor3 = Color3.fromRGB(255, 150, 40)})
	self.foeBar = fb
	self.banner = label(gui, {AnchorPoint = Vector2.new(0.5, 0), Position = UDim2.new(0.5, 0, 0, math.floor(66 * u)),
		Size = UDim2.fromOffset(600 * u, 26 * u), TextSize = math.floor(20 * u), Font = Enum.Font.GothamMedium,
		TextTransparency = 0.15, Text = ""})

	-- STREAK / BEST, top right
	self.streakTitle = label(gui, {AnchorPoint = Vector2.new(1, 0), Position = UDim2.new(1, -math.floor(48 * u), 0, math.floor(140 * u)),
		Size = UDim2.fromOffset(200 * u, 26 * u), TextSize = math.floor(20 * u), Font = Enum.Font.Gotham,
		Text = "S T R E A K", TextStrokeTransparency = 1})
	self.streakNum = label(gui, {AnchorPoint = Vector2.new(1, 0), Position = UDim2.new(1, -math.floor(48 * u), 0, math.floor(168 * u)),
		Size = UDim2.fromOffset(200 * u, 100 * u), TextSize = math.floor(96 * u), Font = Enum.Font.Gotham,
		Text = "0", TextStrokeTransparency = 1})
	self.bestLine = frame(gui, {AnchorPoint = Vector2.new(1, 0), Position = UDim2.new(1, -math.floor(78 * u), 0, math.floor(272 * u)),
		Size = UDim2.fromOffset(math.floor(140 * u), 1), BackgroundColor3 = Color3.new(1, 1, 1), BackgroundTransparency = 0.3})
	self.best = label(gui, {AnchorPoint = Vector2.new(1, 0), Position = UDim2.new(1, -math.floor(48 * u), 0, math.floor(280 * u)),
		Size = UDim2.fromOffset(200 * u, 26 * u), TextSize = math.floor(20 * u), Font = Enum.Font.GothamMedium,
		Text = "BEST 0", TextStrokeTransparency = 1})

	-- kill feed, right side
	self.feed = {}
	for i = 1, 6 do
		self.feed[i] = label(gui, {AnchorPoint = Vector2.new(1, 0),
			Position = UDim2.new(1, -math.floor(48 * u), 0.36, (i - 1) * math.floor(40 * u)),
			Size = UDim2.fromOffset(900 * u, 36 * u), TextSize = math.floor(28 * u), Font = Enum.Font.GothamMedium,
			TextXAlignment = Enum.TextXAlignment.Right, RichText = true, Text = "", TextStrokeTransparency = 0.7})
	end
	self.feedLines = {}
	self.center = label(gui, {AnchorPoint = Vector2.new(0.5, 0.5), Position = UDim2.fromScale(0.5, 0.33),
		Size = UDim2.fromOffset(900 * u, 80 * u), TextSize = math.floor(56 * u), Font = Enum.Font.GothamMedium, Text = ""})
	self.hint = label(gui, {AnchorPoint = Vector2.new(0, 1), Position = UDim2.new(0, math.floor(16 * u), 1, -math.floor(10 * u)),
		Size = UDim2.fromOffset(1400 * u, 22 * u), TextSize = math.floor(17 * u), Font = Enum.Font.Gotham,
		TextXAlignment = Enum.TextXAlignment.Left, TextTransparency = 0.35, TextStrokeTransparency = 1,
		Text = "M menu  G bow/start  E grab/sheathe  hold LMB + swipe = draw-cut  LMB = thrust  X calm draw  Z unequip  "
		.. "R wipe  K hip swap  Q / RMB lock-on  F kick  Shift dash  Space jump  L front view  Tab board  P next arena  "
		.. "H hide UI  wheel zoom"})
	self.vignette = frame(gui, {Size = UDim2.fromScale(1, 1), BackgroundColor3 = Color3.new(0, 0, 0),
		BackgroundTransparency = 1, ZIndex = 0})
	local grad = Instance.new("UIGradient")
	grad.Transparency = NumberSequence.new({NumberSequenceKeypoint.new(0, 0), NumberSequenceKeypoint.new(0.35, 1),
		NumberSequenceKeypoint.new(0.65, 1), NumberSequenceKeypoint.new(1, 0)})
	grad.Parent = self.vignette
	-- context hint and "Staggered" over the blood bar (footage: the game's prompts sit there)
	local barTop = math.floor(40 * u) + seg + math.floor(30 * u)
	self.ctx = label(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -barTop),
		Size = UDim2.fromOffset(1000 * u, 28 * u), TextSize = math.floor(22 * u), Font = Enum.Font.GothamMedium,
		TextTransparency = 0.1, Text = ""})
	self.staggerLbl = label(gui, {AnchorPoint = Vector2.new(0.5, 1), Position = UDim2.new(0.5, 0, 1, -barTop - math.floor(30 * u)),
		Size = UDim2.fromOffset(400 * u, 30 * u), TextSize = math.floor(26 * u), Font = Enum.Font.GothamBold,
		TextColor3 = Color3.fromRGB(255, 170, 60), Text = "Staggered", Visible = false})
	self.flashFrame = frame(gui, {Size = UDim2.fromScale(1, 1), BackgroundColor3 = Color3.fromRGB(170, 0, 10),
		BackgroundTransparency = 1, ZIndex = 15})
	self.deathText = label(gui, {AnchorPoint = Vector2.new(0.5, 0.5), Position = UDim2.fromScale(0.5, 0.55),
		Size = UDim2.fromOffset(700 * u, 150 * u), TextSize = math.floor(30 * u), Font = Enum.Font.GothamMedium,
		TextStrokeTransparency = 1, ZIndex = 16, Visible = false, Text = ""})
	-- Tab board (while held)
	self.boardFrame = frame(gui, {AnchorPoint = Vector2.new(0.5, 0), Position = UDim2.new(0.5, 0, 0, math.floor(120 * u)),
		Size = UDim2.fromOffset(math.floor(560 * u), math.floor(220 * u)), BackgroundColor3 = Color3.fromRGB(14, 14, 18),
		BackgroundTransparency = 0.2, Visible = false, ZIndex = 16})
	self.boardText = label(self.boardFrame, {Position = UDim2.fromOffset(math.floor(18 * u), math.floor(12 * u)),
		Size = UDim2.new(1, -math.floor(36 * u), 1, -math.floor(24 * u)), TextSize = math.floor(20 * u), Font = Enum.Font.Code,
		TextXAlignment = Enum.TextXAlignment.Left, TextYAlignment = Enum.TextYAlignment.Top, RichText = true,
		TextStrokeTransparency = 1, ZIndex = 17, Text = ""})
	self.dotFrame = frame(top, {AnchorPoint = Vector2.new(0.5, 0.5), Size = UDim2.fromOffset(8, 8), Visible = false,
		BackgroundColor3 = Color3.fromRGB(70, 200, 255), ZIndex = 20})
	local dc = Instance.new("UICorner"); dc.CornerRadius = UDim.new(1, 0); dc.Parent = self.dotFrame
	local ds = Instance.new("UIStroke"); ds.Color, ds.Thickness, ds.Transparency = Color3.new(0, 0, 0), 1, 0.5; ds.Parent = self.dotFrame

	self:buildMenu(onStart)
	return self
end

function H:buildMenu(onStart)
	local s = self.settings
	local m = frame(self.top, {AnchorPoint = Vector2.new(0.5, 0.5), Position = UDim2.fromScale(0.5, 0.5),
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
	self.record = on
	self.hint.Visible = not on
	self.ctx.Visible = not on
	for _, l in ipairs(self.feed) do l.Visible = not on end
end

function H:event(text)
	if not text or text == "clash" then return end
	table.insert(self.feedLines, 1, text)
	while #self.feedLines > #self.feed do table.remove(self.feedLines) end
	for i, l in ipairs(self.feed) do
		l.Text = self.feedLines[i] and colourNames(self.feedLines[i]) or ""
		l.TextTransparency = (i - 1) * 0.12
	end
end

-- f = your fighter (or nil in watch mode); score / msg = banner and centre text (nil = unchanged)
function H:update(f, score, msg)
	if f then
		local b = math.ceil(f.blood - 1e-6)
		for i, s in ipairs(self.segs) do
			s.BackgroundColor3 = i <= b and Color3.fromRGB(22, 22, 24) or Color3.fromRGB(150, 150, 152)
			s.BackgroundTransparency = i <= b and 0 or 0.55
		end
		self.poise.Size = UDim2.fromOffset(math.floor(self.poiseMax * f.poise / 100), self.poise.Size.Y.Offset)
		for i, p in ipairs(self.pills) do
			local n = f.cfg.dashes
			p.Visible = i <= n
			p.Position = UDim2.new(0.5, (i - (n + 1) / 2) * (p.Size.X.Offset + math.floor(12 * self.u)), p.Position.Y.Scale, p.Position.Y.Offset)
			p.BackgroundTransparency = i <= f.dashes and 0 or 0.7
		end
		local bleeding = next(f.cuts) ~= nil or f.grazes > 0
		local st = f.unequipped and "  unequipped" or (f.sheathed and (f.holding and "  hand on hilt" or "  sheathed") or "")
		self.bladeName.Text = f.key:gsub("_", " ") .. (f.side == -1 and " (swapped)" or "") .. st .. (bleeding and "  BLEEDING" or "")
		self.vignette.BackgroundTransparency = f:staggered() and 0.35 or 1
		self.staggerLbl.Visible = f:staggered() and not f.dead
	end
	if score then self.banner.Text = score end
	if msg then self.center.Text = msg end
end

-- context hint over the bar (nil = none)
function H:context(text) self.ctx.Text = text or "" end

-- you died (footage): the world goes grey and dim, a card says who killed you and the score.
-- Plain text card in the trainer's own look (no copy of the game's brush artwork).
function H:death(killer, you, them)
	local cc = self.grey
	if not cc or not cc.Parent then
		cc = Instance.new("ColorCorrectionEffect"); cc.Name = "DuelDeathGrey"
		cc.Parent = workspace.CurrentCamera
		self.grey = cc
	end
	cc.Enabled, cc.Saturation, cc.Brightness, cc.Contrast = true, -1, 0.08, 0.1
	self.flashFrame.BackgroundColor3, self.flashFrame.BackgroundTransparency = Color3.new(0, 0, 0), 0.55
	self.deathText.Text = ("KILLED BY\n%s\nYOU  %d : %d  THEM"):format(killer, you, them)
	self.deathText.Visible = true
end

function H:clearDeath()
	if self.grey then self.grey.Enabled = false end
	self.flashFrame.BackgroundTransparency = 1
	self.deathText.Visible = false
end

-- Tab board: lines of text (nil = hidden)
function H:board(lines)
	self.boardFrame.Visible = lines ~= nil
	if lines then self.boardText.Text = table.concat(lines, "\n") end
end

-- H: hide the HUD (aim dot and menu stay)
function H:setHidden(on) self.gui.Enabled = not on end

function H:foe(f, alt)                                  -- the locked opponent at the top (or a prompt: alt)
	self.foeName.Text = f and f.name or (alt or "")
	self.foeName.TextColor3 = f and FEED_NAME or Color3.new(1, 1, 1)
	self.foeBar.Visible = f ~= nil
	if f then self.foePoise.Size = UDim2.fromScale(f.poise / 100, 1) end
end

function H:streak(n, best)
	self.streakNum.Text = tostring(n)
	self.best.Text = "BEST " .. tostring(best)
end

function H:dot(pos, V)
	self.dotFrame.Visible = pos ~= nil
	if pos then
		self.dotFrame.Position = UDim2.fromOffset(pos.X, pos.Y)
		if V then
			self.dotFrame.BackgroundColor3 = V.dotColor
			self.dotFrame.Size = UDim2.fromOffset(V.dotSize, V.dotSize)
		end
	end
end

-- name tag over the bot (footage: red name, level under it)
function H:cueOn(botRig, name, sub)
	if self.cueGui then self.cueGui:Destroy() end
	local bb = Instance.new("BillboardGui")
	bb.Size, bb.StudsOffset, bb.AlwaysOnTop = UDim2.fromOffset(220, 90), Vector3.new(0, 2.6, 0), true
	bb.Adornee = botRig:FindFirstChild("Head")
	bb.Parent = self.gui
	label(bb, {Position = UDim2.fromOffset(0, 40), Size = UDim2.fromOffset(220, 22), TextSize = 18,
		Font = Enum.Font.GothamMedium, TextColor3 = Color3.fromRGB(220, 40, 50), Text = name or botRig.Name})
	label(bb, {Position = UDim2.fromOffset(0, 62), Size = UDim2.fromOffset(220, 16), TextSize = 12,
		Font = Enum.Font.GothamMedium, Text = sub or ""})
	self.cueLabel = label(bb, {Position = UDim2.fromOffset(80, 0), Size = UDim2.fromOffset(60, 40), TextSize = 36,
		Text = "", TextColor3 = Color3.fromRGB(255, 80, 80)})
	self.cueGui = bb
end

-- the bot faces you: its right side is on the left of your screen
local ARROW = {left = ">", right = "<", over = "^", low = "v"}
function H:cue(side, enabled)
	if self.cueLabel then self.cueLabel.Text = (enabled and side) and ARROW[side] or "" end
end

return H
