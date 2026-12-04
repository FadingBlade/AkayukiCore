-- ReplicatedStorage/LabelKit (ModuleScript). Frame labels for the barcode (SynthCode v2), shared by
-- SynthDriver (synthetic clips) and DuelClient (recording your fights against the bot).
-- Same rules as reviewed for Prompt 9: keypoints read from the parts (what is rendered), box = body +
-- head + accessories but not the blade, visible only if the ray from the camera reaches the keypoint's
-- own part (hair / hat for the head) or ends within 0.35 studs of it.
-- A fighter table needs: rig (R15 model), sword (blade model with Handle.Hilt / Handle.Tip),
-- optional sword2 (second blade of dual blades), blade (pose class id 0-5).
local Players = game:GetService("Players")
local RS = game:GetService("ReplicatedStorage")
local Code = require(RS:WaitForChild("SynthCode"))

local Kit = {}
Kit.__index = Kit

local KP_PART = {head = "Head", chest = "UpperTorso", hips = "LowerTorso",
	left_hand = "LeftHand", right_hand = "RightHand"}
local CORNERS = {}
for _, x in ipairs({-1, 1}) do for _, y in ipairs({-1, 1}) do for _, z in ipairs({-1, 1}) do
	table.insert(CORNERS, Vector3.new(x, y, z)) end end end

function Kit.new(guiName)
	local self = setmetatable({}, Kit)
	self.cam = workspace.CurrentCamera
	local SQ, COLS, ROWS = Code.SQ, Code.COLS, Code.ROWS
	local gui = Instance.new("ScreenGui")
	gui.Name = guiName or "SynthCode"
	gui.IgnoreGuiInset, gui.ResetOnSpawn, gui.DisplayOrder = true, false, 1000
	pcall(function() gui.ScreenInsets = Enum.ScreenInsets.None end)
	gui.Parent = Players.LocalPlayer:WaitForChild("PlayerGui")
	local holder = Instance.new("Frame")
	holder.BorderSizePixel, holder.BackgroundTransparency = 0, 1
	holder.Size = UDim2.fromOffset(COLS * SQ, ROWS * SQ)
	holder.Parent = gui
	self.squares = {}
	for i = 0, COLS * ROWS - 1 do
		local f = Instance.new("Frame")
		f.BorderSizePixel, f.Size = 0, UDim2.fromOffset(SQ, SQ)
		f.Position = UDim2.fromOffset((i % COLS) * SQ, math.floor(i / COLS) * SQ)
		f.Parent = holder
		self.squares[i + 1] = f
	end
	self.gui, self.holder = gui, holder
	self.rayParams = RaycastParams.new()
	self.rayParams.FilterType = Enum.RaycastFilterType.Exclude
	self:setRayExclude({})
	return self
end

function Kit:setRayExclude(list)           -- weather is always excluded (review 14)
	local l = table.clone(list)
	if workspace:FindFirstChild("Weather") then table.insert(l, workspace.Weather) end
	self.rayParams.FilterDescendantsInstances = l
end

function Kit:origin()                      -- top-left pixel of the barcode inside the viewport
	local v = self.cam.ViewportSize
	if workspace:GetAttribute("SynthCodeCorner") == "TL" then return 0, 0 end
	return 0, math.floor(v.Y) - Code.ROWS * Code.SQ
end

function Kit:draw(lbl)
	local cx, cy = self:origin()
	self.holder.Position = UDim2.fromOffset(cx, cy)
	self.holder.Visible = true
	local colors = Code.colors(Code.encode(lbl))
	for i = 1, #self.squares do self.squares[i].BackgroundColor3 = colors[i] end
end

function Kit:black()                       -- clip switch: fails the CRC, counted apart by synth_capture
	local cx, cy = self:origin()
	self.holder.Position = UDim2.fromOffset(cx, cy)
	self.holder.Visible = true
	for _, s in ipairs(self.squares) do s.BackgroundColor3 = Color3.new() end
end

function Kit:hide() self.holder.Visible = false end

function Kit:testPattern()
	local v = self.cam.ViewportSize
	local cx, cy = self:origin()
	self:draw(Code.testPattern(math.floor(v.X), math.floor(v.Y), cx, cy))
end

local function isOwnHeadwear(inst, rig)
	local acc = inst:FindFirstAncestorOfClass("Accessory")
	return acc ~= nil and acc:IsDescendantOf(rig)
end

-- screen x, y and vis (2 visible, 1 on screen but hidden, 0 off screen)
function Kit:project(worldPos, part, rig, isHead)
	local cam = self.cam
	local p, onScreen = cam:WorldToViewportPoint(worldPos)
	local v = cam.ViewportSize
	if not onScreen or p.Z <= 0 or p.X < 0 or p.Y < 0 or p.X >= v.X or p.Y >= v.Y then return 0, 0, 0 end
	local origin = cam.CFrame.Position
	local hit = workspace:Raycast(origin, worldPos - origin, self.rayParams)
	local visible = hit == nil
		or (part ~= nil and hit.Instance == part)
		or (isHead and isOwnHeadwear(hit.Instance, rig))
		or (hit.Position - worldPos).Magnitude < 0.35
	return p.X, p.Y, visible and 2 or 1
end

function Kit:box(f)                        -- whole body + head (accessories too), not the blade
	local cam = self.cam
	local x1, y1, x2, y2 = math.huge, math.huge, -math.huge, -math.huge
	for _, part in ipairs(f.rig:GetDescendants()) do
		if part:IsA("BasePart") and part.Transparency < 1 and part.Name ~= "HumanoidRootPart"
			and not (f.sword and part:IsDescendantOf(f.sword))
			and not (f.sword2 and part:IsDescendantOf(f.sword2)) then
			for _, c in ipairs(CORNERS) do
				local p = cam:WorldToViewportPoint(part.CFrame:PointToWorldSpace(part.Size / 2 * c))
				if p.Z > 0 then
					x1, y1 = math.min(x1, p.X), math.min(y1, p.Y)
					x2, y2 = math.max(x2, p.X), math.max(y2, p.Y)
				end
			end
		end
	end
	if x1 == math.huge then return 0, 0, 0, 0 end
	local v = cam.ViewportSize
	return math.clamp(x1, 0, v.X), math.clamp(y1, 0, v.Y), math.clamp(x2, 0, v.X), math.clamp(y2, 0, v.Y)
end

function Kit:fighterLabel(f)
	local x1, y1, x2, y2 = self:box(f)
	local kp = {}
	for k, partName in pairs(KP_PART) do
		local part = f.rig:FindFirstChild(partName)
		if part then
			local x, y, v = self:project(part.Position, part, f.rig, k == "head")
			kp[k] = {x, y, v}
		else
			kp[k] = {0, 0, 0}
		end
	end
	local h = f.sword and f.sword:FindFirstChild("Handle")
	if h then
		for k, att in pairs({hilt = h.Hilt, tip = h.Tip}) do
			local x, y, v = self:project(att.WorldPosition, nil, f.rig, false)
			kp[k] = {x, y, v}
		end
	else
		kp.hilt, kp.tip = {0, 0, 0}, {0, 0, 0}
	end
	return {blade = f.blade, box = {x1, y1, x2, y2}, kp = kp}
end

return Kit
