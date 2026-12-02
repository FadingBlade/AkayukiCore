-- ReplicatedStorage/SynthCode (ModuleScript). Label barcode, format v2 (Prompt 9).
-- Must match studio/framecode.py exactly: tests/verify/framecode.py checks Luau-made vectors
-- (studio/luau_vectors.json, produced by this module in Studio) against the Python encoder.
--
-- Layout: 2 rows x 48 squares of 6x6 px = 576 bits. Each square carries 6 bits, 2 per RGB
-- channel (levels 0/85/170/255). Bits: CRC16 (zlib crc32 of the packed payload, low 16 bits),
-- then the payload:
--   ver 4 (=2), frame 20, clip 14, zone 3, phase 2, tti_ms 10, arena 3,
--   then for opp, me: blade 3, box x1 y1 x2 y2 (12 each), 7 keypoints x 12, y 12, vis 2
--   keypoints: head, chest, hips, left_hand, right_hand, hilt, tip (pose/common.py KPTS)
--   vis: 0 = off screen / not labelled, 1 = on screen but hidden, 2 = visible (YOLO pose)
--   blade: 0 katana, 1 katana_dual, 2 katana_iai, 3 tachi, 4 tachi_onehand, 5 tanto (pose classes)
-- v1 (design 13.3, 11-bit coordinates, no blade id) clipped x at 2047: a 2560-wide viewport broke it.
local M = {}

M.VERSION = 2
M.SQ, M.COLS, M.ROWS = 6, 48, 2
M.LEVELS = {0, 85, 170, 255}
M.KP = {"head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip"}
M.BLADES = {"katana", "katana_dual", "katana_iai", "tachi", "tachi_onehand", "tanto"}
M.TEST_CLIP = 16383             -- clip id of the fixed test pattern (13.7 round trip)

local function push(bits, v, n)
	v = tonumber(v) or 0
	if v ~= v then v = 0 end     -- NaN -> 0
	v = math.clamp(math.floor(v), 0, 2 ^ n - 1)
	for i = n - 1, 0, -1 do
		table.insert(bits, bit32.band(bit32.rshift(v, i), 1))
	end
end
M.push = push

function M.payload(lbl)
	local bits = {}
	push(bits, M.VERSION, 4)
	push(bits, lbl.frame % 2 ^ 20, 20)
	push(bits, lbl.clip % 2 ^ 14, 14)
	push(bits, lbl.zone, 3)
	push(bits, lbl.phase, 2)
	push(bits, math.min(lbl.tti_ms, 1023), 10)
	push(bits, lbl.arena, 3)
	for _, who in ipairs({"opp", "me"}) do
		local f = lbl[who]
		push(bits, f.blade, 3)
		for i = 1, 4 do push(bits, f.box[i], 12) end
		for _, k in ipairs(M.KP) do
			local p = f.kp[k]
			push(bits, p[1], 12); push(bits, p[2], 12); push(bits, p[3], 2)
		end
	end
	return bits
end

function M.crc32(bits)           -- zlib.crc32 over the bits packed MSB-first, last byte zero-padded
	local crc = 0xFFFFFFFF
	for i = 1, #bits, 8 do
		local byte = 0
		for j = 0, 7 do byte = byte * 2 + (bits[i + j] or 0) end
		crc = bit32.bxor(crc, byte)
		for _ = 1, 8 do
			if bit32.band(crc, 1) == 1 then
				crc = bit32.bxor(bit32.rshift(crc, 1), 0xEDB88320)
			else
				crc = bit32.rshift(crc, 1)
			end
		end
	end
	return bit32.bxor(crc, 0xFFFFFFFF)
end

function M.encode(lbl)           -- -> list of 576 bits (CRC16 first)
	local payload = M.payload(lbl)
	local bits = {}
	push(bits, bit32.band(M.crc32(payload), 0xFFFF), 16)
	for _, b in ipairs(payload) do table.insert(bits, b) end
	for _ = #bits + 1, M.COLS * M.ROWS * 6 do table.insert(bits, 0) end
	return bits
end

function M.colors(bits)          -- -> list of 96 Color3 (square i = row floor(i/COLS), column i%COLS)
	local out = {}
	for i = 1, M.COLS * M.ROWS do
		local function b(k) return bits[(i - 1) * 6 + k] or 0 end
		out[i] = Color3.fromRGB(M.LEVELS[b(1) * 2 + b(2) + 1], M.LEVELS[b(3) * 2 + b(4) + 1],
			M.LEVELS[b(5) * 2 + b(6) + 1])
	end
	return out
end

function M.bitString(bits)
	local t = table.create(#bits)
	for i, b in ipairs(bits) do t[i] = b == 1 and "1" or "0" end
	return table.concat(t)
end

-- The fixed known label for the 13.7 barcode round trip. me.box carries the viewport size and
-- where the barcode sits in it (vw, vh, code_x, code_y) so the Python side can find the viewport
-- on screen; everything else is fixed and must decode exactly (studio/framecode.py test_pattern).
function M.testPattern(vw, vh, codeX, codeY)
	local function kps(seed)
		local t = {}
		for i, k in ipairs(M.KP) do
			t[k] = {(seed + 37 * i) % 4096, (seed * 3 + 53 * i) % 4096, i % 3}
		end
		return t
	end
	return {
		frame = 777777, clip = M.TEST_CLIP, zone = 3, phase = 2, tti_ms = 512, arena = 5,
		opp = {blade = 4, box = {101, 202, 1303, 1404}, kp = kps(1000)},
		me = {blade = 2, box = {vw, vh, codeX, codeY}, kp = kps(2000)},
	}
end

return M
