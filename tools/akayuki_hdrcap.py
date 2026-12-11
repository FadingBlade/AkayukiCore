#!/usr/bin/env python3
"""HDR capture for the coach: DXGI screen capture that works with Windows HDR on.

With HDR on, DXcam's DXGI mode gets the desktop in 8 bits after Windows has already brightened
SDR apps to the "SDR content brightness" level, so frames come back 1.36-1.53x too bright and
mostly clipped (akayuki_vision._dxcam_colours_ok); the coach then fell back to DXcam's WinRT mode
(right colours, but a yellow border on Windows 10). This asks DXGI for the desktop in its real
HDR format instead (R16G16B16A16_FLOAT, linear scRGB: 1.0 = 80 nits) and undoes what Windows did
to an SDR app like Roblox:

    8-bit sRGB value = sRGB_encode( clip( scRGB / (SDR white nits / 80) * gain, 0, 1 ) )

That is the "windows" (OBS-style) operator of HDR Screenshot Tool v1.0.0 (MagestiUA, MIT
licence; dxgi_capture/capture.py, hdr_detect.py, tonemapping.py), adapted:
  * CALIBRATION: the SDR white level is read from Windows itself (DisplayConfig
    SDR_WHITE_LEVEL, the "SDR content brightness" slider) instead of a fixed 250 nits, and
    re-read every WHITE_RECHECK_S, so moving the slider mid-session doesn't break the colours.
    --calibrate then compares against normal (GDI) capture, which every colour threshold in
    the vision was measured with, fits a small gain and picks the curve (sRGB or gamma 2.2),
    and saves them to assets/hdr_capture.json.
  * SPEED: the conversion is a 65536-entry lookup table indexed by the raw half-float bits
    (exact, no maths per pixel), run on the GPU through PyTorch when there is one (~4 ms a
    2560x1440 frame, copies included) and on the CPU otherwise (~20 ms).
  * the monitor is matched by its desktop position (like akayuki_vision._dxcam_output), and the
    camera has the small part of DXcam's interface ScreenSource uses (grab, get_latest_frame,
    start, release).

    python tools/akayuki_hdrcap.py --check        HDR on? SDR white level? does a grab match normal capture?
    python tools/akayuki_hdrcap.py --calibrate    fit gain + curve against normal capture -> assets/hdr_capture.json
    python tools/akayuki_hdrcap.py --bench        grabs / s and ms per frame (GPU and CPU conversion)

Windows 10 1703+ with HDR on. Reads the screen only: it sends no input to anything.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import pathlib
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CALIB = ROOT / "assets" / "hdr_capture.json"
WHITE_RECHECK_S = 2.0          # re-read Windows' SDR white level this often
CURVES = ("srgb", "gamma22")


# ------------------------------------------------------------------ HDR state from Windows
class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]


class _HDR(ctypes.Structure):                  # DISPLAYCONFIG_DEVICE_INFO_HEADER
    _fields_ = [("type", wt.UINT), ("size", wt.UINT), ("adapterId", _LUID), ("id", wt.UINT)]


class _ADV(ctypes.Structure):                  # DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO
    _fields_ = [("header", _HDR), ("value", wt.UINT), ("enc", wt.UINT), ("bpc", wt.UINT)]


class _SDRW(ctypes.Structure):                 # DISPLAYCONFIG_SDR_WHITE_LEVEL
    _fields_ = [("header", _HDR), ("level", wt.ULONG)]


class _SRCNAME(ctypes.Structure):              # DISPLAYCONFIG_SOURCE_DEVICE_NAME
    _fields_ = [("header", _HDR), ("name", wt.WCHAR * 32)]


class _PSRC(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", wt.UINT), ("modeInfoIdx", wt.UINT), ("statusFlags", wt.UINT)]


class _PTGT(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", wt.UINT), ("modeInfoIdx", wt.UINT), ("tech", wt.UINT),
                ("rot", wt.UINT), ("scaling", wt.UINT), ("rn", wt.UINT), ("rd", wt.UINT),
                ("scan", wt.UINT), ("avail", wt.BOOL), ("statusFlags", wt.UINT)]


class _PATH(ctypes.Structure):
    _fields_ = [("src", _PSRC), ("tgt", _PTGT), ("flags", wt.UINT)]


class _MODE(ctypes.Structure):
    _fields_ = [("raw", ctypes.c_byte * 64)]


def displays():
    """-> {GDI name like '\\\\.\\DISPLAY1': {"hdr": bool, "hdr_supported": bool, "white_nits": float|None}}"""
    if sys.platform != "win32":
        return {}
    u = ctypes.windll.user32
    pn, mn = wt.UINT(0), wt.UINT(0)
    if u.GetDisplayConfigBufferSizes(2, ctypes.byref(pn), ctypes.byref(mn)) != 0:      # QDC_ONLY_ACTIVE_PATHS
        return {}
    paths, modes = (_PATH * pn.value)(), (_MODE * mn.value)()
    if u.QueryDisplayConfig(2, ctypes.byref(pn), paths, ctypes.byref(mn), modes, None) != 0:
        return {}
    out = {}
    for i in range(pn.value):
        t, s = paths[i].tgt, paths[i].src
        name = _SRCNAME()
        name.header.type, name.header.size = 1, ctypes.sizeof(_SRCNAME)          # GET_SOURCE_NAME
        name.header.adapterId, name.header.id = s.adapterId, s.id
        if u.DisplayConfigGetDeviceInfo(ctypes.byref(name.header)) != 0:
            continue
        adv = _ADV()
        adv.header.type, adv.header.size = 9, ctypes.sizeof(_ADV)                # GET_ADVANCED_COLOR_INFO
        adv.header.adapterId, adv.header.id = t.adapterId, t.id
        ok_adv = u.DisplayConfigGetDeviceInfo(ctypes.byref(adv.header)) == 0
        w = _SDRW()
        w.header.type, w.header.size = 11, ctypes.sizeof(_SDRW)                  # GET_SDR_WHITE_LEVEL
        w.header.adapterId, w.header.id = t.adapterId, t.id
        ok_w = u.DisplayConfigGetDeviceInfo(ctypes.byref(w.header)) == 0
        out[name.name] = {"hdr": bool(ok_adv and adv.value & 2), "hdr_supported": bool(ok_adv and adv.value & 1),
                          "white_nits": (w.level / 1000.0 * 80.0) if ok_w and w.level else None}
    return out


# ------------------------------------------------------------------ the conversion
def make_lut(white_nits, gain=1.0, curve="srgb"):
    """uint8[65536]: the 8-bit sRGB value for every half-float bit pattern (scRGB linear in).
    Negative, NaN and infinite values give 0 / 255 like a clip would."""
    v = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    v = np.nan_to_num(v, nan=0.0, posinf=1e4, neginf=0.0)
    lin = np.clip(v / (float(white_nits) / 80.0) * float(gain), 0.0, 1.0)
    if curve == "gamma22":
        enc = np.power(lin, 1 / 2.2)
    else:
        enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 1e-10), 1 / 2.4) - 0.055)
    return (np.clip(enc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class Converter:
    """half-float RGBA (raw uint16 bits, [H, W, 4]) -> uint8 BGRA [H, W, 4], alpha 255.
    device "cuda" (PyTorch) when there is a usable GPU, else "cpu" (numpy + OpenCV)."""

    def __init__(self, lut, device=None):
        self.torch = None
        if device != "cpu":
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
            except Exception:
                self.torch = None
        self.device = "cuda" if self.torch is not None else "cpu"
        self._pin_in = self._pin_out = None
        self.stream = self.torch.cuda.Stream() if self.torch is not None else None
        self.set_lut(lut)

    def set_lut(self, lut):
        self.lut = np.ascontiguousarray(lut, np.uint8)
        if self.torch is not None:
            lut4 = np.concatenate([self.lut, [255]])          # index 65536 = alpha
            self.lut_g = self.torch.from_numpy(lut4).to("cuda")

    def buffer(self, h, w):
        """the [h, w, 4] uint16 array the capture copies each frame into (pinned for a fast upload)"""
        if self._pin_in is None or self._pin_in.shape[:2] != (h, w):
            if self.torch is not None:
                self._pin_in = self.torch.empty((h, w, 4), dtype=self.torch.int16).pin_memory()
                self._pin_out = self.torch.empty((h, w, 4), dtype=self.torch.uint8).pin_memory()
            else:
                self._pin_in = np.empty((h, w, 4), np.uint16)
        return self._pin_in.numpy().view(np.uint16) if self.torch is not None else self._pin_in

    def __call__(self, raw=None):
        """raw: the buffer() array (default). -> new uint8 BGRA array"""
        if self.torch is None:
            raw = self._pin_in if raw is None else raw
            rgba = self.lut[raw]
            import cv2
            out = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
            out[..., 3] = 255
            return out
        t = self.torch
        with t.cuda.stream(self.stream):
            g = self._pin_in.to("cuda", non_blocking=True)
            idx = g[..., [2, 1, 0, 3]].int() & 0xFFFF
            idx[..., 3] = 65536
            self._pin_out.copy_(self.lut_g[idx], non_blocking=True)
        self.stream.synchronize()
        return self._pin_out.numpy().copy()


# ------------------------------------------------------------------ DXGI FP16 duplication
DXGI_FORMAT_R16G16B16A16_FLOAT = 10
D3D11_MAP_READ = 1
_SLOT_MAP, _SLOT_UNMAP, _SLOT_COPY = 14, 15, 47       # ID3D11DeviceContext vtable slots


class _MAPPED(ctypes.Structure):
    _fields_ = [("pData", ctypes.c_void_p), ("RowPitch", ctypes.c_uint), ("DepthPitch", ctypes.c_uint)]


_MapFn = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
                            ctypes.c_uint, ctypes.c_void_p)
_UnmapFn = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
_CopyFn = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)


def _vfn(com_ptr, slot, fn_type):
    """(callable, this) for the COM method in `slot` (direct vtable call: comtypes 3.14+ refuses
    these methods' argument lists)"""
    this = ctypes.cast(com_ptr, ctypes.c_void_p).value
    vtable = ctypes.cast(this, ctypes.POINTER(ctypes.c_void_p)).contents.value
    fn = ctypes.cast(vtable + slot * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)).contents.value
    return fn_type(fn), this


class HdrError(RuntimeError):
    pass


class Fp16Duplication:
    """One monitor's desktop as half floats (scRGB). The monitor is found by its top-left corner."""

    def __init__(self, left, top):
        import comtypes
        from dxcam._libs.dxgi import (IDXGIFactory1, IDXGIAdapter1, IDXGIOutput, IDXGIOutput5,
                                      IDXGIOutputDuplication, DXGI_OUTPUT_DESC, DXGI_OUTDUPL_FLAG_NONE)
        from dxcam._libs.d3d11 import (ID3D11Device, ID3D11DeviceContext, D3D_FEATURE_LEVEL_11_0,
                                       D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0)
        self.comtypes = comtypes
        dxgi = ctypes.windll.dxgi
        dxgi.CreateDXGIFactory1.argtypes = (comtypes.GUID, ctypes.POINTER(ctypes.c_void_p))
        dxgi.CreateDXGIFactory1.restype = ctypes.c_int32
        pf = ctypes.c_void_p(0)
        if dxgi.CreateDXGIFactory1(IDXGIFactory1._iid_, ctypes.byref(pf)) < 0:
            raise HdrError("CreateDXGIFactory1 failed")
        factory = ctypes.cast(pf, ctypes.POINTER(IDXGIFactory1))
        self._keep = [factory]
        adapter = output = desc = None
        ai = 0
        while adapter is None:
            adp = ctypes.POINTER(IDXGIAdapter1)()
            try:
                factory.EnumAdapters1(ai, ctypes.byref(adp))
            except comtypes.COMError:
                break
            oi = 0
            while True:
                out = ctypes.POINTER(IDXGIOutput)()
                try:
                    adp.EnumOutputs(oi, ctypes.byref(out))
                except comtypes.COMError:
                    break
                d = DXGI_OUTPUT_DESC()
                out.GetDesc(ctypes.byref(d))
                if (d.DesktopCoordinates.left, d.DesktopCoordinates.top) == (left, top):
                    adapter, output, desc = adp, out, d
                    break
                oi += 1
            ai += 1
        if output is None:
            raise HdrError(f"no DXGI output at ({left}, {top})")
        self.device_name = desc.DeviceName
        self.width = desc.DesktopCoordinates.right - desc.DesktopCoordinates.left
        self.height = desc.DesktopCoordinates.bottom - desc.DesktopCoordinates.top
        if desc.Rotation not in (0, 1):                       # DXGI_MODE_ROTATION_IDENTITY / UNSPECIFIED
            raise HdrError("rotated monitors aren't supported")
        dev, ctx = ctypes.POINTER(ID3D11Device)(), ctypes.POINTER(ID3D11DeviceContext)()
        feats = (ctypes.c_uint * 3)(D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0)
        hr = ctypes.windll.d3d11.D3D11CreateDevice(adapter, 0, None, 0, feats, 3, 7, ctypes.byref(dev), None,
                                                   ctypes.byref(ctx))
        if hr < 0:
            raise HdrError(f"D3D11CreateDevice failed: 0x{hr & 0xFFFFFFFF:08X}")
        self.dev, self.ctx = dev, ctx
        try:
            out5 = output.QueryInterface(IDXGIOutput5)
        except comtypes.COMError as e:
            raise HdrError(f"IDXGIOutput5 not supported ({e})") from e
        fmts = (ctypes.c_uint * 1)(DXGI_FORMAT_R16G16B16A16_FLOAT)
        dupl = ctypes.POINTER(IDXGIOutputDuplication)()
        try:
            out5.DuplicateOutput1(ctypes.cast(dev, ctypes.c_void_p), DXGI_OUTDUPL_FLAG_NONE, 1, fmts, ctypes.byref(dupl))
        except comtypes.COMError as e:
            raise HdrError(f"half-float desktop duplication not supported ({e})") from e
        self.dupl = dupl
        self._keep += [adapter, output, out5]
        self.stg = None
        self.held = False
        self.copy_ms = None       # the last new image: GPU -> CPU copy time (not the wait for it)

    def _staging(self, src):
        from dxcam._libs.d3d11 import ID3D11Texture2D, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ
        sd = D3D11_TEXTURE2D_DESC()
        src.GetDesc(ctypes.byref(sd))
        s = D3D11_TEXTURE2D_DESC()
        s.Width, s.Height, s.MipLevels, s.ArraySize = sd.Width, sd.Height, 1, 1
        s.Format = DXGI_FORMAT_R16G16B16A16_FLOAT
        s.SampleDesc.Count, s.SampleDesc.Quality = 1, 0
        s.Usage, s.CPUAccessFlags, s.BindFlags, s.MiscFlags = D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ, 0, 0
        stg = ctypes.POINTER(ID3D11Texture2D)()
        self.dev.CreateTexture2D(ctypes.byref(s), None, ctypes.byref(stg))
        self.stg = stg

    def acquire(self, dst, timeout_ms=50):
        """Copy the next new desktop image into dst (uint16 [H, W, 4], RGBA half-float bits).
        -> True if dst now holds a new image, False on timeout / mouse-only update.
        Raises HdrError on lost access (mode change, lock screen): make a new Fp16Duplication."""
        from dxcam._libs.dxgi import IDXGIResource, DXGI_OUTDUPL_FRAME_INFO, DXGI_ERROR_WAIT_TIMEOUT
        from dxcam._libs.d3d11 import ID3D11Texture2D
        ct = self.comtypes
        if self.held:
            try:
                self.dupl.ReleaseFrame()
            except Exception:
                pass
            self.held = False
        info, res = DXGI_OUTDUPL_FRAME_INFO(), ctypes.POINTER(IDXGIResource)()
        try:
            self.dupl.AcquireNextFrame(int(timeout_ms), ctypes.byref(info), ctypes.byref(res))
        except ct.COMError as e:
            if ctypes.c_int32(e.hresult).value == ctypes.c_int32(DXGI_ERROR_WAIT_TIMEOUT).value:
                return False
            raise HdrError(f"AcquireNextFrame: 0x{e.hresult & 0xFFFFFFFF:08X}") from e
        self.held = True
        t0 = time.perf_counter()
        if int(info.LastPresentTime) == 0:                    # only the mouse moved
            self.dupl.ReleaseFrame()
            self.held = False
            return False
        tex = res.QueryInterface(ID3D11Texture2D)
        if self.stg is None:
            self._staging(tex)
        src_raw = ctypes.cast(tex, ctypes.c_void_p).value
        stg_raw = ctypes.cast(self.stg, ctypes.c_void_p).value
        copy, this = _vfn(self.ctx, _SLOT_COPY, _CopyFn)
        copy(this, stg_raw, src_raw)
        self.dupl.ReleaseFrame()
        self.held = False
        m = _MAPPED()
        map_fn, this = _vfn(self.ctx, _SLOT_MAP, _MapFn)
        hr = map_fn(this, stg_raw, 0, D3D11_MAP_READ, 0, ctypes.addressof(m))
        if hr < 0:
            raise HdrError(f"Map failed: 0x{hr & 0xFFFFFFFF:08X}")
        try:
            H, W = dst.shape[:2]
            rows = np.ctypeslib.as_array(ctypes.cast(m.pData, ctypes.POINTER(ctypes.c_uint16)),
                                         shape=(H, m.RowPitch // 2))
            np.copyto(dst, rows[:, :W * 4].reshape(H, W, 4))
        finally:
            unmap, this = _vfn(self.ctx, _SLOT_UNMAP, _UnmapFn)
            unmap(this, stg_raw, 0)
        self.copy_ms = (time.perf_counter() - t0) * 1e3
        return True

    def release(self):
        if self.held:
            try:
                self.dupl.ReleaseFrame()
            except Exception:
                pass
        self.held = False
        self.stg = self.dupl = self.ctx = self.dev = None
        self._keep = []


# ------------------------------------------------------------------ the camera ScreenSource uses
def load_calibration():
    try:
        d = json.loads(CALIB.read_text(encoding="utf-8"))
        return {"gain": float(d.get("gain", 1.0)), "curve": d.get("curve", "srgb") if d.get("curve") in CURVES else "srgb"}
    except Exception:
        return {"gain": 1.0, "curve": "srgb"}


class HdrCamera:
    """DXcam-like camera for one monitor with HDR on: frames are uint8 BGRA as normal capture
    would give them. grab() / get_latest_frame() / start() / release(), like dxcam's."""

    def __init__(self, left, top, device=None, gain=None, curve=None):
        cal = load_calibration()
        self.gain = cal["gain"] if gain is None else float(gain)
        self.curve = cal["curve"] if curve is None else curve
        self.left, self.top = left, top
        self.dup = Fp16Duplication(left, top)
        st = displays().get(self.dup.device_name, {})
        if not st.get("hdr"):
            self.dup.release()
            raise HdrError(f"HDR is off on {self.dup.device_name}")
        self.white = st.get("white_nits") or 80.0
        self.conv = Converter(make_lut(self.white, self.gain, self.curve), device)
        self.buf = self.conv.buffer(self.dup.height, self.dup.width)
        self.last = None
        self.lock = threading.Lock()
        self.period = 1 / 60
        self._due = 0.0           # get_latest_frame paces itself to target_fps (like DXcam's video mode)
        self._white_t = time.perf_counter()
        self.shape = (self.dup.height, self.dup.width, 4)

    def _check_white(self):
        now = time.perf_counter()
        if now - self._white_t < WHITE_RECHECK_S:
            return
        self._white_t = now
        w = displays().get(self.dup.device_name, {}).get("white_nits")
        if w and abs(w - self.white) > 0.5:
            self.white = w
            self.conv.set_lut(make_lut(w, self.gain, self.curve))

    def _next(self, timeout_ms):
        with self.lock:
            if self.dup is None:
                if getattr(self, "_closed", False):
                    return None
                # access lost (display mode change, UAC, lock screen): open it again. On the secure desktop
                # that is refused for as long as it is up, so keep trying every 0.5 s and hand out the last
                # image meanwhile; the refusal used to leave here and end the capture (audit 11 Dec, V4)
                if time.perf_counter() < getattr(self, "_retry_t", 0.0):
                    return self.last
                try:
                    self.dup = Fp16Duplication(self.left, self.top)
                except Exception:  # noqa: BLE001
                    self._retry_t = time.perf_counter() + 0.5
                    return self.last
                if (self.dup.height, self.dup.width) != tuple(self.shape[:2]):    # new display mode (V6)
                    self.buf = self.conv.buffer(self.dup.height, self.dup.width)
                    self.shape = (self.dup.height, self.dup.width, 4)
            self._check_white()
            try:
                new = self.dup.acquire(self.buf, timeout_ms)
            except HdrError:
                self.dup.release()
                self.dup = None
                self._retry_t = time.perf_counter() + 0.2
                return self.last
            if new:
                self.last = self.conv()
            return self.last

    def grab(self, new_frame_only=True):
        f = self._next(30)
        return f if (f is not None) else None

    def start(self, target_fps=60, video_mode=True):
        self.period = 1.0 / max(1, target_fps)

    def get_latest_frame(self):
        """the next new image, or (video mode, like DXcam) the last one again after one frame time.
        At most target_fps a second: a 180 fps game would otherwise be converted 180 times a second."""
        now = time.perf_counter()
        if now < self._due:
            time.sleep(self._due - now)
            now = self._due
        self._due = max(self._due + self.period, now) if self._due else now + self.period
        return self._next(max(1, int(self.period * 1000)))

    def release(self):
        with self.lock:
            self._closed = True
            if self.dup is not None:
                self.dup.release()
                self.dup = None

    def stop(self):
        pass


# ------------------------------------------------------------------ checks, calibration, bench
def _primary_monitor():
    from mss import MSS
    with MSS() as sct:
        return sct.monitors[1]


def _pairs(cam, sct, mon, tries=10):
    """still pixels (HDR camera, normal capture), uint8 BGR, sampled every 4th pixel"""
    D, M = [], []
    for _ in range(tries):
        a = cam.grab(new_frame_only=False)
        s = sct.grab(mon)
        time.sleep(0.03)
        a2 = cam.grab(new_frame_only=False)
        if a is None or a2 is None:
            continue
        b = np.frombuffer(s.bgra, np.uint8).reshape(s.height, s.width, 4)
        if a.shape[:2] != b.shape[:2]:
            raise HdrError(f"sizes differ: {a.shape[:2]} vs normal capture {b.shape[:2]}")
        a, a2, b = (x[::4, ::4, :3] for x in (a, a2, b))
        still = np.abs(a.astype(np.int16) - a2).max(2) <= 2
        D.append(a[still])
        M.append(b[still])
        time.sleep(0.05)
    if not D:
        raise HdrError("no frames")
    return np.concatenate(D), np.concatenate(M)


def check(mon=None, device=None, gain=None, curve=None):
    from mss import MSS
    mon = mon or _primary_monitor()
    cam = HdrCamera(mon["left"], mon["top"], device=device, gain=gain, curve=curve)
    name = cam.dup.device_name
    try:
        with MSS() as sct:
            d, m = _pairs(cam, sct, mon)
    finally:
        cam.release()
    d16, m16 = d.astype(np.int16), m.astype(np.int16)
    return {"device": name, "white_nits": cam.white, "gain": cam.gain,
            "curve": cam.curve, "converter": cam.conv.device, "pixels": int(len(d)),
            "ratio": float((d16.mean() + 1) / (m16.mean() + 1)),
            "mean_abs": float(np.abs(d16 - m16).mean()), "p99_abs": float(np.percentile(np.abs(d16 - m16), 99)),
            "exact": float((d16 == m16).all(1).mean()),
            "clipped_extra": float((d == 255).mean() - (m == 255).mean())}


def calibrate(mon=None):
    """Try both curves with gain 1, then fit the gain for the better one on unclipped pixels;
    keep a gain only if it lowers the error. -> the saved record"""
    res = {c: check(mon, gain=1.0, curve=c) for c in CURVES}
    best = min(CURVES, key=lambda c: res[c]["mean_abs"])
    gain = 1.0
    from mss import MSS
    mon = mon or _primary_monitor()
    cam = HdrCamera(mon["left"], mon["top"], gain=1.0, curve=best)
    try:
        with MSS() as sct:
            d, m = _pairs(cam, sct, mon)
    finally:
        cam.release()
    ok = (d > 8).all(1) & (d < 247).all(1) & (m > 8).all(1) & (m < 247).all(1)

    def dec(x):                               # 8-bit value -> linear light, by the chosen curve
        x = x.astype(np.float64) / 255.0
        return np.power(x, 2.2) if best == "gamma22" else np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    if ok.sum() > 1000:
        gain = float(np.median(dec(m[ok]).sum(1) / np.maximum(dec(d[ok]).sum(1), 1e-6)))
    tuned = check(mon, gain=gain, curve=best)
    if tuned["mean_abs"] >= res[best]["mean_abs"]:
        gain, tuned = 1.0, res[best]
    rec = {"curve": best, "gain": round(gain, 4), "white_nits_at_calibration": tuned["white_nits"],
           "mean_abs_error": round(tuned["mean_abs"], 3), "p99_abs_error": tuned["p99_abs"],
           "exact_pixels": round(tuned["exact"], 4), "ratio": round(tuned["ratio"], 4),
           "tried": {c: {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for c, r in res.items()},
           "made": time.strftime("%Y-%m-%d %H:%M"),
           "note": "akayuki_hdrcap --calibrate: HDR capture vs normal (GDI) capture on still pixels"}
    CALIB.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def bench(mon=None, seconds=5.0, device=None):
    mon = mon or _primary_monitor()
    cam = HdrCamera(mon["left"], mon["top"], device=device)
    try:
        cam.start(target_fps=240)
        ms, n, t0 = [], 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            a = time.perf_counter()
            with cam.lock:
                new = cam.dup.acquire(cam.buf, 20)
                b = time.perf_counter()
                if new:
                    cam.last = cam.conv()
            if new:
                n += 1
                ms.append((cam.dup.copy_ms, (time.perf_counter() - b) * 1e3))
        dt = time.perf_counter() - t0
    finally:
        cam.release()
    if not ms:
        return {"converter": cam.conv.device, "frames": 0, "note": "no new frames (static screen?)"}
    cp, cv = sorted(x[0] for x in ms), sorted(x[1] for x in ms)
    q = lambda xs, f: round(xs[min(len(xs) - 1, int(len(xs) * f))], 2)    # noqa: E731
    return {"converter": cam.conv.device, "new_frames_per_s": round(n / dt, 1),
            "copy_ms_p50": q(cp, 0.5), "copy_ms_p95": q(cp, 0.95), "convert_ms_p50": q(cv, 0.5),
            "convert_ms_p95": q(cv, 0.95)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="convert on the CPU (default: the GPU when there is one)")
    a = ap.parse_args()
    print(json.dumps(displays(), indent=1))
    dev = "cpu" if a.cpu else None
    if a.check or not (a.calibrate or a.bench):
        print(json.dumps(check(device=dev), indent=1))
    if a.calibrate:
        print(json.dumps(calibrate(), indent=1))
        print(f"saved {CALIB}")
    if a.bench:
        print(json.dumps(bench(device=dev), indent=1))


if __name__ == "__main__":
    main()
