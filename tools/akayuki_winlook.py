"""
Windows window look for the launcher (akayuki_qt.py): dark title bar and see-through blur.

Windows 10 and 11. Every call is guarded: on another OS, an older build, or if the call fails,
it does nothing and returns False, so the launcher just keeps the normal look.

- dark_title_bar(hwnd): DWM immersive dark mode. Attribute 20 from Windows 10 20H1 (build 19041),
  19 on 1809-1909. Earlier builds ignore it.
- blur_behind(hwnd): the classic Windows 10 blur behind the window (ACCENT_ENABLE_BLURBEHIND).
  Not the acrylic accent: on Windows 10 acrylic makes dragging the window lag.
  The Qt window needs WA_TranslucentBackground set before it is shown.
"""
import ctypes
import sys

WIN = sys.platform == "win32"


def _hwnd(widget):
    return int(widget.winId())


def dark_title_bar(widget):
    if not WIN:
        return False
    try:
        from ctypes import wintypes
        dwm = ctypes.windll.dwmapi
        dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        on = ctypes.c_int(1)
        for attr in (20, 19):
            if dwm.DwmSetWindowAttribute(_hwnd(widget), attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                return True
    except Exception:
        pass
    return False


class _Accent(ctypes.Structure):
    _fields_ = [("AccentState", ctypes.c_int), ("AccentFlags", ctypes.c_int),
                ("GradientColor", ctypes.c_uint), ("AnimationId", ctypes.c_int)]


class _CompositionData(ctypes.Structure):
    _fields_ = [("Attribute", ctypes.c_int), ("Data", ctypes.c_void_p), ("SizeOfData", ctypes.c_size_t)]


def blur_behind(widget, on=True):
    if not WIN:
        return False
    try:
        accent = _Accent(3 if on else 0, 0, 0, 0)          # 3 = ACCENT_ENABLE_BLURBEHIND, 0 = off
        data = _CompositionData(19, ctypes.cast(ctypes.pointer(accent), ctypes.c_void_p),   # 19 = WCA_ACCENT_POLICY
                                ctypes.sizeof(accent))
        from ctypes import wintypes
        fn = ctypes.windll.user32.SetWindowCompositionAttribute
        fn.argtypes = [wintypes.HWND, ctypes.POINTER(_CompositionData)]
        return bool(fn(_hwnd(widget), ctypes.byref(data)))
    except Exception:
        return False
