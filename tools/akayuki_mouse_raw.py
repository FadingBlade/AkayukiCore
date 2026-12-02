#!/usr/bin/env python3
"""
AKAYUKI raw mouse counts (task 5b): reads the mouse's own movement counts through Windows Raw
Input (WM_INPUT), the same numbers the game gets, before Windows pointer speed / acceleration and
before Roblox re-centres a locked cursor. Read-only: it registers a listener and sends nothing.

    python tools/akayuki_mouse_raw.py --compare --seconds 10
        WM_INPUT counts next to pynput's cursor movement for 10 s. Move the mouse on the desktop
        (not in Roblox) first: with "Enhance pointer precision" off and pointer speed 10/20, both
        should agree. Then in Roblox: pynput goes wrong once the game locks the cursor, the
        raw counts don't (that's why the recorder logs raw counts).
    python tools/akayuki_mouse_raw.py --known-cm 10 --dpi 3600
        move the mouse exactly 10 cm to the right along a ruler, then stop: prints the counts
        against 10 cm x 3600 DPI (should match within 2%).

The recorder (akayuki_recorder.py) uses RawMouse: one thread with a message-only window,
take() -> (dx, dy) counts since the last take().
"""
import argparse
import sys
import threading
import time

WM_INPUT = 0x00FF
RIDEV_INPUTSINK = 0x00000100
RID_INPUT = 0x10000003
RIM_TYPEMOUSE = 0
MOUSE_MOVE_ABSOLUTE = 0x01
HWND_MESSAGE = -3


def _win32():
    """ctypes structures and functions (Windows only)"""
    import ctypes
    from ctypes import wintypes as W

    class RAWINPUTDEVICE(ctypes.Structure):
        _fields_ = [("usUsagePage", W.USHORT), ("usUsage", W.USHORT),
                    ("dwFlags", W.DWORD), ("hwndTarget", W.HWND)]

    class RAWINPUTHEADER(ctypes.Structure):
        _fields_ = [("dwType", W.DWORD), ("dwSize", W.DWORD), ("hDevice", W.HANDLE),
                    ("wParam", W.WPARAM)]

    class _BTN(ctypes.Structure):
        _fields_ = [("usButtonFlags", W.USHORT), ("usButtonData", W.USHORT)]

    class _BU(ctypes.Union):
        _fields_ = [("ulButtons", W.ULONG), ("s", _BTN)]

    class RAWMOUSE(ctypes.Structure):
        _fields_ = [("usFlags", W.USHORT), ("u", _BU), ("ulRawButtons", W.ULONG),
                    ("lLastX", W.LONG), ("lLastY", W.LONG), ("ulExtraInformation", W.ULONG)]

    class RAWINPUT(ctypes.Structure):
        _fields_ = [("header", RAWINPUTHEADER), ("mouse", RAWMOUSE)]

    WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)

    class WNDCLASSW(ctypes.Structure):
        _fields_ = [("style", W.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                    ("cbWndExtra", ctypes.c_int), ("hInstance", W.HINSTANCE), ("hIcon", W.HICON),
                    ("hCursor", W.HANDLE), ("hbrBackground", W.HBRUSH),
                    ("lpszMenuName", W.LPCWSTR), ("lpszClassName", W.LPCWSTR)]

    u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
    u32.DefWindowProcW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
    u32.DefWindowProcW.restype = ctypes.c_ssize_t
    u32.CreateWindowExW.argtypes = [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID]
    u32.CreateWindowExW.restype = W.HWND
    u32.GetRawInputData.argtypes = [W.HANDLE, W.UINT, W.LPVOID, ctypes.POINTER(W.UINT), W.UINT]
    u32.GetRawInputData.restype = W.UINT
    u32.RegisterRawInputDevices.argtypes = [ctypes.c_void_p, W.UINT, W.UINT]
    u32.PostMessageW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
    u32.DestroyWindow.argtypes = [W.HWND]
    k32.GetModuleHandleW.restype = W.HMODULE
    return ctypes, W, u32, k32, RAWINPUTDEVICE, RAWINPUTHEADER, RAWINPUT, WNDPROC, WNDCLASSW


class RawMouse(threading.Thread):
    """Sums WM_INPUT relative mouse counts. take() -> (dx, dy) since the last take() (ints);
    total -> (dx, dy) since start. error is set (and counts stay 0) if Raw Input isn't available."""

    def __init__(self):
        super().__init__(daemon=True, name="raw-mouse")
        self.lock = threading.Lock()
        self.dx = self.dy = 0
        self.tx = self.ty = 0
        self.events = 0
        self.absolute = 0           # events from absolute devices (tablets, remote desktop): not counted
        self.error = None
        self.ready = threading.Event()
        self.hwnd = None

    def run(self):
        if sys.platform != "win32":
            self.error = "raw mouse input needs Windows"
            self.ready.set()
            return
        try:
            ctypes, W, u32, k32, RID, RIH, RI, WNDPROC, WNDCLASSW = _win32()
            buf = RI()
            size = W.UINT(ctypes.sizeof(RI))
            hsize = ctypes.sizeof(RIH)

            def proc(hwnd, msg, wp, lp):
                if msg == WM_INPUT:
                    size.value = ctypes.sizeof(RI)
                    if u32.GetRawInputData(lp, RID_INPUT, ctypes.byref(buf), ctypes.byref(size), hsize) \
                            not in (0, 0xFFFFFFFF) and buf.header.dwType == RIM_TYPEMOUSE:
                        m = buf.mouse
                        with self.lock:
                            self.events += 1
                            if m.usFlags & MOUSE_MOVE_ABSOLUTE:
                                self.absolute += 1
                            else:
                                self.dx += m.lLastX
                                self.dy += m.lLastY
                                self.tx += m.lLastX
                                self.ty += m.lLastY
                    return 0
                return u32.DefWindowProcW(hwnd, msg, wp, lp)

            self._proc = WNDPROC(proc)                    # keep a reference (else it's freed)
            hinst = k32.GetModuleHandleW(None)
            wc = WNDCLASSW()
            wc.lpfnWndProc = self._proc
            wc.hInstance = hinst
            wc.lpszClassName = f"AkayukiRawMouse{id(self)}"
            if not u32.RegisterClassW(ctypes.byref(wc)):
                raise OSError("RegisterClassW failed")
            self.hwnd = u32.CreateWindowExW(0, wc.lpszClassName, "akayuki raw mouse", 0, 0, 0, 0, 0,
                                            W.HWND(HWND_MESSAGE), None, hinst, None)
            if not self.hwnd:
                raise OSError("CreateWindowExW failed")
            dev = RID(1, 2, RIDEV_INPUTSINK, self.hwnd)  # generic desktop / mouse, also when not focused
            if not u32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(RID)):
                raise OSError("RegisterRawInputDevices failed")
            self.ready.set()
            msg = W.MSG()
            while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                u32.TranslateMessage(ctypes.byref(msg))
                u32.DispatchMessageW(ctypes.byref(msg))
        except Exception as e:
            self.error = str(e)
        finally:
            self.ready.set()

    def start(self):
        super().start()
        self.ready.wait(2.0)
        return self

    def take(self):
        with self.lock:
            d, self.dx, self.dy = (self.dx, self.dy), 0, 0
        return d

    @property
    def total(self):
        with self.lock:
            return self.tx, self.ty

    def stop(self):
        """end the message loop (WM_QUIT to the listener thread)"""
        if sys.platform == "win32" and self.is_alive() and self.native_id:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self.native_id, 0x0012, 0, 0)


def compare(seconds):
    from pynput import mouse
    raw = RawMouse().start()
    if raw.error:
        sys.exit(f"raw input: {raw.error}")
    pos = []
    lst = mouse.Listener(on_move=lambda x, y: pos.append((x, y)))
    lst.start()
    print(f"move the mouse for {seconds:.0f} s ...")
    t0 = time.time()
    last = (0, 0)
    while time.time() - t0 < seconds:
        time.sleep(1.0)
        tx, ty = raw.total
        px = sum(abs(b[0] - a[0]) for a, b in zip(pos, pos[1:]))
        py = sum(abs(b[1] - a[1]) for a, b in zip(pos, pos[1:]))
        print(f"  raw counts net ({tx:+7d}, {ty:+7d})   pynput cursor path |dx| {px:7.0f} |dy| {py:7.0f} px")
        last = (tx, ty)
    lst.stop()
    raw.stop()
    net = (pos[-1][0] - pos[0][0], pos[-1][1] - pos[0][1]) if len(pos) > 1 else (0, 0)
    print(f"\nnet movement: raw {last}  pynput {net} px  ({raw.events} raw events, "
          f"{len(pos)} pynput moves, {raw.absolute} absolute events ignored)")
    if net != (0, 0) and abs(net[0]) > 50:
        print(f"ratio pynput px / raw count (x): {net[0] / max(1, abs(last[0])) * (1 if last[0] >= 0 else -1):.3f} "
              "(1.000 with pointer speed 10/20 and Enhance pointer precision off, on the desktop)")


def known(cm, dpi):
    raw = RawMouse().start()
    if raw.error:
        sys.exit(f"raw input: {raw.error}")
    print(f"move the mouse {cm} cm to the right along a ruler, then hold still for 2 s ...")
    still, lastx = 0.0, None
    while True:
        time.sleep(0.25)
        tx, ty = raw.total
        if tx != 0 and tx == lastx:
            still += 0.25
            if still >= 2.0:
                break
        else:
            still = 0.0
        lastx = tx
    raw.stop()
    expect = cm / 2.54 * dpi
    err = (tx - expect) / expect * 100
    print(f"counts x {tx}, y {ty}; expected {expect:.0f} for {cm} cm at {dpi} DPI: {err:+.1f}% "
          f"({'OK, within 2%' if abs(err) <= 2 else 'more than 2% off: check DPI and the distance'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true", help="WM_INPUT counts vs pynput cursor movement")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--known-cm", type=float, help="known distance check (cm along a ruler)")
    ap.add_argument("--dpi", type=float, default=3600)
    ap.add_argument("--selftest", action="store_true", help="register, run 1 s, stop (no movement needed)")
    a = ap.parse_args()
    if a.known_cm:
        known(a.known_cm, a.dpi)
    elif a.compare:
        compare(a.seconds)
    else:
        raw = RawMouse().start()
        time.sleep(1.0)
        print(f"raw input {'error: ' + raw.error if raw.error else 'registered'}; "
              f"{raw.events} events in 1 s, counts {raw.total}")
        raw.stop()
        raw.join(2)
        print(f"thread stopped: {not raw.is_alive()}")


if __name__ == "__main__":
    main()
