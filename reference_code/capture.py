# REFERENCE CODE from docs/akayuki_design.md. Status: needs Windows + DXcam
# capture.py
import ctypes, ctypes.wintypes as wt, threading, time, dxcam
user32 = ctypes.windll.user32

def roblox_rect():
    hwnd = user32.FindWindowW(None, "Roblox")
    if not hwnd: return None, None
    r = wt.RECT(); user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wt.POINT(0, 0); user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return hwnd, (pt.x, pt.y, pt.x + r.right, pt.y + r.bottom)

class LatestSlot:                      # verified in test 1: never serves a stale frame
    def __init__(self):
        self._item, self._seq, self._cv = None, 0, threading.Condition()
    def put(self, item):
        with self._cv:
            self._item, self._seq = item, self._seq + 1; self._cv.notify_all()
    def get_newer_than(self, seq, timeout=0.1):
        with self._cv:
            self._cv.wait_for(lambda: self._seq > seq, timeout=timeout)
            return self._seq, self._item

class Capture(threading.Thread):
    def __init__(self, out, stop, fps=144):
        super().__init__(daemon=True, name="capture")
        self.out, self.stop, self.fps = out, stop, fps
    def run(self):
        cam = dxcam.create(output_color="BGR")
        _, region = roblox_rect()
        cam.start(region=region, target_fps=self.fps)
        last_check = time.perf_counter()
        try:
            while not self.stop.is_set():
                got = cam.get_latest_frame(with_timestamp=True)
                if got is not None:
                    frame, t_present = got
                    self.out.put((time.perf_counter(), t_present, frame))
                if time.perf_counter() - last_check > 1.0:          # window moved/resized?
                    last_check = time.perf_counter()
                    _, r = roblox_rect()
                    if r and r != region:
                        cam.stop(); region = r; cam.start(region=region, target_fps=self.fps)
        finally:
            cam.stop()
