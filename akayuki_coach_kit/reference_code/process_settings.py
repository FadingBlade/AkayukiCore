# REFERENCE CODE from docs/akayuki_design.md. Status: reference snippet from the design doc
import ctypes, os, torch
ctypes.windll.winmm.timeBeginPeriod(1)                     # 1 ms sleep accuracy
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL
torch.set_num_threads(1)                                   # CPU-side GRU: one thread, no thread-pool wake-ups
torch.backends.cudnn.benchmark = True                      # fixed shapes: pick the fastest kernels once
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")      # faster start-up
