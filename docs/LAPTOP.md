# AKAYUKI coach on the laptop

The laptop plays; the desktop trains. On the laptop the coach uses the desktop's trained models,
frozen at export time, as FP16 ONNX files on the Radeon iGPU (DirectML). It never trains. Every
session goes to `outbox/`, and you send that back to the desktop.

## Setup (once)
1. Install **Python 3.13** (onnxruntime-directml has no builds for newer Pythons yet).
2. Unzip `akayuki_laptop_bundle.zip` (made on the desktop in `dist/`) into a folder, open a terminal there, and run:
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r setup/requirements_laptop.txt
   python tools/akayuki_laptop.py check
   ```
   `check` shows whether DirectML is working, how long one reading takes against the budget
   (12 readings/s = 83 ms), and runs the calibration images.

## Playing
```
python tools/akayuki_coach.py --laptop
```
Compared with the desktop: 12 readings/s instead of 30, no close-ups of far enemies, slower
cursor / flash watchers, and 2 CPU cores left for Roblox. Live advice still works (coach and
sword models on DirectML). The session's data, video and frames for labelling are saved to
`outbox/`.

Tips for 8 GB of RAM: close Chrome / Discord while playing. `--no-video` saves CPU but then
the desktop can't re-read the session with its better vision.

## Sending sessions back
```
python tools/akayuki_laptop.py pack
```
That makes `dist/akayuki_sessions_<time>.zip` with everything recorded since the last pack. Copy
it to the desktop and run there (with the path to where you copied it):
```
python tools/akayuki_laptop.py import akayuki_sessions_<time>.zip --train
```
It goes into the desktop's `data/sessions`, `data/video` and `data/blade_frames`.
The desktop re-reads the sessions with its full vision, retrains, and builds a new
`dist/akayuki_laptop_bundle.zip`. Unzip that over the laptop folder (your `outbox/` is kept) to play
with the updated models.
