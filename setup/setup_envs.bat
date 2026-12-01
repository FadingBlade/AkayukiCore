@echo off
REM AKAYUKI environments (design section 3, gap report task 1a). Double-click it or run it from anywhere:
REM it switches to the project folder (the one above setup\) first.
REM   .venv-live  Python 3.13: live coach + bot   (pinned: setup\requirements-live.txt, do not upgrade)
REM   .venv-lab   Python 3.15: training / lab     (pinned: setup\requirements-lab.txt)
REM The old global Python setup (setup\requirements.txt) is untouched and keeps working.
REM One OpenCV per env: both use opencv-python-headless. ultralytics pulls in opencv-python,
REM so it is removed again and headless reinstalled (they share the cv2 folder).
cd /d "%~dp0.."

if not exist .venv-live\Scripts\python.exe (
  py -3.13 -m venv .venv-live
  .venv-live\Scripts\python -m pip install -r setup\requirements-live.txt --extra-index-url https://download.pytorch.org/whl/cu134
)

if not exist .venv-lab\Scripts\python.exe (
  py -3.15 -m venv .venv-lab
  .venv-lab\Scripts\python -m pip install -r setup\requirements-lab.txt --extra-index-url https://download.pytorch.org/whl/cu134
  .venv-lab\Scripts\python -m pip uninstall -y opencv-python
  .venv-lab\Scripts\python -m pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95
)

.venv-live\Scripts\python tools\akayuki_check.py --quick
.venv-lab\Scripts\python tools\akayuki_check.py --quick
