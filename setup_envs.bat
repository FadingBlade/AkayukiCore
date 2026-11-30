@echo off
REM AKAYUKI environments (design section 3, gap report task 1a). Run from the project folder.
REM   .venv-live  Python 3.13: live coach + bot   (pinned: requirements-live.txt, do not upgrade)
REM   .venv-lab   Python 3.15: training / lab     (pinned: requirements-lab.txt)
REM The old global Python setup (requirements.txt) is untouched and keeps working.
REM One OpenCV per env: both use opencv-python-headless. ultralytics pulls in opencv-python,
REM so it is removed again and headless reinstalled (they share the cv2 folder).

if not exist .venv-live\Scripts\python.exe (
  py -3.13 -m venv .venv-live
  .venv-live\Scripts\python -m pip install -r requirements-live.txt --extra-index-url https://download.pytorch.org/whl/cu134
)

if not exist .venv-lab\Scripts\python.exe (
  py -3.15 -m venv .venv-lab
  .venv-lab\Scripts\python -m pip install -r requirements-lab.txt --extra-index-url https://download.pytorch.org/whl/cu134
  .venv-lab\Scripts\python -m pip uninstall -y opencv-python
  .venv-lab\Scripts\python -m pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95
)

.venv-live\Scripts\python akayuki_check.py --quick
.venv-lab\Scripts\python akayuki_check.py --quick
