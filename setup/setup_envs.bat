@echo off
setlocal EnableDelayedExpansion
REM AKAYUKI environments (design section 3, gap report task 1a). Double-click it or run it from anywhere:
REM it switches to the project folder (the one above setup\) first.
REM   .venv-live  Python 3.13: live coach + bot   (pinned: setup\requirements-live.txt, do not upgrade)
REM   .venv-lab   Python 3.15: training / lab     (pinned: setup\requirements-lab.txt). Optional: without
REM               Python 3.15 it is skipped and the launcher trains in .venv-live.
REM What gets installed depends on this PC:
REM   NVIDIA RTX 20-series or newer, driver 580+  PyTorch for CUDA 13.4 (+ TensorRT, requirements-tensorrt.txt)
REM   anything else (AMD, Intel, GTX 16/10-series and older, no GPU)
REM                                               PyTorch for the CPU + ONNX Runtime DirectML: the coach plays
REM                                               in ONNX mode on any DirectX 12 GPU
REM A venv only counts as done once its install finished (marker file .venv-*\akayuki_ok), so running this
REM again after a failed download finishes the job. The old global setup (setup\requirements.txt) is untouched.
REM One OpenCV per env: both use opencv-python-headless. ultralytics pulls in opencv-python,
REM so it is removed again and headless reinstalled (they share the cv2 folder).
cd /d "%~dp0.."

REM ---- Python
if defined AKAYUKI_PY313 (
  set "PY313="%AKAYUKI_PY313%""
  if not exist "%AKAYUKI_PY313%" (
    echo The configured Python 3.13 was not found: %AKAYUKI_PY313%
    goto :fail
  )
) else (
  where py >nul 2>nul
  if errorlevel 1 (
    echo Python's "py" launcher was not found. Install Python 3.13 from https://www.python.org/downloads/windows/
    echo ^(64-bit installer; leave "py launcher" ticked^), then run this again.
    goto :fail
  )
  set "PY313=py -3.13"
)
%PY313% -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if errorlevel 1 (
  echo Python 3.13 ^(64-bit^) was not found. Install it from https://www.python.org/downloads/windows/ and run this again.
  if not defined AKAYUKI_PY313 (
    echo Installed versions:
    py -0
  )
  goto :fail
)

REM ---- the trained models must be real files, not Git LFS stubs
findstr /b /c:"version https://git-lfs" models\blade_net.pt >nul 2>nul
if not errorlevel 1 (
  echo The model files are Git LFS placeholders, not the real files.
  echo Install Git LFS ^(https://git-lfs.com^), then in this folder run:
  echo     git lfs install
  echo     git lfs pull
  echo ^(GitHub's "Download ZIP" may leave them out too: clone with git instead.^)
  goto :fail
)

REM ---- which PyTorch: CUDA needs an NVIDIA GPU of compute capability 7.5+ (RTX 20 / GTX 16-series or newer)
REM and a driver that supports CUDA 13 (580 or newer)
set "GPU=cpu"
set "CC="
set "DRV="
set /a CCN=0, DRVMAJ=0
for /f "tokens=1,2 delims=, " %%a in ('nvidia-smi --query-gpu^=compute_cap^,driver_version --format^=csv^,noheader 2^>nul') do (
  if not defined CC (set "CC=%%a" & set "DRV=%%b")
)
if defined CC (
  set /a CCN=!CC:.=! 2>nul
  for /f "tokens=1 delims=." %%m in ("!DRV!") do set /a DRVMAJ=%%m 2>nul
  if !CCN! GEQ 75 (
    if !DRVMAJ! GEQ 580 (
      set "GPU=cuda"
    ) else (
      echo NVIDIA driver !DRV! is too old for CUDA 13: update it ^(https://www.nvidia.com/drivers^) and run this again
      echo to train on the GPU. Carrying on with the CPU build for now.
    )
  ) else (
    echo This NVIDIA GPU ^(compute capability !CC!^) is too old for PyTorch 2.15's CUDA builds.
    echo Installing the CPU build + DirectML: the coach plays in ONNX mode on this GPU.
  )
) else (
  nvidia-smi >nul 2>nul
  if not errorlevel 1 echo Could not read the NVIDIA GPU's details ^(old driver?^): installing the CPU build.
)
set "TORCH_IDX="
if "%GPU%"=="cuda" set "TORCH_IDX=--extra-index-url https://download.pytorch.org/whl/cu134"
echo PyTorch build for this PC: %GPU%

REM ---- .venv-live (Python 3.13)
if not exist .venv-live\akayuki_ok (
  if not exist .venv-live\Scripts\python.exe %PY313% -m venv .venv-live || goto :fail
  .venv-live\Scripts\python -m pip install -r setup\requirements-live.txt !TORCH_IDX!
  if errorlevel 1 (
    if "!GPU!"=="cuda" (
      echo CUDA dependency installation failed. Retrying with CPU PyTorch.
      set "GPU=cpu"
      set "TORCH_IDX="
      .venv-live\Scripts\python -m pip uninstall -y torch || goto :fail
      .venv-live\Scripts\python -m pip install -r setup\requirements-live.txt !TORCH_IDX! || goto :fail
    ) else (
      goto :fail
    )
  )
  if "!GPU!"=="cuda" (
    .venv-live\Scripts\python -m pip install -r setup\requirements-tensorrt.txt || echo ^(TensorRT is optional ^(pose engine^): skipped^)
  ) else (
    .venv-live\Scripts\python -m pip install onnxruntime-directml==1.24.4
    if errorlevel 1 echo DirectML could not be installed. The coach will use PyTorch on the CPU instead.
  )
  echo !GPU!> .venv-live\akayuki_ok
)

REM ---- .venv-lab (Python 3.15, optional)
py -3.15 -c "pass" >nul 2>nul
if errorlevel 1 (
  echo Python 3.15 not found: skipping .venv-lab. Training runs in .venv-live; the pose model and the
  echo depth teacher need .venv-lab ^(install Python 3.15 and run this again^).
) else if not exist .venv-lab\akayuki_ok (
  if not exist .venv-lab\Scripts\python.exe py -3.15 -m venv .venv-lab || goto :fail
  .venv-lab\Scripts\python -m pip install -r setup\requirements-lab.txt %TORCH_IDX% || goto :fail
  .venv-lab\Scripts\python -m pip uninstall -y opencv-python
  .venv-lab\Scripts\python -m pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95 || goto :fail
  echo %GPU%> .venv-lab\akayuki_ok
)

if exist .venv-live\Scripts\python.exe .venv-live\Scripts\python tools\akayuki_check.py --quick
if exist .venv-lab\Scripts\python.exe .venv-lab\Scripts\python tools\akayuki_check.py --quick
echo.
echo Done. Start the launcher with:  py akayuki.py
if not "%AKAYUKI_NO_PAUSE%"=="1" pause
exit /b 0

:fail
echo.
echo Setup did not finish. Fix the problem above and run setup\setup_envs.bat again: it carries on where it stopped.
if not "%AKAYUKI_NO_PAUSE%"=="1" pause
exit /b 1
