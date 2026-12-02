@echo off
rem Open the guided pose labeller, pose\label_tool.py (docs/pose_labelling.md, "Labelling with label_tool").
rem   pose\label_tool.bat                        data\pose\frames  (the full set)
rem   pose\label_tool.bat data\pose_trial\frames
rem X-AnyLabeling (pose\label.bat) still works on the same files as a fallback.
setlocal
cd /d "%~dp0.."
set "PY=.venv-live\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv-lab\Scripts\python.exe"
if not exist "%PY%" (
  echo Neither .venv-live nor .venv-lab exists: run setup\setup_envs.bat first.
  exit /b 1
)
set "DIR=%~1"
if "%DIR%"=="" set "DIR=data\pose\frames"
if not exist "%DIR%" (
  echo %DIR% does not exist yet: run pose\sample_frames.py and pose\prelabel.py first.
  exit /b 1
)
"%PY%" pose\label_tool.py "%DIR%"
if errorlevel 1 pause
