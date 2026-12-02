@echo off
rem Open X-AnyLabeling 4.3.4 on the pose frames with the fixed label list (docs/pose_labelling.md).
rem   pose\label.bat                     data\pose\frames  (the full set)
rem   pose\label.bat data\pose_trial\frames
rem Installed per user (Windows CPU build, no admin) in %LOCALAPPDATA%\Programs\X-AnyLabeling.
rem --nodata: images are not copied into the .json. --validatelabel exact: only names from
rem pose\labels.txt. --no-auto-update-check: stays on 4.3.4 while you label.
setlocal
cd /d "%~dp0.."
set "XAL=%LOCALAPPDATA%\Programs\X-AnyLabeling\X-AnyLabeling.exe"
if not exist "%XAL%" (
  echo X-AnyLabeling is not installed: get X-AnyLabeling-v4.3.4-Windows-CPU-Setup.exe from
  echo github.com/CVHub520/X-AnyLabeling/releases/tag/v4.3.4 and install it for your user.
  exit /b 1
)
set "DIR=%~1"
if "%DIR%"=="" set "DIR=data\pose\frames"
if not exist "%DIR%" (
  echo %DIR% does not exist yet: run pose\sample_frames.py and pose\prelabel.py first.
  exit /b 1
)
for %%I in ("%DIR%") do set "DIR=%%~fI"
start "" "%XAL%" --filename "%DIR%" --labels "%CD%\pose\labels.txt" --nodata --validatelabel exact --no-auto-update-check
