REM REFERENCE from docs/akayuki_design.md section 3
py -3.13 -m venv .venv-live
.venv-live\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv-live\Scripts\pip install ultralytics dxcam opencv-python numpy pynput tensorrt onnxruntime-gpu

py -3.15 -m venv .venv-lab
.venv-lab\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv-lab\Scripts\pip install ultralytics numpy scikit-learn
