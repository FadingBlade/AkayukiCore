# REFERENCE CODE from docs/akayuki_design.md. Status: reference snippet from the design doc
from ultralytics import YOLO
YOLO("best.pt").export(format="engine", quantize=16, imgsz=640, device=0)   # FP16 engine
# INT8 (quantize=8) only if FP16 misses the latency target; it needs calibration images
# and you must re-check windup recall afterwards
