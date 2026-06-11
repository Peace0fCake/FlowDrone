# Runs YOLO inference on a frame, returns raw supervision Detections (no tracking)
#
# OpenVINO: export your model once with:
#   yolo export model=model.pt format=openvino
# Then set MODEL_PATH = "model_openvino_model/" in config.py.
# Ultralytics loads OpenVINO models transparently — no code change needed.

import supervision as sv
from ultralytics import YOLO
import config

_model = None


def _init():
    global _model
    _model = YOLO(config.MODEL_PATH)


def run(frame):
    """Return sv.Detections for vehicle classes in the frame. No tracker IDs assigned here."""
    if _model is None:
        _init()
    results = _model(
        frame,
        conf=config.CONFIDENCE_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        classes=config.VEHICLE_CLASSES,
        verbose=False,
    )[0]
    return sv.Detections.from_ultralytics(results)
