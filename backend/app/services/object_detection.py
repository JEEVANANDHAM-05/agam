"""
Object detection service using YOLOv8 (if ultralytics package & model are present).
Gracefully returns empty detection list if dependencies are missing.
"""
import os

_yolo_model = None

try:
    from ultralytics import YOLO
    _model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "yolov8n.pt")
    if os.path.exists(_model_path):
        _yolo_model = YOLO(_model_path)
except Exception:
    _yolo_model = None


def detect_property_objects(image_path: str) -> list[dict]:
    """
    Detect objects in a property image using YOLOv8.
    Returns list of dicts: [{'label': 'sofa', 'confidence': 0.92}]
    """
    if _yolo_model is None or not os.path.exists(image_path):
        return []

    try:
        results = _yolo_model(image_path, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf >= 0.50:
                    cls_id = int(box.cls[0])
                    label = _yolo_model.names.get(cls_id, "object")
                    detections.append({"label": label, "confidence": round(conf, 2)})
        return detections
    except Exception:
        return []
