"""
inference.py — YOLOv8 inference logic
Loads the trained model once at startup and reuses it for all requests.
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image

# ─── Load Model ───────────────────────────────────────────────────────────────
# Ultralytics YOLO is imported lazily so the server starts even if weights
# aren't present yet (useful during initial setup).
try:
    from ultralytics import YOLO
    WEIGHTS_PATH = Path(os.getenv("MODEL_WEIGHTS", "weights/best.pt"))
    if WEIGHTS_PATH.exists():
        model = YOLO(str(WEIGHTS_PATH))
        print(f"[inference] Model loaded from {WEIGHTS_PATH}")
    else:
        # Fall back to pretrained nano model for testing
        print(f"[inference] WARNING: {WEIGHTS_PATH} not found. Loading YOLOv8n fallback.")
        model = YOLO("yolov8n.pt")
except Exception as e:
    print(f"[inference] ERROR loading model: {e}")
    model = None

CONFIDENCE_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.35))

# ─── Run Inference ────────────────────────────────────────────────────────────
def run_inference(image: Image.Image) -> list[dict]:
    """
    Run YOLOv8 on a PIL image.
    Returns a list of detections:
      [{ "label": str, "confidence": float, "bbox": [x1,y1,x2,y2] }, ...]
    """
    if model is None:
        raise RuntimeError("Model not loaded")

    results = model.predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False
    )

    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names[cls_id]

            detections.append({
                "label": label,
                "confidence": round(conf, 3),
                "bbox": [round(x1), round(y1), round(x2), round(y2)]
            })

    # Sort by confidence descending
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def reload_model():
    """Hot-reload the model weights after retraining."""
    global model
    WEIGHTS_PATH = Path(os.getenv("MODEL_WEIGHTS", "weights/best.pt"))
    if WEIGHTS_PATH.exists():
        from ultralytics import YOLO
        model = YOLO(str(WEIGHTS_PATH))
        print("[inference] Model reloaded from disk.")
    else:
        print("[inference] Reload failed: weights not found.")