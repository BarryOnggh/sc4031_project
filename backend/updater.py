"""
updater.py — Online model updating logic

When a user submits a correction (image + correct label), we:
1. Save the image into the feedback dataset folder
2. Every N samples, trigger an incremental YOLOv8 retrain
3. Reload the model weights after retraining
"""

import os
import threading
import time
import shutil
from pathlib import Path
from PIL import Image
import yaml

FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "feedback_data"))
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", "weights"))
RETRAIN_EPOCHS = int(os.getenv("RETRAIN_EPOCHS", 5))  # quick incremental retrain

# ─── Setup ────────────────────────────────────────────────────────────────────
def _ensure_dirs():
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    (FEEDBACK_DIR / "images" / "train").mkdir(parents=True, exist_ok=True)
    (FEEDBACK_DIR / "labels" / "train").mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

_ensure_dirs()

# ─── Track sample count across restarts ───────────────────────────────────────
def count_feedback_samples() -> int:
    img_dir = FEEDBACK_DIR / "images" / "train"
    return len(list(img_dir.glob("*.jpg")))


def save_feedback_sample(image: Image.Image, label: str) -> int:
    """
    Save image + a YOLO-format label file.
    For simplicity, the label covers the full image (one object per image).
    Returns total sample count after saving.
    """
    _ensure_dirs()
    idx = count_feedback_samples()
    filename = f"feedback_{idx:05d}"

    # Save image
    img_path = FEEDBACK_DIR / "images" / "train" / f"{filename}.jpg"
    image.save(str(img_path), "JPEG", quality=90)

    # Build class list (append new labels as discovered)
    classes = _load_classes()
    if label not in classes:
        classes.append(label)
        _save_classes(classes)

    cls_id = classes.index(label)

    # Save YOLO label: <class_id> <cx> <cy> <w> <h>  (full image bbox)
    label_path = FEEDBACK_DIR / "labels" / "train" / f"{filename}.txt"
    label_path.write_text(f"{cls_id} 0.5 0.5 1.0 1.0\n")

    print(f"[updater] Saved sample {idx}: label='{label}' cls_id={cls_id}")
    return idx + 1


def _load_classes() -> list[str]:
    classes_file = FEEDBACK_DIR / "classes.txt"
    if classes_file.exists():
        return [l.strip() for l in classes_file.read_text().splitlines() if l.strip()]
    return []


def _save_classes(classes: list[str]):
    (FEEDBACK_DIR / "classes.txt").write_text("\n".join(classes) + "\n")


# ─── Retrain ──────────────────────────────────────────────────────────────────
_retrain_lock = threading.Lock()

def trigger_retrain():
    """Trigger retraining in a background thread (non-blocking)."""
    thread = threading.Thread(target=_retrain_worker, daemon=True)
    thread.start()
    print("[updater] Retraining started in background thread.")


def _retrain_worker():
    if not _retrain_lock.acquire(blocking=False):
        print("[updater] Retrain already in progress, skipping.")
        return
    try:
        classes = _load_classes()
        if not classes:
            print("[updater] No classes found, skipping retrain.")
            return

        # Write data.yaml for YOLOv8
        data_yaml = {
            "path": str(FEEDBACK_DIR.resolve()),
            "train": "images/train",
            "val": "images/train",   # reuse train as val for small incremental datasets
            "nc": len(classes),
            "names": classes
        }
        yaml_path = FEEDBACK_DIR / "data.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data_yaml, f)

        print(f"[updater] Starting retrain: {len(classes)} classes, {RETRAIN_EPOCHS} epochs")
        start = time.time()

        from ultralytics import YOLO
        base_weights = WEIGHTS_DIR / "best.pt"
        if not base_weights.exists():
            base_weights = "yolov8n.pt"  # start from pretrained if no custom weights

        retrain_model = YOLO(str(base_weights))
        results = retrain_model.train(
            data=str(yaml_path),
            epochs=RETRAIN_EPOCHS,
            imgsz=320,          # smaller image size for faster incremental training
            batch=8,
            project=str(WEIGHTS_DIR),
            name="retrain",
            exist_ok=True,
            verbose=False
        )

        # Copy best weights back to weights/best.pt
        new_best = WEIGHTS_DIR / "retrain" / "weights" / "best.pt"
        if new_best.exists():
            shutil.copy(str(new_best), str(WEIGHTS_DIR / "best.pt"))
            print(f"[updater] Retrain complete in {round(time.time()-start, 1)}s. Reloading model.")
            import inference as infer_module
            infer_module.reload_model()
        else:
            print("[updater] Retrain finished but best.pt not found.")

    except Exception as e:
        print(f"[updater] Retrain error: {e}")
    finally:
        _retrain_lock.release()