"""
train.py — Train YOLOv8 on your custom fruit/egg dataset

USAGE:
    python train.py

Before running:
1. Download a dataset from Roboflow or Kaggle in YOLO format
2. Update DATA_YAML below to point to your dataset's data.yaml
3. Run this script — it will save best.pt to runs/train/exp/weights/best.pt
4. Copy best.pt to backend/weights/best.pt before deploying to Azure
"""

from ultralytics import YOLO
import torch
import time

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_YAML    = "training/data.yaml"      # path to your dataset's data.yaml
BASE_MODEL   = "yolov8n.pt"     # nano model — good balance of speed/accuracy for IoT offloading
EPOCHS       = 50
IMAGE_SIZE   = 640
BATCH_SIZE   = 16               # reduce to 8 if you run out of GPU memory
OUTPUT_DIR   = "runs/train"
RUN_NAME     = "fruit_egg_detector"

# ─── Train ────────────────────────────────────────────────────────────────────
def train():
    print("=" * 60)
    print("VisionEdge — YOLOv8 Training")
    print("=" * 60)
    print(f"  Base model  : {BASE_MODEL}")
    print(f"  Dataset     : {DATA_YAML}")
    print(f"  Epochs      : {EPOCHS}")
    print(f"  Image size  : {IMAGE_SIZE}")
    print(f"  Batch size  : {BATCH_SIZE}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device      : {device}")
    print("=" * 60)

    model = YOLO(BASE_MODEL)
    start = time.time()

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=device,
        project=OUTPUT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        # Augmentation — helpful for small datasets
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
    )

    elapsed = round(time.time() - start, 1)
    print("\n" + "=" * 60)
    print(f"Training complete in {elapsed}s")

    # Print final metrics
    metrics = model.val()
    map50    = round(float(metrics.box.map50) * 100, 2)
    map50_95 = round(float(metrics.box.map) * 100, 2)
    print(f"  mAP@0.5      : {map50}%")
    print(f"  mAP@0.5:0.95 : {map50_95}%")
    print(f"\nBest weights saved to: {OUTPUT_DIR}/{RUN_NAME}/weights/best.pt")
    print("Copy best.pt to backend/weights/best.pt before deploying.")
    print("=" * 60)

    # Write results to README for submission
    with open("TRAINING_RESULTS.md", "w") as f:
        f.write(f"# Training Results\n\n")
        f.write(f"| Parameter | Value |\n|---|---|\n")
        f.write(f"| Base Model | {BASE_MODEL} |\n")
        f.write(f"| Dataset | {DATA_YAML} |\n")
        f.write(f"| Epochs | {EPOCHS} |\n")
        f.write(f"| Image Size | {IMAGE_SIZE} |\n")
        f.write(f"| Device | {device} |\n")
        f.write(f"| Training Time | {elapsed}s |\n")
        f.write(f"| mAP@0.5 | {map50}% |\n")
        f.write(f"| mAP@0.5:0.95 | {map50_95}% |\n")
    print("Results written to TRAINING_RESULTS.md")

if __name__ == "__main__":
    train()