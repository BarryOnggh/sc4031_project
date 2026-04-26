"""
VisionEdge — FastAPI Backend
Handles: inference, online model updating, health check
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import time
import io
import os
import shutil
from pathlib import Path
from PIL import Image
import inference as infer_module
import updater

app = FastAPI(title="VisionEdge API", version="1.0.0")

# Allow requests from any origin (needed for browser → server communication)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Health Check ─────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": infer_module.model is not None,
        "feedback_samples": updater.count_feedback_samples()
    }

# ─── Inference ────────────────────────────────────────────────────────────────
@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    """
    Receive an image from the IoT device (phone),
    run YOLOv8 inference, return bounding boxes.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    start = time.time()
    detections = infer_module.run_inference(image)
    elapsed_ms = round((time.time() - start) * 1000, 1)

    return JSONResponse({
        "detections": detections,
        "inference_time_ms": elapsed_ms,
        "image_size": [image.width, image.height]
    })

# ─── Online Model Updating ────────────────────────────────────────────────────
@app.post("/update")
async def update_model(
    file: UploadFile = File(...),
    label: str = Form(...)
):
    """
    Receive a labelled image from the user (feedback),
    save it, and trigger incremental model retraining.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    label = label.strip().lower().replace(" ", "_")
    if not label:
        raise HTTPException(status_code=400, detail="Label cannot be empty")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Save labelled image to feedback folder
    sample_count = updater.save_feedback_sample(image, label)

    # Trigger retraining if enough new samples have accumulated
    retrain_triggered = False
    if sample_count % int(os.getenv("RETRAIN_EVERY", 10)) == 0:
        updater.trigger_retrain()
        retrain_triggered = True

    return JSONResponse({
        "message": f"Sample saved (total: {sample_count}). Retrain triggered: {retrain_triggered}",
        "label": label,
        "total_samples": sample_count,
        "retrain_triggered": retrain_triggered
    })

# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=4       # supports multiple concurrent users
    )