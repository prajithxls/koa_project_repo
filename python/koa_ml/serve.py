"""
FastAPI app: POST /api/predict (multipart image), static dashboard at /.

Run from python folder:
  uvicorn koa_ml.serve:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from koa_ml.predict import get_predictor

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

app = FastAPI(title="KOA Classification")


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=500, detail="Missing static/index.html")
    return FileResponse(index_path)


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name")
    content_type = (file.content_type or "").lower()
    allowed = ("image/",)
    if not any(content_type.startswith(a) for a in allowed):
        # Some clients omit content_type; still try if extension looks like image
        name = file.filename.lower()
        if not name.endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")):
            raise HTTPException(
                status_code=400,
                detail="Upload an image file (png, jpg, jpeg, bmp, etc.)",
            )
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file")
        pred = get_predictor().predict_bytes(data)
        return {"grade": pred["grade"], "probabilities": pred["probabilities"]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e!s}") from e
