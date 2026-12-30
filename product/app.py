import hashlib
import io
import os
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

import database
import inspector
from config import ALLOWED_FORMATS, IMAGES_DIR, MAX_FILE_MB, MAX_PIXELS, MIN_SIDE, PRODUCT
from report import make_report

class Review(BaseModel):
    human_decision: Literal["PASS", "FAIL"]
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field(default="", max_length=1000)

@asynccontextmanager
async def lifespan(app):
    database.create_table()
    inspector.load_models()
    yield

app = FastAPI(title="VisionGuard AI", lifespan=lifespan)

def read_image(content):
    if len(content) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_FILE_MB} MB")
    try:
        image = Image.open(io.BytesIO(content), formats=ALLOWED_FORMATS)
        width, height = image.size
        # The size is checked before the pixels are read
        if width * height > MAX_PIXELS:
            raise HTTPException(413, "The image has too many pixels")
        if min(width, height) < MIN_SIDE:
            raise HTTPException(422, f"Each side must be at least {MIN_SIDE} pixels")
        return image.convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "The file is not a valid JPEG or PNG image")

def find_or_404(inspection_id):
    row = database.get_inspection(inspection_id)
    if row is None:
        raise HTTPException(404, "Inspection not found")
    return row

def overlay_path(inspection_id):
    return os.path.join(IMAGES_DIR, f"{inspection_id}_overlay.jpg")

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "detector" in inspector.MODELS}

@app.post("/inspect", status_code=201)
def inspect(file: UploadFile):
    # Read one byte more than the limit, to know if the file is too large
    content = file.file.read(MAX_FILE_MB * 1024 * 1024 + 1)
    image = read_image(content)
    result, overlay = inspector.inspect_board(image)

    # Save the pictures
    inspection_id = uuid.uuid4().hex
    os.makedirs(IMAGES_DIR, exist_ok=True)
    with open(os.path.join(IMAGES_DIR, f"{inspection_id}_original"), "wb") as f:
        f.write(content)
    overlay.save(overlay_path(inspection_id), quality=90)

    # Save the record
    database.save_inspection({
        "id": inspection_id,
        "created_at": database.now(),
        "file_name": file.filename or "unknown",
        "image_hash": hashlib.sha256(content).hexdigest(),
        "product": PRODUCT,
        **result,
    })
    return database.get_inspection(inspection_id)

@app.get("/inspections")
def inspections(limit: int = Query(default=100, ge=1, le=1000)):
    return database.list_inspections(limit)

@app.get("/inspections/{inspection_id}")
def inspection(inspection_id: str):
    return find_or_404(inspection_id)

@app.get("/inspections/{inspection_id}/overlay")
def overlay(inspection_id: str):
    find_or_404(inspection_id)
    return FileResponse(overlay_path(inspection_id), media_type="image/jpeg")

@app.get("/inspections/{inspection_id}/report")
def report(inspection_id: str):
    row = find_or_404(inspection_id)
    headers = {"Content-Disposition": f'attachment; filename="inspection_{inspection_id}.html"'}
    return HTMLResponse(make_report(row, overlay_path(inspection_id)), headers=headers)

@app.post("/inspections/{inspection_id}/review")
def review(inspection_id: str, body: Review):
    find_or_404(inspection_id)
    if not database.save_review(inspection_id, body.human_decision, body.reviewer, body.comment):
        raise HTTPException(409, "This inspection already has a review")
    return database.get_inspection(inspection_id)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
