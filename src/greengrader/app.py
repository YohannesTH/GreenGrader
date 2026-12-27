"""Local upload service. No network calls at request time."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from greengrader.infer import available_classifiers, grade_image

app = FastAPI(title="Green grader", version="0.1.0")
_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _PAGE.read_text()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "classifiers": available_classifiers()}


@app.post("/api/grade")
async def grade(
    file: UploadFile = File(...),
    classifier: str = Form("auto"),
    process: str = Form("washed"),
    graded_sample: str = Form("false"),
) -> JSONResponse:
    raw = await file.read()
    if len(raw) > 12_000_000:
        return JSONResponse({"error": "Image is over 12 MB."}, status_code=413)
    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "Could not decode that file as an image."}, status_code=400)
    as_sample = graded_sample.strip().lower() in {"1", "true", "yes", "on"}
    result = grade_image(
        image,
        classifier=classifier,
        process=process,
        treat_as_graded_sample=as_sample,
    )
    return JSONResponse(result)
