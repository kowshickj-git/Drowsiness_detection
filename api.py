"""
Drowsiness Detection API
-------------------------
Stateless HTTP wrapper around the EAR/MAR drowsiness logic in main.py.
The camera stays on the CLIENT; this service just analyzes one image
frame per request and reports whether the eyes/mouth indicate drowsiness.

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 8000

Call it:
    curl -X POST http://localhost:8000/analyze \
         -H "X-API-Key: $API_KEY" \
         -F "image=@frame.jpg"
"""

import os

import cv2
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from main import (
    LEFT_EYE,
    RIGHT_EYE,
    EAR_THRESHOLD_DEFAULT,
    MAR_THRESHOLD_DEFAULT,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)

API_KEY = os.environ.get("API_KEY")

app = FastAPI(title="Drowsiness Detection API")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


class AnalyzeResult(BaseModel):
    face_detected: bool
    ear: float | None = None
    mar: float | None = None
    eyes_closed: bool | None = None
    yawning: bool | None = None


def check_api_key(x_api_key: str | None):
    if not API_KEY:
        raise HTTPException(500, "Server misconfigured: API_KEY not set")
    if x_api_key != API_KEY:
        raise HTTPException(401, "Invalid or missing API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResult)
async def analyze(
    image: UploadFile = File(...),
    x_api_key: str | None = Header(default=None),
    ear_thresh: float = EAR_THRESHOLD_DEFAULT,
    mar_thresh: float = MAR_THRESHOLD_DEFAULT,
):
    check_api_key(x_api_key)

    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode image")

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return AnalyzeResult(face_detected=False)

    landmarks = results.multi_face_landmarks[0].landmark
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
    ear = (left_ear + right_ear) / 2.0
    mar = mouth_aspect_ratio(landmarks, w, h)

    return AnalyzeResult(
        face_detected=True,
        ear=ear,
        mar=mar,
        eyes_closed=ear < ear_thresh,
        yawning=mar > mar_thresh,
    )
