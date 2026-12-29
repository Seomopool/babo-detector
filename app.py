"""Flask backend for consent-based reference face matching."""
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from recognizer import FaceMatcher, decode

app = Flask(__name__)
CORS(app, origins=["https://seomopool.github.io", "http://127.0.0.1:8000", "http://localhost:8000"])
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ROOT = Path(__file__).resolve().parent

# Never expose reference biometrics through the public website.
raw = os.environ.get("REFERENCE_EMBEDDINGS_JSON")
if not raw:
    raise RuntimeError("Set REFERENCE_EMBEDDINGS_JSON on Render before deploying.")
data = json.loads(raw)
threshold = float(data["threshold"])
known = np.asarray(data["faces"], dtype=np.float32)
if known.ndim != 2 or known.shape[0] == 0 or known.shape[1] != 128:
    raise RuntimeError("Reference data must contain at least one 128-element SFace embedding.")
if not np.isfinite(known).all() or not np.isfinite(threshold) or not -1 <= threshold <= 1:
    raise RuntimeError("Invalid reference values or threshold.")
norms = np.linalg.norm(known, axis=1, keepdims=True)
if (norms <= 1e-9).any():
    raise RuntimeError("Reference embedding cannot be zero.")
known = known / norms

matcher = FaceMatcher(
    ROOT / "models/face_detection_yunet_2023mar.onnx",
    ROOT / "models/face_recognition_sface_2021dec.onnx",
    threshold=threshold,
)
lock = Lock()


@app.get("/")
def home():
    return "Server is working!"


@app.get("/api/health")
def health():
    return jsonify({"ready": True, "api_version": 2, "reference_count": len(known), "threshold": threshold})


@app.post("/api/detect")
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    image = decode(request.files["image"].read())
    if image is None:
        return jsonify({"error": "Invalid image"}), 400
    height, width = image.shape[:2]
    results = []
    with lock:
        for face in matcher._detect(image):
            x, y, w, h = face[:4]
            vector = matcher._embed(image, face)
            score = float(np.clip(np.max(known @ vector), -1.0, 1.0))
            results.append({
                "box": [float(x / width), float(y / height),
                        float(w / width), float(h / height)],
                "match": score >= threshold,
                "score": score,
            })
    return jsonify({"faces": results})


@app.errorhandler(413)
def too_large(error):
    return jsonify({"error": "Image exceeds 5 MB"}), 413


if __name__ == "__main__":
    app.run()
