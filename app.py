import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from recognizer import FaceMatcher, decode

app = Flask(__name__)
CORS(app, origins=["https://seomopool.github.io"])

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ROOT = Path(__file__).resolve().parent

# Load reference embeddings from private environment variable
data = json.loads(os.environ["REFERENCE_EMBEDDINGS_JSON"])

threshold = float(data["threshold"])
known = np.asarray(data["faces"], dtype=np.float32)

# Normalize reference embeddings
known /= np.maximum(
    np.linalg.norm(known, axis=1, keepdims=True), 1e-9
)

# Initialize AI models once
matcher = FaceMatcher(
    ROOT / "models/face_detection_yunet_2023mar.onnx",
    ROOT / "models/face_recognition_sface_2021dec.onnx"
)

lock = Lock()


@app.route("/")
def home():
    return "Server is working!"


@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400

    image = decode(request.files["image"].read())

    if image is None:
        return jsonify({"error": "Invalid image"}), 400

    height, width = image.shape[:2]
    results = []

    with lock:
        faces = matcher._detect(image)

        for face in faces:
            x, y, w, h = face[:4]

            # SFace feature extraction
            vector = matcher._embed(image, face)

            # Cosine similarity
            score = float(np.max(known @ vector))

            results.append({
                "box": [
                    float(x / width),
                    float(y / height),
                    float(w / width),
                    float(h / height)
                ],
                "match": score >= threshold,
                "score": score
            })

    return jsonify({"faces": results})


if __name__ == "__main__":
    app.run()