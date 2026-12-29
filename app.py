from pathlib import Path
from threading import Lock

from flask import Flask, request, jsonify
from flask_cors import CORS

from recognizer import FaceMatcher, decode

app = Flask(__name__)
CORS(app, origins=["https://seomopool.github.io"])

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ROOT = Path(__file__).resolve().parent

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

    with lock:
        faces = matcher._detect(image)

    results = []

    for face in faces:
        x, y, w, h = face[:4]

        results.append({
            "box": [
                float(x / width),
                float(y / height),
                float(w / width),
                float(h / height)
            ]
        })

    return jsonify({"faces": results})


if __name__ == "__main__":
    app.run()