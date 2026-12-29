"""Learn the babo from faces/ and write data/babo.json for the website.

Run this again whenever the photos change. Only number vectors for the babo are
written: no photos, no names, and nothing about the other people in the photos.
"""

import json
from pathlib import Path

import numpy as np

from recognizer import FaceMatcher

ROOT = Path(__file__).resolve().parent
# Raise this if strangers match; lower it if the babo is missed.
THRESHOLD = 0.45

matcher = FaceMatcher(
    ROOT / "models" / "face_detection_yunet_2023mar.onnx",
    ROOT / "models" / "face_recognition_sface_2021dec.onnx",
    THRESHOLD,
)
if not matcher.load_folder(ROOT / "faces", ROOT / "babo_preview.jpg"):
    raise SystemExit("data/babo.json was not changed.")

if matcher.others:
    closest = float(np.max(np.stack(matcher.others) @ np.stack(matcher.known).T))
    print(f"Closest other person scored {closest:.2f} (match threshold {THRESHOLD})")
    if closest >= THRESHOLD:
        print("WARNING: that person would be called babo. Raise THRESHOLD in prepare.py.")

faces = [[round(float(v), 4) for v in vector] for vector in matcher.known]
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "babo.json").write_text(json.dumps({"threshold": THRESHOLD, "faces": faces}))
print("Wrote data/babo.json. Check babo_preview.jpg to see who was chosen.")
