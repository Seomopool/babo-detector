"""Download the two face models from OpenCV's official model zoo (about 37 MB)."""

from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = [
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface/face_recognition_sface_2021dec.onnx",
]

folder = Path(__file__).resolve().parent / "models"
folder.mkdir(exist_ok=True)

for model in MODELS:
    target = folder / Path(model).name
    if target.exists():
        print(f"Already have {target.name}")
        continue
    print(f"Downloading {target.name} ...")
    partial = target.with_suffix(".part")
    urlretrieve(f"{BASE}/{model}", partial)
    if partial.stat().st_size < 50_000:
        partial.unlink()
        raise SystemExit(f"{target.name} is too small to be a real model; download failed.")
    partial.replace(target)

print("Models are ready.")
