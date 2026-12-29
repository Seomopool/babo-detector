"""Real-time face rating learned from human ratings.

    pip install opencv-python numpy
    python face_evaluator.py                 # webcam
    python face_evaluator.py --camera 1      # another camera
    python face_evaluator.py --image me.jpg  # single photo -> me_rated.jpg

Keys: q/Esc quit | r restart the measurement | s save screenshot

YuNet finds the face, the face is aligned, and a MobileNetV3 predicts the average
rating that people would give it. The network was trained on photos rated by people:
SCUT-FBP5500 (1-5 scale) and MEBeauty (1-10 scale). There are no hand-written rules.
It predicts the taste of those raters, not a fact about the person. For adults only.
The training data is licensed for non-commercial research use.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
DETECTOR = "face_detection_yunet_2023mar.onnx"
RATER = "face_rating.onnx"
CALIBRATION = "face_rating.json"

SIZE = 160                    # network input
WINDOW = 45                   # good frames that are combined into one score
MIN_SAMPLES = 10              # good frames needed before a score is shown
MIN_FACE = 80                 # pixels
MAX_TURN = 0.18               # nose offset from the eye centre / eye distance

# Where the eyes, nose and mouth corners go in the aligned face (same as in training)
TEMPLATE = np.float32([[79, 96], [145, 96], [112, 134], [84, 166], [140, 166]])
ZOOM = SIZE / 224 * 1.15
TEMPLATE = (TEMPLATE - (112, 116)) * ZOOM + SIZE / 2
MEAN = np.float32([123.675, 116.28, 103.53])
STD = np.float32([58.395, 57.12, 57.375])

GREEN, YELLOW = (110, 210, 90), (60, 200, 245)
WHITE, GRAY = (240, 240, 240), (160, 160, 160)


# ---------------------------------------------------------------- models
class FaceRater:
    def __init__(self):
        for name in (DETECTOR, RATER, CALIBRATION):
            if not (MODEL_DIR / name).is_file():
                sys.exit(f"Missing {MODEL_DIR / name}\nKeep the models folder next to this script.")
        # Load from memory: OpenCV on Windows can't open paths with non-ASCII characters
        def read(name):
            return np.fromfile(str(MODEL_DIR / name), np.uint8)
        self.detector = cv2.FaceDetectorYN.create("onnx", read(DETECTOR), np.empty(0, np.uint8),
                                                  (320, 320), score_threshold=0.8)
        self.net = cv2.dnn.readNetFromONNX(read(RATER))
        self.cal = json.loads((MODEL_DIR / CALIBRATION).read_text())

    def detect(self, frame):
        """List of (box, 5x2 landmarks), largest face first."""
        scale = min(1.0, 640 / max(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.detector.detect(small)
        if found is None:
            return []
        faces = [(f[:4] / scale, f[4:14].reshape(5, 2) / scale) for f in found]
        return sorted(faces, key=lambda f: -f[0][2] * f[0][3])

    def rate(self, frame, landmarks):
        """Predicted mean ratings: (SCUT-FBP5500 on 1-5, MEBeauty on 1-10)."""
        M, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), TEMPLATE.astype(np.float32),
                                           method=cv2.LMEDS)
        if M is None:
            return None
        shrink = float(np.hypot(M[0, 0], M[1, 0]))
        if shrink < 0.7:                         # shrink big faces first to avoid aliasing
            frame = cv2.GaussianBlur(frame, (0, 0), 0.4 / shrink)
        face = cv2.warpAffine(frame, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        x = (face[..., ::-1].astype(np.float32) - MEAN) / STD
        x = x.transpose(2, 0, 1)
        out = []
        for view in (x, x[:, :, ::-1]):          # average the face and its mirror image
            self.net.setInput(np.ascontiguousarray(view)[None])
            out.append(self.net.forward().ravel())
        return np.mean(out, axis=0) * self.cal["std"] + self.cal["mean"]

    def summary(self, ratings):
        """Combine both predictions -> (score out of 10, percentile among held-out faces)."""
        scut, meb = ratings
        score = (1 + (scut - 1) * 9 / 4 + meb) / 2
        pct = np.interp(score, self.cal["quantiles"], np.linspace(0, 100, len(self.cal["quantiles"])))
        return float(np.clip(score, 1, 10)), float(pct)


# ---------------------------------------------------------------- tracking
class Track:
    """One face over time. The score is the median over recent good frames."""

    def __init__(self, box):
        self.box, self.missed = box, 0
        self.samples = deque(maxlen=WINDOW)
        self.hint = ""

    def update(self, frame, box, pts, rater):
        self.box, self.missed = box, 0
        self.hint = self.problem(frame, box, pts)
        if not self.hint:
            r = rater.rate(frame, pts)
            if r is not None:
                self.samples.append(r)

    @staticmethod
    def problem(frame, box, pts):
        """Why this frame shouldn't be scored, or an empty string."""
        x, y, w, h = box.astype(int)
        if w < MIN_FACE:
            return "Move closer"
        eyes = pts[1] - pts[0]
        dist = np.linalg.norm(eyes) + 1e-6
        turn = (pts[2] - (pts[0] + pts[1]) / 2) @ (eyes / dist) / dist
        if abs(turn) > MAX_TURN:
            return "Look at the camera"
        crop = frame[max(y, 0):y + h, max(x, 0):x + w]
        light = crop.mean() if crop.size else 0
        return "Too dark" if light < 50 else "Too bright" if light > 225 else ""

    def ratings(self):
        return np.median(self.samples, axis=0) if self.samples else None


def update_tracks(tracks, frame, rater):
    for t in tracks:
        t.missed += 1
    free = list(tracks)
    for box, pts in rater.detect(frame)[:4]:
        centre = box[:2] + box[2:] / 2
        gaps = [np.linalg.norm(t.box[:2] + t.box[2:] / 2 - centre) for t in free]
        if gaps and min(gaps) < box[2]:
            t = free.pop(int(np.argmin(gaps)))
        else:
            t = Track(box)
            tracks.append(t)
        t.update(frame, box, pts, rater)
    return [t for t in tracks if t.missed < 10]


# ---------------------------------------------------------------- drawing
def text(img, s, org, color=WHITE, size=0.5, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def draw(frame, tracks, rater, fps, need):
    view = frame.copy()
    visible = sorted((t for t in tracks if t.missed == 0), key=lambda t: -t.box[2] * t.box[3])
    for t in visible:
        x, y, w, h = t.box.astype(int)
        done = len(t.samples) >= need
        cv2.rectangle(view, (x, y), (x + w, y + h), YELLOW if t.hint else GREEN, 2)
        label = f"{rater.summary(t.ratings())[0]:.1f}" if done else "..."
        text(view, label, (x, max(y - 8, 22)), size=0.8, thick=2)

    panel = np.full((max(view.shape[0], 240), 290, 3), 32, np.uint8)
    if not visible:
        text(panel, "No face detected", (14, 30), YELLOW)
    else:
        t = visible[0]
        if len(t.samples) >= need:
            r = t.ratings()
            score, pct = rater.summary(r)
            text(panel, f"{score:.1f}", (12, 62), WHITE, 1.7, 3)
            text(panel, "/ 10", (118, 60), GRAY, 0.7)
            text(panel, f"Rated above {pct:.0f}% of", (14, 98))
            text(panel, "the reference faces", (14, 118))
            cv2.rectangle(panel, (14, 130), (274, 138), (70, 70, 70), -1)
            cv2.rectangle(panel, (14, 130), (14 + int(2.6 * pct), 138), GREEN, -1)
            text(panel, f"SCUT raters: {r[0]:.1f} / 5", (14, 166), GRAY, 0.45)
            text(panel, f"MEBeauty raters: {r[1]:.1f} / 10", (14, 186), GRAY, 0.45)
        else:
            text(panel, f"Measuring... {len(t.samples)}/{need}", (14, 30))
        text(panel, t.hint, (14, 212), YELLOW)
    if fps:
        text(panel, f"{fps:.0f} FPS   q quit  r restart  s save", (14, panel.shape[0] - 12), GRAY, 0.4)
    if panel.shape[0] > view.shape[0]:
        view = cv2.copyMakeBorder(view, 0, panel.shape[0] - view.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    return np.hstack([view, panel])


def save_image(path, img):
    cv2.imencode(".jpg", img)[1].tofile(str(path))   # also works with non-ASCII paths
    print("Saved", path)


# ---------------------------------------------------------------- entry points
def run_image(path, rater):
    path = Path(path)
    if not path.is_file():
        sys.exit(f"No such file: {path}")
    frame = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        sys.exit(f"Not a readable image: {path}")
    if max(frame.shape) > 1280:
        s = 1280 / max(frame.shape)
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    tracks = update_tracks([], frame, rater)
    for t in tracks:
        if t.samples:
            score, pct = rater.summary(t.ratings())
            print(f"Face at {t.box[:2].astype(int)}: {score:.1f}/10, above {pct:.0f}% of reference faces")
        else:
            print(f"Face at {t.box[:2].astype(int)}: not rated ({t.hint})")
    if not tracks:
        print("No face found")
    save_image(path.with_name(path.stem + "_rated.jpg"), draw(frame, tracks, rater, 0, 1))


def run_camera(index, rater):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {index}. Check camera permission or try --camera 1.")
    window = "Face rating"
    tracks, fps, last = [], 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            frame = cv2.flip(frame, 1)               # mirror view
            tracks = update_tracks(tracks, frame, rater)
            now = time.perf_counter()
            rate = 1 / max(now - last, 1e-6)
            fps, last = (0.9 * fps + 0.1 * rate if fps else rate), now
            view = draw(frame, tracks, rater, fps, MIN_SAMPLES)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                tracks = []
            elif key == ord("s"):
                save_image(Path.cwd() / time.strftime("face_%Y%m%d_%H%M%S.jpg"), view)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Real-time face rating learned from human ratings")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--image", help="rate one photo instead of the webcam")
    args = ap.parse_args()
    model = FaceRater()
    run_image(args.image, model) if args.image else run_camera(args.camera, model)
