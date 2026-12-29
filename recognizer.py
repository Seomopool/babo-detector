"""Face detection (YuNet) and recognition (SFace) using OpenCV."""

from pathlib import Path

import cv2
import numpy as np

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_SIDE = 1280


def shrink(image):
    """Limit image size, since detection gets slow on full-size phone photos."""
    scale = MAX_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def decode(data):
    """Turn encoded image bytes into a BGR image, or None if they are invalid."""
    if not data:
        return None
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return None if image is None else shrink(image)


def find_common_person(photos, threshold):
    """Find the person who appears in the most photos.

    photos holds one list of face embeddings per photo. Returns {photo index:
    face index} for that person, or {} if nobody recurs or there is a tie.
    """

    def matches(target, excluded):
        # A person appears at most once per photo, so take only the best face.
        found = {}
        for p, faces in enumerate(photos):
            scores = [(float(v @ target), f) for f, v in enumerate(faces)
                      if (p, f) not in excluded]
            if scores and max(scores)[0] >= threshold:
                found[p] = max(scores)
        return found

    def best_group(excluded):
        groups = [matches(v, excluded) for p, faces in enumerate(photos)
                  for f, v in enumerate(faces) if (p, f) not in excluded]
        best = max(groups, key=lambda g: (len(g), sum(s for s, _ in g.values())), default={})
        return {p: f for p, (_, f) in best.items()}

    person = best_group(set())
    if len(person) < 2:
        return {}
    runner_up = best_group(set(person.items()))
    return {} if len(runner_up) >= len(person) else person


class FaceMatcher:
    def __init__(self, detector_path, recognizer_path, threshold=0.363):
        # 0.363 is OpenCV's suggested cosine threshold for SFace.
        self.threshold = threshold
        self.known = []   # the babo
        self.others = []  # people standing next to the babo in the photos
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), score_threshold=0.8
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    def _detect(self, image):
        height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        return [] if faces is None else list(faces)

    def _embed(self, image, face):
        aligned = self._recognizer.alignCrop(image, face)
        vector = self._recognizer.feature(aligned).flatten()
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def load_folder(self, folder, preview_path=None):
        """Learn the one person who recurs across the photos in folder.

        Returns how many photos they were found in. If preview_path is given,
        the chosen faces are saved there as one image so they can be checked.
        """
        self.known, self.others = [], []
        names, photos, crops = [], [], []
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() not in IMAGE_TYPES:
                continue
            # read_bytes + decode also works with Korean file names on Windows.
            image = decode(path.read_bytes())
            if image is None:
                print(f"[skip] {path.name}: could not read the image")
                continue
            faces = self._detect(image)
            names.append(path.name)
            photos.append([self._embed(image, face) for face in faces])
            crops.append([self._recognizer.alignCrop(image, face) for face in faces])

        if preview_path:
            Path(preview_path).unlink(missing_ok=True)  # never leave an outdated preview
        person = find_common_person(photos, self.threshold)
        for p, name in enumerate(names):
            status = "babo found" if p in person else "babo not found"
            print(f"{name}: {len(photos[p])} face(s), {status}")
        if not person:
            print("No single most common person found. Add more photos of the babo, "
                  "ideally some of them alone.")
            return 0

        self.known = [photos[p][f] for p, f in person.items()]
        # Only use photos where the babo was found: elsewhere, an unmatched
        # face could be the babo at a difficult angle.
        self.others = [v for p, f in person.items()
                       for i, v in enumerate(photos[p]) if i != f]
        if preview_path:
            sheet = np.hstack([crops[p][f] for p, f in person.items()])
            Path(preview_path).write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())
        return len(person)
