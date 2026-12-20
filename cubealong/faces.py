"""Image-only face detection and perspective-normalized sticker observations."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .vision import FACES, RANGES

MODEL = Path("checkpoints/face-pose.onnx")
SQUARE = np.float32([[0, 0], [3, 0], [3, 3], [0, 3]])
CENTERS = np.float32([[x+.5, y+.5] for y in range(3) for x in range(3)])


@dataclass
class Face:
    confidence: float
    corners: np.ndarray
    stickers: str  # R L D F B U denote colors, ? means no reliable observation

    def project(self, points):
        return project_grid(self.corners, points)


def project_grid(corners, points):
    matrix = cv2.getPerspectiveTransform(SQUARE, np.float32(corners))
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), matrix)[0]


def read_face(image, corners, confidence=1.0, *, cool=False):
    """Vote inside the central half of each sticker. Reject split or weak votes."""
    corners = np.ascontiguousarray(corners, np.float32)
    hull = cv2.convexHull(corners)
    area = cv2.contourArea(corners, oriented=True)
    if (area < image.shape[0]*image.shape[1]*.006 or len(hull) != 4 or
            area < .18 * np.max(np.sum((corners - np.roll(corners, 1, axis=0))**2, axis=1))):
        return None
    matrix = cv2.getPerspectiveTransform(corners, SQUARE*24)
    patch = cv2.warpPerspective(image, matrix, (72, 72))
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    labels = np.zeros((72, 72), np.uint8)
    for code, lo, hi in (*RANGES, (6, (0, 0, 158), (179, 52, 255))):
        labels[cv2.inRange(hsv, lo, hi) != 0] = code
    if cool:
        # Auto white balance can shift lemon yellow toward lime. Reserve a gap
        # before green and allow cyan-tinted, low-saturation whites inside cells.
        labels[cv2.inRange(hsv, (40, 0, 0), (53, 255, 255)) > 0] = 0
        labels[cv2.inRange(hsv, (40, 85, 100), (52, 255, 255)) > 0] = 3
        labels[cv2.inRange(hsv, (6, 161, 125), (17, 255, 255)) > 0] = 2
        labels[cv2.inRange(hsv, (62, 0, 165), (133, 78, 255)) > 0] = 6
        # Clipped highlights lose hue. An apparent white center can flip the grip.
        labels[cv2.inRange(hsv, (0, 0, 244), (179, 80, 255)) > 0] = 0
    cells = labels.reshape(3, 24, 3, 24).transpose(0, 2, 1, 3)[:, :, 6:18, 6:18]
    # Count all colors in all nine cells with one histogram.
    counts = np.bincount((cells.reshape(9, -1) + 7*np.arange(9)[:, None]).ravel(),
                         minlength=63).reshape(9, 7)[:, 1:]
    stickers = "".join(FACES[i+1] if row[i] >= 87 else "?"
                       for row, i in zip(counts, counts.argmax(axis=1)))
    if stickers.count("?") > 7:
        return None
    return Face(confidence, corners, stickers)


class Detector:
    """Adapter for the optional external Cubed camera-tracker-v1 ONNX corner model."""

    def __init__(self, model=MODEL):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        self.net = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def __call__(self, image):
        h, w = image.shape[:2]
        scale = 1024 / max(w, h)
        dims = (round(w*scale), round(h*scale))
        dx, dy = ((1024 - n)//2 for n in dims)
        padded = np.full((1024, 1024, 3), 114, np.uint8)
        padded[dy:dy+dims[1], dx:dx+dims[0]] = cv2.resize(image, dims)
        blob = cv2.dnn.blobFromImage(padded, 1/255, swapRB=True)
        outputs = self.net.run(None, {"images": blob})[0][0].T
        outputs = outputs[outputs[:, 4] >= .55]
        boxes = outputs[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:]*.5
        detections = []
        for i in cv2.dnn.NMSBoxes(boxes, outputs[:, 4], .55, .6):
            points = outputs[i, 5:].reshape(4, 3)
            corners = (points[:, :2] - [dx, dy])/scale
            detections.append((float(outputs[i, 4]), corners))
        return detections


def read_grids(image, detections):
    faces = []
    for confidence, corners in detections:
        if confidence >= .55:
            face = read_face(image, np.float32(corners)[:, :2], confidence)
            if face:
                faces.append(face)
    return sorted(faces, key=lambda f: f.confidence * cv2.contourArea(f.corners), reverse=True)


def extract(video, output, stride=4, mirrored=False, *, cool=False):
    """Save only pixel measurements at a fixed frame stride, independent of puzzle state."""
    import hashlib
    import json
    from .review import letterbox

    if stride < 1 or not video.is_file():
        raise ValueError("Expected a local video and a positive frame stride")
    capture = cv2.VideoCapture(str(video.resolve()))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or total <= 0 or fps <= 0:
        raise ValueError("Expected a video with a known frame count and rate")
    detect = Detector()
    output.parent.mkdir(parents=True, exist_ok=True)
    header = {"frames": total, "fps": fps, "stride": stride, "mirrored": mirrored}
    if cool:
        header["profile"] = "cool"
    with video.open("rb") as source:
        header["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    try:
        with output.open("x") as stream:
            stream.write(json.dumps(header) + "\n")
            for i in range(total):
                if not capture.grab():
                    raise ValueError(f"Missing video frame {i}")
                if i % stride:
                    continue
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Decode failed at frame {i}")
                image = letterbox(cv2.flip(frame, 1) if mirrored else frame)
                faces = read_grids(image, detect(image))
                if cool:
                    faces = resample(image, faces)
                row = {"frame": i, "faces": [
                    {"confidence": f.confidence, "corners": f.corners.tolist(),
                     "stickers": f.stickers} for f in faces]}
                stream.write(json.dumps(row) + "\n")
                if i % (stride * 100) == 0:
                    print(f"Reading grids at frame {i} / {total}", flush=True)
    finally:
        capture.release()


def resample(image, faces):
    """Recheck the same candidate cells with the optional cool-light profile."""
    return [face for f in faces
            if (face := read_face(image, f.corners, f.confidence, cool=True)) is not None]
