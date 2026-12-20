"""Image-only face detection and perspective-normalized sticker observations."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .vision import FACES, RANGES

MODEL = Path("checkpoints/face-pose.onnx")
SQUARE = np.float32([[0, 0], [3, 0], [3, 3], [0, 3]])
CENTERS = np.float32([[x+.5, y+.5] for y in range(3) for x in range(3)])
PRIMARY_AREA = .006  # fraction of the image needed to establish a face on its own


@dataclass
class Face:
    confidence: float
    corners: np.ndarray
    stickers: str  # R L D F B U denote colors, ? means no reliable observation
    votes: np.ndarray | None = None  # calibrated pixel fractions, columns in palette order
    projected: bool = False  # grid carried from a previous detection, colors sampled now
    visibility: np.ndarray | None = None  # visible fraction estimate per sticker

    def project(self, points):
        return project_grid(self.corners, points)


def project_grid(corners, points):
    matrix = cv2.getPerspectiveTransform(SQUARE, np.float32(corners))
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), matrix)[0]


class Lighting:
    """Choose a white balance profile from recent, saturated sticker interiors."""

    def __init__(self):
        self.history = deque(maxlen=24)
        self.cool = False
        self.samples = []

    def observe(self, hsv):
        cells = hsv.reshape(3, 24, 3, 24, 3).transpose(0, 2, 1, 3, 4)
        cells = cells[:, :, 6:18, 6:18].reshape(9, 144, 3)
        hue, sat, value = cells.transpose(2, 0, 1)
        bright = (sat > 110) & (value > 100)
        # A cluster of yellows shifted into the gap before green is evidence
        # for the cool profile. Use votes per sticker, not background pixels.
        for lo, hi in ((24, 36), (38, 52)):
            self.samples.append(int(((bright & (hue >= lo) & (hue <= hi)).sum(1) >= 87).sum()))

    def finish_frame(self):
        self.history.append((sum(self.samples[::2]), sum(self.samples[1::2])))
        self.samples.clear()
        normal, shifted = map(sum, zip(*self.history))
        if shifted >= 8 and shifted > normal:
            self.cool = True
        elif normal >= 8 and normal > 3 * shifted:
            self.cool = False
        return self.cool


def read_face(image, corners, confidence=1.0, *, cool=False, lighting=None, palette=None):
    """Vote inside the central half of each sticker. Reject split or weak votes."""
    corners = np.ascontiguousarray(corners, np.float32)
    hull = cv2.convexHull(corners)
    area = cv2.contourArea(corners, oriented=True)
    frame_area = image.shape[0]*image.shape[1]
    if area < frame_area*PRIMARY_AREA/2 or len(hull) != 4:
        return None
    longest_sq = np.max(np.sum((corners - np.roll(corners, 1, axis=0))**2, axis=1))
    narrow = area < .18*longest_sq
    if area < frame_area*PRIMARY_AREA or narrow:
        # A tilted face may occupy little of the frame but still have
        # separable samples. Check both ends of every row and column.
        if palette is None or area < .12*longest_sq:
            return None
        grid = project_grid(corners, CENTERS).reshape(3, 3, 2)
        min_pitch = 9 if narrow else 8
        if any(np.min(np.linalg.norm(np.diff(grid, axis=i), axis=2)) < min_pitch for i in (0, 1)):
            return None
    if palette is not None:
        if hasattr(palette, "read"):
            stickers, votes = palette.read(image, corners)
        else:
            stickers, votes = palette.stickers(image, corners), None
        return Face(confidence, corners, stickers, votes) if stickers.count("?") <= 7 else None
    matrix = cv2.getPerspectiveTransform(corners, SQUARE*24)
    patch = cv2.warpPerspective(image, matrix, (72, 72))
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if lighting is not None:
        lighting.observe(hsv)
    labels = np.zeros((72, 72), np.uint8)
    for code, lo, hi in (*RANGES, (6, (0, 0, 158), (179, 52, 255))):
        labels[cv2.inRange(hsv, lo, hi) != 0] = code
    if cool:
        # Auto white balance can shift lemon yellow toward lime. Reserve a gap
        # before green and allow cyan-tinted, low-saturation whites inside cells.
        labels[cv2.inRange(hsv, (40, 0, 0), (53, 255, 255)) > 0] = 0
        labels[cv2.inRange(hsv, (40, 85, 100), (52, 255, 255)) > 0] = 3
        labels[cv2.inRange(hsv, (6, 161, 125), (17, 255, 255)) > 0] = 2
        # In a cool cast, shaded fingers can pass a neutral white test.
        # Accept cyan-tinted whites and reject clipped highlights.
        labels[labels == 6] = 0
        labels[cv2.inRange(hsv, (75, 10, 155), (120, 90, 243)) > 0] = 6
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

    def __init__(self, model=MODEL, *, cuda=False):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise ValueError(f"{provider} unavailable. Check the installed runtime.")
        if cuda:
            ort.preload_dlls(directory="")
        self.net = ort.InferenceSession(str(model), options, providers=[provider])
        if self.net.get_providers()[0] != provider:
            raise ValueError(f"Could not initialize {provider}")
        self.net.disable_fallback()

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


def read_grids(image, detections, lighting=None, *, palette=None):
    faces = []
    small = []
    minimum = PRIMARY_AREA*image.shape[0]*image.shape[1]
    for confidence, corners in detections:
        if confidence >= .55:
            face = read_face(image, np.float32(corners)[:, :2], confidence,
                             lighting=lighting, palette=palette)
            if face:
                if cv2.contourArea(face.corners) < minimum:
                    small.append(face)
                else:
                    faces.append(face)

    def score(face):
        return face.confidence * cv2.contourArea(face.corners)

    # Only supplement a lone primary grid. A noisy third grid can
    # contradict an otherwise usable pair. Pose fitting checks the seam.
    if len(faces) == 1 and small:
        return faces + [max(small, key=score)]
    return sorted(faces, key=score, reverse=True)


class GridReader:
    def __init__(self, profile="auto", cuda=False):
        self.detect = Detector(cuda=cuda)
        self.profile = profile
        self.reset_lighting()

    def reset_lighting(self):
        self.lighting = Lighting() if self.profile == "auto" else None
        self.cool = self.profile == "cool"

    def __call__(self, image, *, palette=None):
        if palette is not None:
            return read_grids(image, self.detect(image), palette=palette)
        faces = read_grids(image, self.detect(image), self.lighting)
        if self.lighting:
            self.cool = self.lighting.finish_frame()
        return resample(image, faces) if self.cool else faces


def extract(video, output, stride=4, mirrored=False, *, profile="auto", cuda=False):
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
    reader = GridReader(profile, cuda)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = {"frames": total, "fps": fps, "stride": stride, "mirrored": mirrored}
    header.update(profile=profile, device="cuda" if cuda else "cpu")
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
                faces = reader(image)
                row = {"frame": i, "profile": "cool" if reader.cool else "standard", "faces": [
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
