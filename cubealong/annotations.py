"""Offline training crops with sparse labels. Never infer a hidden cell's color."""

import json

import cv2
import numpy as np

from .faces import SQUARE, CENTERS, project_grid
from .synthetic import Scene, SIZE
from .vision import FACES

IGNORE = 255


def load_annotations(path):
    """Read explicit crop paths only. Unmarked pixels have zero loss."""
    scenes = []
    for row in json.loads(path.read_text()):
        image = cv2.imread(str(path.parent/row["image"]))
        if image is None or not 1 <= len(row["faces"]) <= 3:
            raise ValueError("Each training crop needs an image and one to three face outlines")
        labels = np.full(image.shape[:2], IGNORE, np.uint8)
        faces = []
        for face in row["faces"]:
            quad = np.float32(face["quad"])
            names = face["labels"]
            if (quad.shape != (4, 2) or not np.isfinite(quad).all() or not cv2.isContourConvex(quad)
                    or cv2.contourArea(quad, oriented=True) <= 0 or len(names) != 9):
                raise ValueError("Use four clockwise corners and nine row-major labels")
            if any(name not in (*FACES[1:], "?") for name in names):
                raise ValueError("Invalid sticker label")
            faces.append(quad)
            patches = CENTERS[:, None]+(SQUARE-1.5)*.15
            for name, patch in zip(names, project_grid(quad, patches).reshape(9, 4, 2)):
                if name != "?":
                    cv2.fillConvexPoly(labels, np.int32(patch), FACES.index(name))
        for point in row.get("background", []):
            cv2.circle(labels, tuple(np.int32(point)), 7, 0, -1)
        scenes.append(Scene(image, labels, np.float32(faces), "", 0))
    if not scenes:
        raise ValueError("Empty training manifest")
    return scenes


def augment(scene, rng):
    """Transform the image and both targets together, without reflecting the cube."""
    center = scene.faces.mean((0, 1))
    longest = np.linalg.norm(np.roll(scene.faces, 1, 1)-scene.faces, axis=2).max()
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), rng.uniform(-180, 180),
                                     rng.uniform(48, 98)/longest)
    matrix[:, 2] += SIZE/2-center+rng.uniform(-18, 18, 2)
    image = cv2.warpAffine(scene.image, matrix, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(scene.labels, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST, borderValue=IGNORE)
    quads = cv2.transform(scene.faces, matrix)
    gain = rng.uniform(.82, 1.18)*rng.uniform(.92, 1.08, 3)
    image = np.uint8(np.clip(image*gain+rng.normal(0, 3, image.shape), 0, 255))
    return Scene(image, mask, quads, "", 0)
