"""Fit a cube in camera coordinates and track its axes through face changes."""

from dataclasses import dataclass
from itertools import permutations, product

import cv2
import numpy as np

from .geometry import NORMALS, SOLVED
from .vision import FACES

# Local axes on the largest visible face point right, up and out. Camera axes
# point right, down and into the image. All basis changes preserve handedness.
_bases = (np.array(order)*signs for order in permutations(np.eye(3))
          for signs in product((-1, 1), repeat=3))
ROTATIONS = np.stack([r for r in _bases if np.linalg.det(r) > 0])
CORNERS = np.float64([[-1.5, 1.5, 1.5], [1.5, 1.5, 1.5],
                      [1.5, -1.5, 1.5], [-1.5, -1.5, 1.5]])
CELLS = np.float64([[x, y, 1.5] for y in (1, 0, -1) for x in (-1, 0, 1)])
POINTS = list(SOLVED)
INDEX = {p: i for i, p in enumerate(POINTS)}


def indices(points):
    return np.array([INDEX[tuple(p)] for p in points])


# Index map from each local sticker to its canonical slot for every possible grip.
SLOTS = np.stack([indices(POINTS @ r.T) for r in ROTATIONS])
CENTER = np.array([INDEX[tuple(np.array(NORMALS[f])*1.5)] for f in FACES[1:]])


def adjacent(primary, candidate):
    """Attach a neighboring face only when an entire shared edge agrees."""
    dist = np.linalg.norm(primary[:, None] - candidate[None, :], axis=2)
    a, b = np.unravel_index(dist.argmin(), dist.shape)
    edge = np.linalg.norm(primary - np.roll(primary, 1, axis=0), axis=1).mean()
    for step in (1, -1):
        i, j = (a+step) % 4, (b-step) % 4
        if dist[i, j] <= .19*edge:
            for basis in ROTATIONS:
                if (np.array_equal(basis @ CORNERS[b], CORNERS[a]) and
                        np.array_equal(basis @ CORNERS[j], CORNERS[i])):
                    return basis
    return None


@dataclass
class Pose:
    rotation: np.ndarray
    translation: np.ndarray
    error: float
    faces: list
    colors: np.ndarray
    cells: list
    focal: float | None = None


def camera_matrix(shape, focal=None):
    h, w = shape[:2]
    f = focal or .8*max(h, w)
    return np.float64([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])


def fit_pose(faces, shape, focal=None):
    """Return a geometric pose, initially ambiguous up to 24 cube rotations."""
    if not faces:
        return None
    attached = [(faces[0], np.eye(3))]
    for face in faces[1:]:
        basis = adjacent(faces[0].corners, face.corners)
        if basis is not None and all(np.dot(basis[:, 2], b[:, 2]) == 0 for _, b in attached):
            attached.append((face, basis))
    camera = camera_matrix(shape, focal)
    while attached:
        world = np.vstack([CORNERS @ r.T for _, r in attached])
        image = np.vstack([f.corners for f, _ in attached]).astype(float)
        try:
            ok, rv, t = cv2.solvePnP(world, image, camera, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
            rv, t = cv2.solvePnPRefineLM(world, image, camera, None, rv, t)
        except cv2.error:
            return None
        rot = cv2.Rodrigues(rv)[0]
        projected = cv2.projectPoints(world, rv, t, camera, None)[0].reshape(-1, 2)
        rms = np.sqrt(np.mean(np.sum((projected-image)**2, axis=1)))
        width = np.sqrt(cv2.contourArea(faces[0].corners))
        if (rms < .072*width and t[2, 0] > 2.6 and
                all(np.dot(rot @ r[:, 2], -t[:, 0]) > 1.5 for _, r in attached)):
            colors = np.zeros(54, dtype=np.uint8)
            cells = [indices(CELLS @ r.T) for _, r in attached]
            for (face, _), slots in zip(attached, cells):
                colors[slots] = [FACES.index(c) if c != "?" else 0 for c in face.stickers]
                if face.votes is not None:
                    # A contested center can flip the inferred grip by 180 degrees.
                    # Keep the raw observation available for the preview.
                    first, second = sorted(face.votes[4], reverse=True)[:2]
                    if first-second < .60:
                        colors[slots[4]] = 0
            return Pose(rot, t.ravel(), float(rms), [f for f, _ in attached], colors, cells, camera[0, 0])
        attached.pop()
    return None
