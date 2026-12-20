"""Short-range optical flow on the largest detected grid, independent of the lesson."""

from dataclasses import dataclass

import cv2
import numpy as np

from .faces import CENTERS, SQUARE
from .geometry import NORMALS
from .pose import POINTS

# Probe the interior and four points near the edges of each sticker.
PROBES = CENTERS[:, None, :] + np.float32([[0, 0], [.32, .32], [.32, -.32],
                                           [-.32, .32], [-.32, -.32]])


@dataclass(frozen=True)
class Flow:
    moving: bool
    band: tuple | None = None  # row/column, outer index, direction in grid coordinates

    def turn(self, slots):
        """Translate a sliding strip in the previous grid into a physical turn direction."""
        if self.band is None or slots is None:
            return None
        axis, edge, sign = self.band
        grid = np.array(POINTS)[slots].reshape(3, 3, 3)
        strip = np.take(grid, edge, axis=axis)
        normal = strip[1] - grid[1, 1]
        face = next(f for f, n in NORMALS.items() if np.array_equal(normal, n))
        clockwise = np.cross(strip[1], normal) @ (strip[2]-strip[0])
        return face if clockwise*sign > 0 else face+"'"


def sliding_band(displacements):
    """Look for a row or column sliding relative to both other strips."""
    grid = displacements.reshape(3, 3, 2)
    candidates = []
    for axis in (0, 1):
        rows = np.moveaxis(grid, axis, 0)
        for edge in (0, 2):
            other = rows[[1, 2-edge]].reshape(6, 2)
            other = other[np.isfinite(other).all(axis=1)]
            if len(other) < 4:
                continue
            rest = np.median(other, axis=0)
            spread = np.linalg.norm(other-rest, axis=1)
            delta = rows[edge] - rest
            for sign in (1, -1):
                along = sign*delta[:, axis]
                support = (along > max(.09, 3*np.median(spread))) & (abs(delta[:, 1-axis]) < .6*along)
                if support.sum() >= 2:
                    candidates.append((axis, edge, sign))
    return candidates[0] if len(candidates) == 1 else None


def measure(previous, current, face):
    """Check round trips before interpreting motion in units of sticker width."""
    points = face.project(PROBES).reshape(-1, 2)
    params = dict(winSize=(17, 17), maxLevel=2)
    end, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **params)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, end, None, **params)
    good = (ok[:, 0] & valid[:, 0]).astype(bool) & (np.linalg.norm(back-points, axis=1) < 1.5)
    transform = cv2.getPerspectiveTransform(face.corners, SQUARE)
    shifted = cv2.perspectiveTransform(end[None], transform).reshape(PROBES.shape)
    delta = shifted-PROBES
    keep = good.reshape(9, -1) & (np.linalg.norm(delta, axis=2) < 1.5)
    cells = np.full((9, 2), np.nan)
    for i in np.flatnonzero(keep.sum(axis=1) >= 2):
        cells[i] = np.median(delta[i, keep[i]], axis=0)
    speed = np.linalg.norm(cells, axis=1)
    if np.isfinite(speed).sum() < 5:
        return None
    return Flow(bool(np.nanmedian(speed) > .10 or (speed > .12).sum() >= 2), sliding_band(cells))


class Motion:
    def __init__(self):
        self.previous = None

    def step(self, ms, image, faces):
        old = self.previous
        self.previous = None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if faces:
            self.previous = ms, gray, faces[0]
        if old is not None and 0 < ms-old[0] <= 150:
            return measure(old[1], gray, old[2])
        return None
