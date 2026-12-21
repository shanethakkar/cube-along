"""Condition the detector input and stabilize measured face corners."""

import cv2
import numpy as np

from .faces import project_grid


def detector_table(white):
    """Compensate for strong cool illumination only on the detector copy."""
    if not isinstance(white, np.ndarray) or white.shape != (3,):
        return None
    blue, green, red = white.astype(float)
    if blue < 155 or not blue > green > red or red < 80:
        return None
    strength = np.clip(((blue-red)/blue-.15)/.20, 0., 1.)
    if not strength:
        return None
    gain = np.clip((218/white)**1.1, .83, 1.6)
    values = np.arange(256)[:, None]
    adjusted = (values/255)**.8 * gain * 255
    return np.uint8(np.clip(values + strength*(adjusted-values), 0, 255)).reshape(256, 1, 3)


# Sample seams as well as the silhouette. A moving layer should not drag
# the whole outline when most of the cube is stationary.
LATTICE = np.float32([(x, y) for x in range(4) for y in range(4)])


class Stabilizer:
    """Follow measured image motion. Never propagate a missing face or its colors."""

    def __init__(self):
        self.gray = self.stamp = None
        self.previous = []

    def step(self, ms, image, detections):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = [(score, np.float32(corners)) for score, corners in detections]
        if (self.previous and result and 0 < ms-self.stamp <= 120
                and gray.shape == self.gray.shape):
            self.align(gray, result)
        self.gray, self.stamp = gray, ms
        self.previous = [c for _, c in result]
        return result

    def align(self, gray, result):
        points = np.vstack([project_grid(c, LATTICE) for c in self.previous])
        moved, ok, error = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, points, None, winSize=(15, 15), maxLevel=1)
        flow = (moved-points).reshape(-1, 16, 2)
        valid = ((ok != 0) & (error < 18)).reshape(-1, 16)
        available = set(range(len(result)))
        for old, shifts, good in zip(self.previous, flow, valid):
            if not available or good.sum() < 6:
                continue
            offset = np.median(shifts[good], axis=0)
            support = good & (np.linalg.norm(shifts-offset, axis=1) < 1.7)
            if support.sum() < 6:
                continue
            predicted = old + np.median(shifts[support], axis=0)
            # Detector corner zero can switch mid-roll. Match the winding
            # without assuming detection order or a readable center.
            i = min(available, key=lambda i: np.linalg.norm(result[i][1].mean(0)-predicted.mean(0)))
            score, corners = result[i]
            options = np.stack([np.roll(corners, j, axis=0) for j in range(4)])
            distances = np.linalg.norm(options-predicted, axis=2).max(axis=1)
            j = distances.argmin()
            width = max(1., np.sqrt(cv2.contourArea(corners)))
            residual = distances[j]/width
            if residual >= .26:
                continue
            # Filter only detector noise left after physical displacement.
            gain = np.clip(.14 + (residual-.10)*5, .14, 1.)
            filtered = np.float32(predicted + gain*(options[j]-predicted))
            if cv2.isContourConvex(filtered):
                result[i] = score, filtered
                available.remove(i)
