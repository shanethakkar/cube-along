"""Find a compact cluster of cube colors. No move or pose information is used."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import COLORS

# Label 0 is unobserved. OpenCV HSV hue wraps at 180.
FACES = ("", "R", "L", "D", "F", "B", "U")
PALETTE = np.array([(19, 26, 39)] + [COLORS[f] for f in FACES[1:]], np.uint8)
RANGES = (
    (1, (170, 145, 60), (179, 255, 255)),
    (1, (0, 182, 65), (5, 255, 255)),
    (2, (6, 192, 85), (20, 255, 255)),
    (2, (8, 156, 235), (20, 255, 255)),
    (3, (21, 125, 75), (39, 255, 255)),
    (4, (40, 122, 55), (90, 255, 255)),
    (5, (93, 115, 50), (130, 255, 255)),
)


@dataclass
class Observation:
    box: tuple[int, int, int, int] | None  # x, y, width, height
    labels: np.ndarray

    def areas(self):
        counts = np.bincount(self.labels.ravel(), minlength=len(FACES))
        return {face: int(counts[i]) for i, face in enumerate(FACES) if face}


def observe(bgr):
    """Segment one BGR frame. Only infer white near strong colored evidence."""
    height, width = bgr.shape[:2]
    side = min(width, height)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    labels = np.zeros((height, width), np.uint8)
    for code, lower, upper in RANGES:
        labels[cv2.inRange(hsv, lower, upper) > 0] = code
    labels = cv2.medianBlur(labels, 5)
    mask = cv2.inRange(labels, 1, 5)
    radius = max(3, round(side * .032)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    labels[mask == 0] = 0
    # Join sticker gaps and narrow finger occlusions before ranking components.
    reach = max(3, round(side * .041)) | 1
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if w*h < .025*side**2 or not .46 < w/h < 2.15:
            continue
        hull = cv2.convexHull(contour)
        inside = cv2.fillConvexPoly(np.zeros_like(mask), hull, 255)
        # Allow a bright sticker at an outer corner, just beyond the colored hull.
        span = max(3, round(.20 * min(w, h))) | 1
        inside = cv2.dilate(inside, np.ones((span, span), np.uint8))
        region = cv2.bitwise_and(labels, inside)
        counts = np.bincount(region.ravel(), minlength=6)[1:]
        if counts.sum() < .19*w*h or np.count_nonzero(counts > .018*w*h) < 2:
            continue
        white = cv2.inRange(hsv, (0, 0, 178), (179, 47, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
        region[cv2.bitwise_and(white, inside) > 0] = 6
        return Observation((x, y, w, h), region)
    return Observation(None, np.zeros_like(labels))
