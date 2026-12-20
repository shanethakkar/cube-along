"""Find a possible cube outside the portrait crop of a recorded video."""

import cv2
import numpy as np


def detail_view(frame):
    """Zoom in on a compact mix of saturated hues, even under dim lighting."""
    h, w = frame.shape[:2]
    if min(h, w) < 8 or max(h, w) > 120*min(h, w):
        return None
    scale = 240/max(h, w)
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    colorful = (sat > 105) & (val > 47)
    # Cap each color's contribution so a large table or shirt cannot win
    # just by covering the most pixels.
    band = np.digitize(hue, [6, 20, 39, 90, 140, 166]) % 6
    size = max(9, round(min(small.shape[:2])*.14)) | 1
    areas = np.stack([cv2.boxFilter(np.float32(colorful & (band == k)), -1, (size, size),
                                    borderType=cv2.BORDER_CONSTANT) for k in range(6)])
    score = np.minimum(areas, .12).sum(axis=0)
    y, x = np.unravel_index(score.argmax(), score.shape)
    if score[y, x] < .18:
        return None
    width = round(.40*min(h, w))
    height = min(h, round(width*768/432))
    left = int(np.clip(round(x/scale)-width//2, 0, w-width))
    top = int(np.clip(round(y/scale)-height//2, 0, h-height))
    return cv2.resize(frame[top:top+height, left:left+width], (432, 768))
