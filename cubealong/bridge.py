"""Carry an adjacent grid briefly through a detector dropout. Never copy colors."""

import numpy as np

from .faces import read_face
from .pose import adjacent


def transfer(before, after, side):
    """Estimate image translation, scale and roll from the common face."""
    # A similarity transform stays stable outside the primary face. Reject
    # viewpoint changes rather than extrapolating a noisy homography.
    src, dst = before.corners, after.corners
    origin, center = src.mean(axis=0), dst.mean(axis=0)
    x, y = src-origin, dst-center
    u, _, v = np.linalg.svd(x.T @ y)
    rotation = u @ v
    scale = np.sum((x @ rotation)*y)/np.sum(x*x)
    error = np.linalg.norm(scale*x @ rotation-y, axis=1).max()
    width = np.linalg.norm(y, axis=1).mean()
    if (not .86 < scale < 1.16 or np.trace(rotation) < 1.75 or
            error > .12*width or np.linalg.norm(center-origin) > .85*width):
        return None
    return center + scale*(side.corners-origin) @ rotation


class GridMemory:
    def __init__(self):
        self.anchor = None

    def step(self, ms, image, faces, palette):
        if palette is None or not faces:
            self.anchor = None
            return faces
        front = faces[0]
        if len(faces) > 1:
            self.anchor = None
            side = faces[1]
            if ('?' not in (front.stickers[4], side.stickers[4])
                    and front.stickers[4] != side.stickers[4]
                    and adjacent(front.corners, side.corners) is not None):
                self.anchor = ms, front, side
            return faces
        if self.anchor is None:
            return faces
        seen, before, side = self.anchor
        if not 0 < ms-seen <= 450 or front.stickers[4] != before.stickers[4]:
            self.anchor = None
            return faces
        corners = transfer(before, front, side)
        if corners is None:
            self.anchor = None
            return faces
        candidate = read_face(image, corners, side.confidence, palette=palette)
        if (candidate is None or candidate.stickers[4] != side.stickers[4]
                or candidate.stickers.count('?') > 4):
            return faces
        candidate.projected = True
        return [front, candidate]
