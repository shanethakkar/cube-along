"""Follow the rigid body through a turn. Geometry alone never supplies a sticker."""

from collections import deque

import cv2
import numpy as np

from .faces import Face, PRIMARY_AREA
from .pose import CENTER, ROTATIONS, fit_pose
from .settled import center_fits

# Trace of a relative rotation equals 1 + 2 cos(angle).
NEAR = 1 + 2*np.cos(np.deg2rad(25))


def outlines(detections):
    """Keep detector quadrilaterals even when the color reader abstained."""
    result = []
    for confidence, corners in detections:
        points = np.asarray(corners, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] != 4 or points.shape[1] < 2:
            continue
        xy = np.ascontiguousarray(points[:, :2])
        if (confidence >= .55 and np.isfinite(xy).all() and cv2.isContourConvex(xy)
                and cv2.contourArea(xy, oriented=True) >= PRIMARY_AREA*768*432/2):
            result.append(Face(float(confidence), xy, "?"*9))
    return sorted(result, key=lambda f: f.confidence*cv2.contourArea(f.corners), reverse=True)[:3]


def geometry(faces, boxes):
    """Attach otherwise unreadable planes without admitting their colors."""
    if len(boxes) < 2:
        return None
    measured = [f for f in faces if not f.projected]
    planes = []
    for box in boxes:
        # A refitted face may have a different corner ordering. Only copy
        # its center, and only onto a matching measured outline.
        mid = box.corners.mean(axis=0)
        radius = np.sqrt(cv2.contourArea(box.corners))
        close = [f for f in measured if np.linalg.norm(mid-f.corners.mean(axis=0)) < .22*radius]
        if len(close) == 1:
            f = close[0]
            box = Face(box.confidence, box.corners, "????"+f.stickers[4]+"????", f.votes)
        planes.append(box)
    for focal in (614.4, 960.):
        pose = fit_pose(planes, (768, 432), focal)
        if pose is not None and len(pose.faces) >= 2:
            return pose
    return None


class RigidTrack:
    """Preserve a recent two-plane reference across unreliable mid-turn fits."""

    def __init__(self):
        self.rotation = self.last = self.direct = None
        self.index = self.pose = self.fit = self.angles = None
        self.source = None

    def step(self, ms, pose, fits, faces, boxes=()):
        self.index = self.pose = self.fit = self.angles = None
        self.source = None
        if len(fits) == 1 and len(pose.faces) >= 2 and np.count_nonzero(pose.colors) >= 8:
            self.rotation = pose.rotation @ ROTATIONS[fits[0]].T
            self.reference = self.rotation
            self.direct = self.last = ms
            self.source = "centers"
            return
        if self.last is None or ms-self.last > 350 or ms-self.direct > 5000:
            return
        body = pose
        if body is None or len(body.faces) < 2:
            body = geometry(faces, boxes)
        if body is None or len(body.faces) < 2:
            return
        options = fits if body is pose else center_fits(body)
        if not len(options):
            if np.any(body.colors[CENTER]) or ms-self.last > 120:
                return
            options = np.arange(24)
        rotations = body.rotation @ ROTATIONS[options].transpose(0, 2, 1)
        trace = (rotations*self.rotation).sum(axis=(1, 2))
        # A partly twisted face can rotate its own grid. Keep the last
        # direct reference even if the intermediate pose followed that grid.
        if ms-self.direct <= 350:
            reference = (rotations*self.reference).sum(axis=(1, 2))
            if reference.max() >= NEAR:
                trace = reference
        i = int(trace.argmax())
        if trace[i] < NEAR or (ms-self.direct > 350 and ms-self.last > 120):
            return
        if ms-self.direct > 550 and trace[i] < 2.93:
            return
        self.fit = options[i]
        self.pose = body
        self.source = "outlines" if body is not pose else "planes"
        self.rotation, self.last = rotations[i], ms
        # Only a short, measured sequence can influence layout ranking.
        if body is pose and len(fits) == 4 and ms-self.direct <= 550:
            self.index = i
            self.angles = np.arccos(np.clip((trace-1)/2, -1, 1))


class JointLayouts:
    """Rank (roll, short legal path) pairs separately from confirmed moves."""

    def __init__(self):
        self.samples = deque(maxlen=6)
        self.anchor = self.leader = None

    def step(self, ms, body, views, nearby, displayed, warm):
        if body.index is None or np.count_nonzero(views[0]) < 10:
            self.samples.clear()
            return None
        states = nearby.layouts
        known = views != 0
        if np.any(np.all(~known | (views == displayed), axis=1)):
            self.samples.clear()
            return None
        # Preserve alternate rolls. Increasing pose uncertainty reduces the
        # advantage of the nearest roll, including after a missed frame.
        errors = np.stack([np.count_nonzero(states[:, k] != row[k], axis=1)
                           for row, k in zip(views, known)])
        weight = 2.5*np.exp(-(ms-body.direct)/550)
        cost = errors + weight*body.angles[:, None] + .18*nearby.depth
        r, j = np.unravel_index(cost.argmin(), cost.shape)
        best = states[j]
        runner = np.partition(cost.ravel(), 1)[1]
        if (r != body.index or errors[r, j] or runner-cost[r, j] < .75
                or np.array_equal(best, displayed)):
            self.samples.clear()
            return None
        if (self.anchor is not nearby.anchor or not np.array_equal(self.leader, best)
                or (self.samples and ms-self.samples[-1][0] > 100)):
            self.samples.clear()
            self.anchor, self.leader = nearby.anchor, best
        while self.samples and ms-self.samples[0][0] > 240:
            self.samples.popleft()
        self.samples.append((ms, known[r]))
        if len(self.samples) < 3 or ms-self.samples[0][0] < 65:
            return None
        seen = np.count_nonzero([k for _, k in self.samples], axis=0) >= 2
        changed = seen & (best != displayed) & ~(warm[best] & warm[displayed])
        if seen.sum() < 10 or changed.sum() < 3:
            return None
        return best
