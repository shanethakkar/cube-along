"""Measure a tentative outer-layer angle relative to the moving cube."""

import cv2
import numpy as np

from .geometry import NORMALS
from .motion import PROBES
from .pose import POINTS, ROTATIONS, SLOTS

AXES = np.float64(list(NORMALS.values()))
NAMES = tuple(NORMALS)
CELLS = np.float64(POINTS)
# Derivatives of each point under a small rotation about each object axis.
SPIN = np.cross(np.eye(3), CELLS[:, None, :])
ON_LAYER = CELLS @ AXES.T > .5
TURN = np.cross(CELLS[:, None, :], AXES) * ON_LAYER[:, :, None]


def fit_motion(slots, delta, rotation, scale, active=None, progress=0.):
    """Compare rigid motion with rigid motion plus one independently turning layer.

    Displacements use sticker widths. The common motion includes translation,
    zoom and three rotation rates. Each sticker contributes one observation.
    """
    if len(slots) < 8:
        return None
    screen = rotation[:2].T
    points = CELLS[slots]
    turn = TURN[slots] @ screen
    spin = SPIN[slots]
    if active is not None:
        # The moving points have new tangents at each instant of a twist.
        axis = AXES[active]
        moving = ON_LAYER[slots, active]
        points[moving] = points[moving] @ cv2.Rodrigues(-progress*axis)[0].T
        spin = np.cross(np.eye(3), points[:, None, :])
        turn[moving, active] = np.cross(points[moving], axis) @ screen
    rigid = np.concatenate((np.broadcast_to(np.eye(2), (len(slots), 2, 2)),
                            (points @ screen)[:, None], spin @ screen), axis=1)
    observed = delta/scale
    noise = max(.035, 1.5/scale)

    def solve(model):
        a = model.transpose(0, 2, 1).reshape(2*len(slots), -1)
        b = observed.ravel()
        # Reweight the fit so one slipping track cannot drive the pose.
        weights = np.ones_like(b)
        for _ in range(3):
            params = np.linalg.lstsq(a*weights[:, None], b*weights, rcond=None)[0]
            errors = np.linalg.norm((a @ params-b).reshape(-1, 2), axis=1)
            weights = np.repeat(np.minimum(1, noise/np.maximum(errors, .001)), 2)
        return params, errors

    _, base = solve(rigid)
    if active is None and np.count_nonzero(base > noise) < 2:
        return None
    costs = []
    for k in range(6) if active is None else [active]:
        layer = ON_LAYER[slots, k]
        if layer.sum() < 2 or (~layer).sum() < 5:
            continue
        params, error = solve(np.concatenate((rigid, turn[:, k:k+1]), axis=1))
        angle = params[-1]
        if abs(angle) > .85 or np.linalg.norm(params[3:6]) > .48:
            continue
        good = error < 2.5*noise
        if (good & ~layer).sum() < max(5, .65*(~layer).sum()) or (good & layer).sum() < 2:
            continue
        if active is None:
            # A large regrip can look like a twist under perspective.
            if np.linalg.norm(params[3:6]) > .6*abs(angle)+.03:
                continue
            if abs(angle) < .045 or np.count_nonzero(layer & good & (base-error > .7*noise)) < 2:
                continue
        gain = (np.minimum(base, .25)-np.minimum(error, .25)).sum()
        costs.append((gain, k, angle, params[:6]))
    if not costs:
        return None
    costs.sort(reverse=True)
    score, k, angle, body = costs[0]
    if active is None and (score < .15 or (len(costs) > 1 and costs[1][0] > .78*score)):
        return None
    return k, angle, body[3:], rigid.transpose(0, 2, 1) @ body * scale


def sample_colors(image, points):
    xy = np.float32(points).reshape(-1, 1, 2)
    values = cv2.remap(image, xy, None, cv2.INTER_LINEAR)
    return values.reshape(-1, PROBES.shape[1], 3).astype(float)


class LayerMotion:
    """Carry tracked sticker patches through a short twist, including a reversal."""

    def __init__(self):
        self.stamp = self.active = None
        self.angle = 0.

    def seed(self, ms, gray, image, pose, fit):
        self.rotation = pose.rotation @ ROTATIONS[fit].T
        self.scale = pose.focal/pose.translation[2]
        slots, points = [], []
        for face, cells in zip(pose.faces, pose.cells):
            keep = np.ones(9, bool)
            if face.visibility is not None:
                keep &= face.visibility >= .4
            slots.extend(SLOTS[fit, cells[keep]])
            points.extend(face.project(PROBES).reshape(PROBES.shape)[keep])
        self.slots = np.asarray(slots, dtype=int)
        self.points = np.float32(points).reshape(-1, 2)
        self.valid = np.ones(len(self.points), bool)
        self.gray, self.stamp = gray, ms
        self.colors = sample_colors(image, self.points) if len(self.slots) >= 8 else None
        self.support = set()
        self.active, self.angle = None, 0.

    def advance(self, gray, image):
        old = self.points
        params = dict(winSize=(15, 15), maxLevel=2, minEigThreshold=.0002)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None, **params)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, **params)
        self.valid &= (ok[:, 0] & valid[:, 0]).astype(bool) & (np.linalg.norm(back-old, axis=1) < 1.5)
        self.points, self.gray = new, gray
        good = self.valid.reshape(len(self.slots), -1)
        shifts = (new-old).reshape(len(self.slots), -1, 2)
        indices = np.flatnonzero(good.sum(axis=1) >= 2)
        if len(indices) < 8:
            return None
        delta = np.array([np.median(shifts[i, good[i]], axis=0) for i in indices])
        result = fit_motion(self.slots[indices], delta, self.rotation, self.scale, self.active, self.angle)
        if result is None:
            return None
        k, angle, spin, rigid = result
        # Compare actual pixel colors following the patch with those
        # predicted by the same camera motion without a twist.
        moving = ON_LAYER[self.slots[indices], k]
        before = old.reshape(len(self.slots), -1, 2)[indices]
        reference = self.colors[indices]
        self.colors = sample_colors(image, new)
        tracked = self.colors[indices]
        fixed = sample_colors(image, before+rigid[:, None])
        gain = np.abs(fixed-reference).mean(axis=2) - np.abs(tracked-reference).mean(axis=2)
        supported = ((gain > 8) & good[indices]).any(axis=1)
        self.support.update(self.slots[indices][supported & moving])
        return k, angle, spin

    def step(self, ms, image, pose, fits, *, reset=False):
        if reset or image is None:
            self.stamp = self.active = None
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (self.stamp is not None and 0 < ms-self.stamp <= 120 and self.gray.shape == gray.shape
                and (self.active is None or ms-self.started < 650)):
            result = self.advance(gray, image)
            if result is not None:
                k, change, spin = result
                if self.active is None:
                    self.started = ms
                self.active, self.stamp = k, ms
                self.rotation = self.rotation @ cv2.Rodrigues(spin)[0]
                self.angle += change
                if .04 < abs(self.angle) < 1.95:
                    if abs(self.angle) > .30 and len(self.support) >= 2:
                        move = NAMES[k] + ("'" if self.angle < 0 else "")
                        return move, min(.97, abs(self.angle)*2/np.pi)
                    return None
        self.stamp = self.active = None
        if (pose is not None and len(fits) == 1 and len(pose.faces) >= 2
                and not any(f.projected for f in pose.faces) and np.count_nonzero(pose.colors) >= 10):
            self.seed(ms, gray, image, pose, fits[0])
            if len(self.slots) < 8:
                self.stamp = None
        return None
