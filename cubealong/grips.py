"""Keep competing center registrations across short gaps in webcam evidence."""

import numpy as np

from .pose import CENTER, POINTS, ROTATIONS, SLOTS, camera_matrix
from .tracking import CANONICAL, PERMUTATIONS
from .vision import FACES

CENTERS = np.asarray(POINTS)[CENTER]
EXPECTED = np.arange(1, 7)


def extra_centers(pose, faces):
    """A rejected seam can question a fit, but never supply a measured grid."""
    weak = []
    if len(faces) <= len(pose.faces):
        return weak
    xyz = CENTERS @ pose.rotation.T + pose.translation
    visible = np.sum(xyz*(xyz-pose.translation), axis=1) < 0
    camera = camera_matrix((768, 432), pose.focal)
    xy = xyz @ camera.T
    xy = xy[:, :2]/xy[:, 2:]
    for face in faces:
        if face.projected or any(face is f for f in pose.faces):
            continue
        center = face.stickers[4]
        if center == "?" or face.stickers.count(center) < 4:
            continue
        mid = face.corners.mean(axis=0)
        radius = np.linalg.norm(face.corners-mid, axis=1).mean()
        distances = np.linalg.norm(xy-mid, axis=1)
        matches = np.flatnonzero(visible & (distances < .9*radius))
        if len(matches) == 1:
            weak.append((CENTER[matches[0]], FACES.index(center)))
    return weak


class GripCandidates:
    """Preserve alternate rolls and red/orange assignments without painting unseen stickers."""

    def __init__(self):
        self.seen = None
        self.rotations = self.costs = None

    def update(self, ms, faces, pose, fits, state):
        if pose is None or not len(fits) or any(f.projected for f in pose.faces):
            return False
        visible = pose.colors[CANONICAL[:, CENTER]]
        wrong = (visible != 0) & (visible != EXPECTED)
        # Opposite warm centers can swap in shadow. Keep the alternative
        # until other centers, sticker layout or motion disambiguate it.
        warm = wrong & (visible <= 2) & (EXPECTED <= 2)
        ids = np.flatnonzero(~(wrong & ~warm).any(axis=1))
        rotations = pose.rotation @ ROTATIONS[ids].transpose(0, 2, 1)
        readings = pose.colors[CANONICAL[ids]].copy()
        readings[:, CENTER] = 0
        states = state[PERMUTATIONS]
        errors = ((readings[:, None] != 0) & (readings[:, None] != states)).sum(axis=2)
        costs = np.minimum(errors.min(axis=1)+.7, errors[:, 0]).astype(float)
        costs += warm[ids].sum(axis=1)*1.6
        for slot, color in extra_centers(pose, faces):
            costs += 2*(state[SLOTS[ids, slot]] != color)

        if self.seen is not None and 0 < ms-self.seen < 350:
            cosine = (np.einsum("ijk,ljk->il", rotations, self.rotations)-1)/2
            angles = np.arccos(np.clip(cosine, -1, 1))
            # A long gap or rapid regrip must allow the old fit to expire.
            distance = angles/(.35+(ms-self.seen)*.004)
            costs += np.minimum(3., (distance+.75*self.costs).min(axis=1))
        self.seen = ms
        self.rotations = rotations
        self.costs = costs-costs.min()
        if len(fits) != 1 or len(ids) < 2:
            return False
        exact = ids == fits[0]
        return bool(costs[~exact].min() <= costs[exact][0]+.35)
