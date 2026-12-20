"""Measure support for sticker samples independently of the expected layout."""

from dataclasses import replace

import cv2
import numpy as np

from .faces import SQUARE

# Extra margin around the grid helps distinguish a foreground region
# entering from outside the cube from glare within one cell.
SAMPLE = SQUARE*24 + 12
INTERIORS = np.zeros((9, 24, 24), bool)
INTERIORS[:, 6:18, 6:18] = True
INTERIORS[4] = False
INTERIORS[4, 3:6, 6:18] = INTERIORS[4, 18:21, 6:18] = True
INTERIORS[4, 6:18, 3:6] = INTERIORS[4, 6:18, 18:21] = True


def interiors(array):
    blocks = array[12:84, 12:84].reshape(3, 24, 3, 24).transpose(0, 2, 1, 3)
    return blocks.reshape(9, 24, 24)[INTERIORS].reshape(9, -1)


def visibility(image, face):
    """Find likely occlusion from boundary-connected pixels and split patches."""
    warp = cv2.getPerspectiveTransform(face.corners, SAMPLE)
    grid = cv2.warpPerspective(image, warp, (96, 96))
    hue, sat, val = cv2.split(cv2.cvtColor(grid, cv2.COLOR_BGR2HSV))
    # A fingertip can be strongly tinted by the plastic. Require a
    # connected path to less saturated pixels at the perimeter.
    warm = (hue >= 160) | (hue < 17)
    seed = warm & (sat >= 30) & (sat < 135) & (val > 65)
    seed[15:81, 15:81] = False
    region = warm & (sat >= 28) & (sat < 215) & (val > 60)
    _, ids = cv2.connectedComponents(np.uint8(region))
    touching = np.bincount(ids[seed], minlength=int(ids.max())+1)
    touching[0] = 0
    cover = (touching[interiors(ids)] >= 16).mean(axis=1)
    # A broad change in saturation or brightness across the center rim
    # is further evidence against assigning a grip from a mixed patch.
    s = interiors(sat)
    v = interiors(val)
    clipped = ((v < 55) | ((v > 248) & (s < 15))).mean(axis=1)
    # Warm plastic itself can connect to a hand. Discount contact on
    # uniform patches, particularly a well-lit solid red or orange.
    texture = np.maximum(s.std(axis=1), v.std(axis=1))
    support = 1-cover*np.clip((texture-14)/30, 0, 1)
    # Suppress warm center confusion only with independent evidence of
    # obstruction. A clean red face with an orange row is a legal turn.
    center = face.stickers[4]
    if center in "RL":
        rival = "R" if center == "L" else "L"
        if (face.stickers.count(rival) >= 2 and face.stickers.count(center) <= 3
                and (s[4].std() > 18 or v[4].std() > 18 or cover[4] > .25)):
            support[4] = 0
    return np.minimum(support, 1-clipped*.5)


def screen(image, faces):
    """Discard unreliable pixels before grip registration and turn scoring."""
    result = []
    for face in faces:
        if face.votes is None or face.visibility is not None:
            result.append(face)
            continue
        support = visibility(image, face)
        labels = list(face.stickers)
        votes = face.votes.copy()
        for i in range(9):
            # Keep strong edge stickers as partial evidence. A fingertip
            # can cross a patch while most pixels still see the plastic.
            occluded = support[i] < .2 and votes[i].max() < .8
            unsafe_center = i == 4 and support[i] < .4 and (support[i] == 0 or votes[i].max() < .8)
            if occluded or unsafe_center:
                labels[i] = "?"
                votes[i] = 0
        result.append(replace(face, stickers="".join(labels), votes=votes, visibility=support))
    return result
