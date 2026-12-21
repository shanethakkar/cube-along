"""Sticker sampling and an independent, reversible preview of the cube surface."""

import cv2
import numpy as np

from .estimation import neighborhoods
from .faces import Face
from .pose import CELLS, CENTER, CORNERS, ROTATIONS, SLOTS, camera_matrix, fit_pose, indices
from .tracking import CANONICAL, PERMUTATIONS
from .vision import FACES

# Reach into the exposed edges of a sticker while avoiding the seams.
PATCH = np.float32([[(x+u, y+v) for u in (.18, .34, .5, .66, .82)
                     for v in (.18, .34, .5, .66, .82)]
                    for y in range(3) for x in range(3)])


def sample(image, boxes):
    if not boxes:
        return []
    points = np.vstack([b.project(PATCH).reshape(9, 25, 2) for b in boxes])
    return cv2.remap(image, points, None, cv2.INTER_LINEAR).reshape(-1, 9, 25, 3)


def read(boxes, faces, patches, *, cool=False, practice=False):
    """Reject fingers and resolve partial patches against the scanned colors."""
    if not len(patches):
        return []
    h, s, v = cv2.split(cv2.cvtColor(np.vstack(patches), cv2.COLOR_BGR2HSV))
    color = np.zeros(h.shape, np.uint8)
    color[((h <= 5) | (h >= 170)) & (s > 148)] = FACES.index("R")
    color[(h >= 8) & (h <= 21) & (s > 155)] = FACES.index("L")
    color[(h >= 23) & (h <= 42) & (s > 58) & (v >= 122)] = FACES.index("D")
    color[(h >= 48) & (h <= 86) & (s >= 48)] = FACES.index("F")
    color[(h >= 99) & (h <= 127) & (s >= 106)] = FACES.index("B")
    color[(s < 95) & (v >= 196) & (((h >= 88) & (h < 136)) | (s < 33))] = FACES.index("U")
    color[v < 82] = 0
    # A cool light can make white look blue. Keep the calibrated vote if
    # the patch is bright and neutral or cool, rejecting shaded pink fingers.
    white = ((v >= 148) & (h >= 90) & (h <= 136) & (s <= 155)) | ((v > 155) & (s < 32))
    white = white.sum(axis=1).reshape(-1, 9) >= 10
    blue = (s > 160).sum(axis=1).reshape(-1, 9) >= 9
    counts = np.bincount((color+7*np.arange(len(h))[:, None]).ravel(), minlength=7*len(h))
    counts = counts.reshape(-1, 9, 7)[..., 1:]
    best = counts.argmax(axis=-1)+1
    top = np.sort(counts, axis=-1)
    ok = (top[..., -1] >= 9) & (top[..., -2]*2 < top[..., -1])
    ok &= (best != FACES.index("U")) | (top[..., -1] >= 14)
    ok &= (best != FACES.index("B")) | blue
    result, matched = [], []
    for n, box in enumerate(boxes):
        labels = [FACES[x] if keep else "?" for x, keep in zip(best[n], ok[n])]
        # Require matching corner order. A rotated or projected grid cannot
        # donate calibrated votes to an unrelated outline.
        limit = .4*np.linalg.norm(box.corners[0]-box.corners[2])
        original = next((f for f in faces if not f.projected
                         and np.linalg.norm(f.corners-box.corners) < limit), None)
        matched.append(original)
        if original is not None:
            for i, value in enumerate(original.stickers):
                if value == "U":
                    labels[i] = "U" if white[n, i] else "?"
                elif value in "RL" and labels[i] in "RL?":
                    labels[i] = value
                elif cool and value == "?" and labels[i] in "RL":
                    # Dim orange crosses the raw red threshold under a
                    # blue cast. Abstain near this boundary if calibration
                    # also failed to separate these two colors.
                    patch = h[9*n+i]
                    if np.count_nonzero((patch >= 3) & (patch <= 8)) >= 9:
                        labels[i] = "?"
                elif value in "BDF" and labels[i] == "?":
                    labels[i] = value
        result.append(Face(box.confidence, box.corners, "".join(labels)))
    if cool:
        cool_bands(result, h, s, v)
    if practice:
        for i, (face, original) in enumerate(zip(result, matched)):
            cells = slice(9*i, 9*i+9)
            face.stickers = practice_colors(face.stickers, original, h[cells], s[cells], v[cells], cool)
    return result


def practice_colors(stickers, original, h, s, v, cool):
    """Check the wider samples against the calibrated grid before turn tracking."""
    values = np.array(list(stickers))
    prior = np.array(list(original.stickers if original else "?"*9))

    # A neutral sticker may be darker than the absolute white cutoff.
    # Preserve calibrated white unless the patch looks like a shaded finger.
    pink = (h >= 135) & (s > 36) & (v < 205)
    neutral = (pink.sum(1) < 8) & ((s < 96).sum(1) >= 12)
    values[(prior == "U") & (values == "?") & neutral] = "U"

    # Unwrap red through hue zero. In public sensor-aligned samples the
    # red fallback frequently mistook orange for red around hues 4–6.
    hue = (h.astype(np.int16)+40) % 180 - 40
    warm = (hue >= -12) & (hue <= 21) & (s > 155) & (v > 90)
    red = (warm & (hue <= 2)).sum(1) >= 11
    orange = (warm & (hue >= 4)).sum(1) >= 12
    if not cool:
        values[(prior == "?") & (values == "R") & ~red] = "?"
    if (red[4] and orange.sum() >= 2) or (cool and orange.sum() >= 3):
        values[orange] = "L"
    if values[4] in "RL" and ((s[4] > 125).sum() < 7 or (values == values[4]).sum() < 2):
        values[4] = "?"
    if not cool:
        # Reflections on a regrip can fake an orange row on a red face.
        if values[4] == "R" and (values == "L").sum() >= 2 and (hue[4] < 0).sum() < 9:
            values[values == "L"] = "?"
        if prior[4] == "?" and (values == values[4]).sum() < 3:
            values[4] = "?"
        for color in "FBDL":
            if (values == color).sum() < 2:
                values[(values == color) & (prior == "?")] = "?"
    # A hand can cover every other red sticker. Require a saturated
    # majority in the center itself, well away from the orange boundary.
    if values[4] == "?":
        deep_red = ((h[4] >= 170) | (h[4] <= 1)) & (s[4] > 195) & (v[4] > 88)
        if deep_red.sum() >= 15:
            values[4] = "R"
    return "".join(values)


def practice_grids(image, boxes, measured, *, cool=False):
    """Read current outlines only. No past layout or predicted side may supply colors."""
    current = [box for box in boxes if not box.projected]
    return read(current, measured, sample(image, current), cool=cool, practice=True)


def cool_bands(faces, hue, sat, value):
    """In blue light red plastic can look violet at a grazing angle."""
    def supported(mask, minimum):
        return (mask.sum(1) >= minimum).reshape(-1, 9)

    violet = supported((hue >= 136) & (hue < 175) & (sat >= 128) & (value >= 82), 10)
    pink = supported((hue >= 139) & (hue < 173) & (sat >= 104) & (value >= 90), 9)
    green = supported((hue >= 53) & (hue < 94) & (sat >= 55) & (value >= 85), 6)
    white = supported((hue >= 97) & (hue <= 122) & (sat < 149) & (value >= 186), 9)
    saturation = np.median(sat, axis=1).reshape(-1, 9)
    for f, warm, pale, light, mint, levels in zip(faces, violet, pink, white, green, saturation):
        labels = np.array(list(f.stickers))
        # Never use violet alone to establish a center or a changed sticker.
        # Require a pair along an outside row or column, away from fingers.
        for strip in ([0, 1, 2], [6, 7, 8], [0, 3, 6], [2, 5, 8]):
            red = warm[strip] | (labels[strip] == "R")
            if red.any() and (red | pale[strip]).sum() >= 2:
                for i in strip:
                    if (warm[i] or pale[i]) and labels[i] == "?":
                        labels[i] = "R"
            if mint[strip].sum() >= 2:
                for i in strip:
                    if mint[i] and labels[i] == "?":
                        labels[i] = "F"
        labels[light & (labels == "?")] = "U"
        # Reflections can make a colored band look white. Compare with
        # clearly neutral stickers on this plane, leaving the logo alone.
        outer = np.arange(9) != 4
        neutral = (labels == "U") & outer
        if neutral.any():
            labels[neutral & (levels > levels[neutral].min()+25) & (levels > 110)] = "?"
        f.stickers = "".join(labels)


# Neighboring planes traverse a shared edge in opposite directions.
SEAMS = {(i, j): indices(CELLS @ rot.T)
         for i in range(4) for j in range(4) for rot in ROTATIONS
         if np.array_equal(rot @ CORNERS[j], CORNERS[i])
         and np.array_equal(rot @ CORNERS[(j+1) % 4], CORNERS[i-1])}


def seam(first, second):
    distances = np.linalg.norm(first[:, None]-second[None, :], axis=2)
    worst = np.maximum(distances, np.roll(distances, (1, -1), axis=(0, 1)))
    i, j = np.unravel_index(worst.argmin(), (4, 4))
    length = max(np.linalg.norm(first[i]-first[i-1]), np.linalg.norm(second[j]-second[(j+1) % 4]))
    if worst[i, j] < .39*length:
        return SEAMS[i, j]
    return None


def planes(faces):
    """Retain a weak neighboring strip without pulling the fitted pose toward it."""
    pose = fit_pose(faces, (768, 432), 960.) or fit_pose(faces, (768, 432))
    if pose is None:
        return None
    for face in faces[1:]:
        if any(face is f for f in pose.faces):
            continue
        slots = seam(faces[0].corners, face.corners)
        if slots is None or any(slots[4] == row[4] for row in pose.cells):
            continue
        pose.faces.append(face)
        pose.cells.append(slots)
        pose.colors[slots] = [FACES.index(x) if x != "?" else 0 for x in face.stickers]
    return pose


def distance(rotations, reference):
    trace = (rotations*reference).sum(axis=(-1, -2))
    return np.arccos(np.clip((trace-1)/2, -1, 1))


class SurfaceTrack:
    """Follow the body independently of the search for confirmed moves."""

    def __init__(self, start):
        self.start = start.copy()
        self.solved_start = bool(np.all(np.ptp(start.reshape(6, 9), axis=1) == 0))
        self.rotation = self.last = self.direct = self.pending = None
        self.key = self.stamp = self.anchor = None
        self.outline = self.previous_row = self.previous_ms = None
        self.last_color = None
        self.options = 0
        self.frames = 0
        self.simple = self.at_start = False
        self.extended = False
        self.row = self.fit = self.pose = None

    def register(self, ms, pose, displayed):
        rotations = pose.rotation @ ROTATIONS.transpose(0, 2, 1)
        rows = pose.colors[CANONICAL]
        centers = rows[:, CENTER]
        possible = np.flatnonzero(np.all((centers == 0) | (centers == np.arange(1, 7)), axis=1))
        if not len(possible):
            return
        self.options = len(possible)
        direct = len(possible) == 1
        recent = self.last is not None and ms-self.last <= 275
        delta = distance(rotations, self.rotation) if recent else np.zeros(24)
        reads = np.count_nonzero(pose.colors)
        if not direct:
            if not recent or (reads < 5 and ms-self.last > 180):
                return
            if reads < 2 and (self.last_color is None or ms-self.last_color > 120):
                return
            # A frontal plane has two plausible tilts. Compare both to the
            # preceding body orientation before choosing a roll.
            if len(pose.faces) == 1:
                if self.outline is not None and not np.any(centers):
                    old, face = self.outline
                    new = pose.faces[0].corners
                    side = np.linalg.norm(old-old.mean(axis=0))
                    if min(np.linalg.norm(new-np.roll(old, i, axis=0)) for i in range(4)) < .28*side:
                        possible = possible[SLOTS[possible, pose.cells[0][4]] == face]
                try:
                    _, vectors, _, _ = cv2.solvePnPGeneric(
                        CORNERS, pose.faces[0].corners, camera_matrix((768, 432), pose.focal),
                        None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                except cv2.error:
                    vectors = ()
                for r in vectors:
                    alt = cv2.Rodrigues(r)[0] @ ROTATIONS.transpose(0, 2, 1)
                    d = distance(alt, self.rotation)
                    closer = d < delta
                    rotations[closer] = alt[closer]
                    delta[closer] = d[closer]
            possible = possible[delta[possible] < .85]
            if not len(possible):
                return
            if len(possible) > 1:
                # A second planar solution can mimic another face at large
                # tilt. Prefer a single tight continuation over a distant flip.
                tight = possible[delta[possible] <= .32]
                if len(tight) == 1 and np.partition(delta[possible], 1)[1] > .58:
                    possible = tight
            if len(possible) > 1:
                errors = np.count_nonzero((rows != 0) & (rows != displayed), axis=1)
                costs = errors[possible]+1.35*delta[possible]
                order = costs.argsort()
                if costs[order[1]]-costs[order[0]] < 2 or np.count_nonzero(rows[0]) < 6:
                    return
                possible = possible[order[:1]]
        fit = possible[0]
        rotation = rotations[fit]
        if direct and recent and delta[fit] > .95:
            if (self.pending is None or ms-self.pending[0] > 140 or
                    distance(rotation, self.pending[1]) > .35):
                self.pending = ms, rotation
                return
        self.pending = None
        if not direct and delta[fit] > .75:
            return
        if reads >= 2:
            self.last_color = ms
        if direct:
            self.direct = ms
        self.outline = pose.faces[0].corners, SLOTS[fit, pose.cells[0][4]]
        self.rotation, self.last = rotation, ms
        self.pose, self.fit, self.row = pose, fit, rows[fit]

    def step(self, ms, faces, anchor, displayed):
        self.row = self.pose = self.fit = None
        pose = planes(faces)
        if pose is None:
            return None
        self.register(ms, pose, displayed)
        if self.row is None:
            return None
        if not np.array_equal(self.anchor, anchor):
            permutations, depth = neighborhoods()
            self.depth = depth[depth <= 2]
            self.layouts = anchor[permutations[:len(self.depth)]]
            self.anchor = anchor.copy()
            self.at_start = np.array_equal(anchor, self.start)
            # Once a solve has moved beyond a single layer, isolated bands
            # can recur in unrelated states. Keep the full search in charge.
            if np.count_nonzero(anchor != self.start) > 12:
                self.extended = True
            if self.at_start:
                self.extended = False
            self.simple = self.solved_start and not self.extended
            self.key = None
        seen = self.row != 0
        errors = np.count_nonzero(self.layouts[:, seen] != self.row[seen], axis=1)
        cost = errors+.65*self.depth
        first, second = np.argsort(cost, kind="stable")[:2]
        best = self.layouts[first]
        changed = seen & (displayed != self.row) & (best == self.row)
        changed &= (displayed > 2) | (self.row > 2)
        key = best.tobytes()
        if self.key != key or ms-self.stamp > 160:
            self.frames = 0
        self.key, self.stamp = key, ms
        self.frames += 1
        minimum = (10 if self.depth[first] == 2 else
                   4 if self.depth[first] == 0 and self.simple else 5)
        fast = False
        if (self.simple and self.direct == ms and seen.sum() >= 10 and self.previous_ms is not None
                and ms-self.previous_ms <= 240 and changed.sum() >= 3):
            # A coherent change across a previously measured row is
            # stronger evidence than revealing a previously hidden row.
            fast = np.count_nonzero(changed & (self.previous_row == displayed)) >= 3
        if self.direct == ms or seen.sum() >= 6:
            if np.all(~seen | (self.row == displayed)):
                self.previous_row, self.previous_ms = self.row, ms
        if len(pose.faces) == 1 and not np.any(np.all(displayed[PERMUTATIONS] == best, axis=1)):
            # A lone strip cannot explain a jump across two separate turns.
            return None
        if ((fast or self.frames >= (2 if self.direct == ms else 3)) and
                seen.sum() >= minimum and
                cost[second]-cost[first] >= .55 and changed.sum() >= 2 and not errors[first]):
            return best
        return None
