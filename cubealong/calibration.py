"""Short-lived webcam color calibration from six oriented face readings."""

from collections import deque

import cv2
import numpy as np

from .faces import CENTERS, PRIMARY_AREA, SQUARE
from .scan import TOP, read_scan

NAMES = dict(U="white", R="red", F="green", D="yellow", L="orange", B="blue")
ORDER = "FRBLUD"
# The portrait preview is 432 x 768. Guide corners go clockwise from top left.
GUIDE = SQUARE * 80 + np.float32([96, 264])


def patches(image, corners, *, scanning=False):
    """Sample sticker interiors, avoiding a possible logo on the fixed center."""
    matrix = cv2.getPerspectiveTransform(np.float32(corners), SQUARE*24)
    crop = cv2.warpPerspective(image, matrix, (72, 72))
    cells = crop.reshape(3, 24, 3, 24, 3).transpose(0, 2, 1, 3, 4).reshape(9, 24, 24, 3)
    # Four strips around the middle of the cap. Sample all four equally
    # and stay inside the plastic so neighboring stickers do not vote.
    inset = 8 if scanning else 6
    inside = slice(inset, 24-inset)
    samples = cells[:, inside, inside].reshape(9, -1, 3).copy()
    cap = cells[4]
    depth = 2 if scanning else 3
    samples[4] = np.concatenate([np.rot90(cap, k)[3:3+depth, inside].reshape(-1, 3)
                                 for k in range(4)])
    return samples


def features(bgr):
    values = np.float32(bgr).reshape(1, -1, 3) / 255
    # Compare hue on a circle, weighted by saturation so neutral stickers
    # do not acquire an arbitrary hue. Normalize brightness across faces.
    hue, sat, value = cv2.split(cv2.cvtColor(values, cv2.COLOR_BGR2HSV))
    angle = np.deg2rad(hue)
    balanced = values * (.8 / np.maximum(.3, value))[..., None]
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2Lab)
    chroma = np.stack([np.cos(angle), np.sin(angle)], axis=-1) * (sat*55)[..., None]
    return np.concatenate([lab*.7, chroma], axis=-1).reshape(*bgr.shape[:-1], 5)


class Palette:
    def __init__(self, readings, examples=None, *, solved=False):
        self.white = np.float32(readings["U"][4])
        self.centers = features(np.array([readings[f][4] for f in ORDER]))
        for i, a in enumerate(self.centers):
            for j, b in enumerate(self.centers[:i]):
                if np.linalg.norm(a-b) < 12:
                    one, two = NAMES[ORDER[j]], NAMES[ORDER[i]]
                    raise ValueError(f"Centers too similar. Recheck {one} and {two}.")
        # A bright reflection can halve the saturation of yellow without
        # changing its hue. Model that highlight only on a solved scan.
        self.highlight = None
        if solved:
            yellow = np.float32(readings["D"][4])
            self.highlight = features(127.5 * (1 + yellow / max(1., yellow.max())))
        # Only retain variations consistent with the six reviewed colors.
        # Reject samples closer to a competing color or near the boundary.
        self.variants = []
        for i, face in enumerate(ORDER):
            for color in (examples or {}).get(face, ()):
                point = features(np.asarray(color))
                d = np.linalg.norm(self.centers-point, axis=1)
                if 5 < d[i] < 22 and d[i]+10 < np.delete(d, i).min():
                    self.variants.append((i, point))

    def classify(self, bgr):
        points = features(bgr)
        distances = np.linalg.norm(points[..., None, :] - self.centers, axis=-1)
        for i, variant in self.variants:
            alt = np.linalg.norm(points-variant, axis=-1)
            distances[..., i] = np.minimum(distances[..., i], alt+3)
        if self.highlight is not None:
            # A washed-out yellow can be closer to a pale green swatch.
            # Require a close highlight match and two bright channels.
            delta = np.linalg.norm(points-self.highlight, axis=-1)
            bright = (bgr[..., 1] > 215) & (bgr[..., 2] > 215)
            yellow = ORDER.index("D")
            distances[..., yellow] = np.minimum(distances[..., yellow],
                                                 np.where(bright & (delta < 8), delta+4, np.inf))
        labels = distances.argmin(axis=-1)
        first, second = np.moveaxis(np.partition(distances, 1, axis=-1)[..., :2], -1, 0)
        uncertain = (bgr.max(axis=-1) < 60) | (first > 30) | (second-first < 5) | (first > .8*second)
        # A finger covering a whole patch can win a unanimous white vote.
        # Reject a red cast relative to the scanned cap even in shadow.
        balanced = bgr / np.maximum(self.white, 1)
        red_cast = balanced[..., 2] > 1.16 * balanced[..., :2].max(axis=-1)
        red_cast &= bgr[..., 2] > 1.12 * bgr[..., :2].max(axis=-1)
        # A fingertip in mixed light can look dim and magenta even when
        # red alone looks neutral. Preserve bright whites under a color cast.
        green_dip = balanced[..., 1] < .93 * np.minimum(balanced[..., 0], balanced[..., 2])
        green_dip &= bgr[..., 1] < .94 * np.minimum(bgr[..., 0], bgr[..., 2])
        green_dip &= bgr.mean(axis=-1) < .85 * self.white.mean()
        uncertain |= (labels == ORDER.index("U")) & (red_cast | green_dip)
        return np.where(uncertain, len(ORDER), labels)

    def stickers(self, image, corners):
        return self.read(image, corners)[0]

    def read(self, image, corners):
        """Keep the fraction of the patch supporting each color, including abstentions."""
        pixels = patches(image, corners)
        labels = self.classify(pixels)
        # White stickers on this plane can reveal a change of color cast
        # since the scan. Only revisit undecided pixels and never feed the
        # correction back into the calibrated palette.
        neutral = (labels == ORDER.index("U")).mean(axis=1) >= .85
        unclear = labels == len(ORDER)
        # One bright, uniform patch can also reveal blue lighting. Keep
        # the stricter two-patch requirement for skin-like warm casts.
        if neutral.any() and unclear.any():
            whites = np.median(pixels[neutral], axis=1)
            chroma = whites / np.maximum(whites.mean(axis=1, keepdims=True), 1)
            clean = (len(whites) >= 2 or
                     (whites.min() > 145 and whites[0, 0] > 1.12*whites[0, 2]
                      and pixels[neutral].std(axis=1).max() < 13))
            if clean and whites.min() > 95 and np.ptp(chroma, axis=0).max() < .09:
                gain = self.white/self.white.mean() / chroma.mean(axis=0)
                if np.max(abs(gain-1)) > .07:
                    if len(whites) == 1:
                        unclear[4] = False
                    adjusted = np.clip(pixels[unclear]*np.clip(gain, .8, 1.25), 0, 255)
                    if adjusted.size:
                        labels[unclear] = self.classify(adjusted)
        counts = np.bincount((labels + 7*np.arange(9)[:, None]).ravel(), minlength=63)
        counts = counts.reshape(9, 7)[:, :6]
        best = counts.argmax(axis=1)
        strength = counts.max(axis=1)
        accepted = strength >= 87
        # Look for two intact quadrants beside a shadow or finger. Keep
        # the original pixel fractions, so partial reads carry less weight.
        partial = (strength >= 58) & ~accepted & (counts.sum(axis=1)-strength <= 4)
        partial[4] = False  # grip needs a reliable center rim
        for i in np.flatnonzero(partial):
            if ORDER[best[i]] in "RLU":
                continue  # a fingertip can mimic a warm or neutral patch
            blocks = (labels[i] == best[i]).reshape(2, 6, 2, 6).sum(axis=(1, 3))
            accepted[i] = (blocks >= 27).sum() >= 2
        stickers = "".join(ORDER[j] if ok else "?" for j, ok in zip(best, accepted))
        return stickers, counts / labels.shape[1]


def check_center(face, bgr):
    # Broad guards against presenting the wrong side. Actual sticker
    # classification uses the measured palette, including red vs orange.
    h, s, v = map(int, cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0])
    if face == "U":
        return s < 85 and v > 100
    lo, hi = dict(R=(-18, 9), L=(1, 24), D=(16, 49), F=(34, 94), B=(85, 142))[face]
    return s > 65 and v > 55 and lo <= (h-180 if h > 155 else h) <= hi


def frontal_grid(image, detections):
    """Orient a detector quadrilateral by the top edge in the camera preview."""
    choices = []
    h, w = image.shape[:2]
    for confidence, points in detections:
        corners = np.float32(points)[:, :2].copy()
        if not cv2.isContourConvex(corners) or np.any(corners < 0) or np.any(corners >= [w, h]):
            continue
        area = cv2.contourArea(corners, oriented=True)
        if area < 90**2:
            continue
        corners = np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges, axis=1)
        # Avoid accidentally assigning a side face or a diamond-shaped view
        # to the requested upright face.
        aligned = np.array([edges[0, 0], edges[1, 1], -edges[2, 0], -edges[3, 1]])
        if lengths.min() >= .57*lengths.max() and np.all(aligned >= .83*lengths):
            choices.append((area * confidence, corners))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def sticker_grid(image):
    """Find a nearly front-facing 3x3 lattice when the pose model misses it."""
    edges = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 0), 28, 84)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    squares = []
    for contour in contours:
        # Holes inside the edge map avoid double counting both sticker edges.
        area = cv2.contourArea(contour, oriented=True)
        if not 18**2 < area < 140**2:
            continue
        (x, y), (a, b), _ = cv2.minAreaRect(contour)
        if min(a, b) > .65*max(a, b) and area > .7*a*b:
            squares.append((x, y, np.sqrt(area)))
    if not 7 <= len(squares) <= 60:
        return None
    points = np.array(squares)
    for x, y, side in squares:
        offsets = points[:, :2] - [x, y]
        pitch = np.linalg.norm(offsets, axis=1)
        near = (pitch > .9*side) & (pitch < 1.65*side) & (abs(points[:, 2]-side) < .4*side)
        for right in offsets[near & (offsets[:, 0] > .85*pitch)]:
            for down in offsets[near & (offsets[:, 1] > .85*pitch)]:
                basis = np.array([right, down])
                if np.linalg.det(basis) < .8*side**2:
                    continue
                expected = (CENTERS-1.5) @ basis
                distances = np.linalg.norm(expected[:, None] - offsets, axis=2)
                matched = distances.min(axis=1) < .3*side
                if matched.sum() < 7:
                    continue
                observed = points[distances.argmin(axis=1)[matched], :2]
                transform, _ = cv2.findHomography(CENTERS[matched], observed)
                if transform is not None:
                    corners = cv2.perspectiveTransform(SQUARE[None], transform)[0]
                    return frontal_grid(image, [(1., corners)])
    return None


class GuidedScan:
    """Collect colors at steady positions even as the face moves in the image."""

    def __init__(self):
        self.readings = {}
        self.recent = deque(maxlen=20)
        self.face = ORDER[0]
        self.error = ""
        self.palette = self.scan = None
        self.blocked = []

    def observe(self, ms, image, corners=GUIDE):
        cells = patches(image, corners, scanning=True)
        colors = np.median(cells, axis=1)
        spread = np.max(np.abs(cells-colors[:, None, :]), axis=-1)
        clean = (spread < 32).mean(axis=1) >= .65
        self.recent.append((ms, colors, clean))

    def select(self, face):
        self.face = face
        self.recent.clear()
        self.blocked = []
        self.error = ""
        self.palette = self.scan = None

    def capture(self, now):
        frames = [r for r in self.recent if 0 <= now-r[0] <= 600]
        if len(frames) < 5 or frames[-1][0]-frames[0][0] < 220 or now-frames[-1][0] > 150:
            raise ValueError("Hold still for half a second before capturing.")
        values = np.array([row[1] for row in frames])
        colors = np.median(values, axis=0)
        stable = np.max(np.abs(values-colors), axis=2) < 24
        stable &= np.array([row[2] for row in frames])
        if not check_center(self.face, colors[4]):
            self.blocked = [4]
            raise ValueError(f"Show the {NAMES[self.face]} center. Keep its rim visible and try a small tilt.")
        self.blocked = np.flatnonzero(stable.mean(axis=0) < .65).tolist()
        if self.blocked:
            raise ValueError("Clear the amber dots. Try a slight tilt to avoid reflections.")
        self.readings[self.face] = colors
        self.select(next((f for f in ORDER if f not in self.readings), None))
        if self.face is None:
            try:
                palette = Palette(self.readings)
                self.scan = {f: "".join((ORDER+"?")[i] for i in palette.classify(self.readings[f]))
                             for f in TOP}
                uncertain = [NAMES[f] for f in TOP if "?" in self.scan[f]]
                if uncertain:
                    raise ValueError("Unclear stickers on " + ", ".join(uncertain))
                read_scan(self.scan)
                self.palette = palette
            except ValueError as exc:
                self.error = str(exc)

    def auto(self, ms, image, detections):
        corners = frontal_grid(image, detections)
        if corners is None:
            corners = sticker_grid(image)
        if self.recent and ms-self.recent[-1][0] > 150:
            self.recent.clear()
        if corners is None:
            return None, "Show one face straight on, with all four corners visible."
        self.observe(ms, image, corners)
        if len(self.recent) < 5 or ms-self.recent[0][0] < 350:
            return corners, "Hold still for automatic capture."
        try:
            self.capture(ms)
        except ValueError as error:
            return corners, str(error)
        return None, ""


# Narrower than check_center because the user hasn't named the face.
# Leave gaps for shaded orange vs red and washed-out yellow vs white.
SOLVED_RANGES = {
    "R": (-13, 2, 155), "L": (8, 19, 155), "D": (22, 40, 85),
    "F": (48, 89, 120), "B": (96, 132, 120),
}


def solved_sample(image, corners):
    """Estimate one solved face from sticker interiors in any orientation."""
    h, w = image.shape[:2]
    corners = np.ascontiguousarray(corners, np.float32)
    if (not cv2.isContourConvex(corners) or np.any(corners < 0)
            or np.any(corners >= [w, h])):
        return None
    area = cv2.contourArea(corners, oriented=True)
    edges = corners - np.roll(corners, 1, axis=0)
    ratio = area / max(1., np.max(np.sum(edges**2, axis=1)))
    if area < .65*h*w*PRIMARY_AREA or ratio < .18:
        return None

    cells = np.uint8(np.median(patches(image, corners, scanning=True), axis=1))
    hue, sat, value = cv2.cvtColor(cells[None], cv2.COLOR_BGR2HSV)[0].astype(int).T
    hue[hue > 155] -= 180
    labels = np.full(9, "?")
    for name, (lo, hi, minimum) in SOLVED_RANGES.items():
        labels[(lo <= hue) & (hue <= hi) & (sat >= minimum) & (value > 65)] = name
    # A cool cast on white can be stronger than the tint of pale green.
    # Keep the gap between white and saturated blue in dimmer light.
    cool = (hue >= 94) & (hue <= 134)
    white = (sat < 44) | (cool & ((sat < 108) | ((value > 210) & (sat < 140))))
    labels[white & (value > 130)] = "U"
    labels[(52 <= hue) & (hue <= 82) & (sat >= 54) & (value >= 125)] = "F"

    # On a solved cube the eight outer stickers are independent samples
    # of the cap color. A dark logo or a tinted rim must not set the white.
    outer = np.arange(9) != 4
    face = "U" if np.count_nonzero(outer & (labels == "U")) >= 5 else str(labels[4])
    if face == "?" or np.any(outer & (labels != face) & (labels != "?")):
        return None
    if face == "U" and labels[4] not in "U?" and not (cool[4] and sat[4] < 155):
        return None
    same = outer & (labels == face)
    if same.sum() < (5 if face == "U" else 6):
        return None
    # Reject a finger or glare outside the dominant patch cluster.
    median = np.median(cells[same], axis=0)
    spread = np.max(abs(cells-median), axis=1)
    same &= spread < 40
    if same.sum() < 5:
        return None
    color = np.median(cells[same], axis=0)
    quality = same.sum() * min(1., ratio/.55) / (1 + np.median(spread[same])/20)
    return face, color, quality, min(2, int(ratio*3))


def uniform_face(image, corners):
    result = solved_sample(image, corners)
    return result[:2] if result is not None else None


class RotationScan:
    """Learn a palette for an explicitly solved start, without orienting grids."""

    def __init__(self):
        self.readings = {}
        self.recent = {f: deque(maxlen=16) for f in ORDER}
        self.views = {f: [[], [], []] for f in ORDER}
        self.examples = {f: [] for f in ORDER}
        self.palette = None
        self.error = ""
        self.last_visible = None
        self.revision = 0
        self.last_frame = None

    def retake(self, face):
        del self.readings[face]
        self.recent[face].clear()
        for group in self.views[face]:
            group.clear()
        self.examples[face].clear()
        self.palette = None
        self.error = ""
        self.last_visible = None

    def refine(self, face):
        # Give each range of tilt a bounded vote. A long pause at one
        # angle should not drown out a clearer view from another angle.
        colors, weights = [], []
        for group in self.views[face]:
            for color, quality in group:
                colors.append(color)
                weights.append(quality / max(2, len(group)))
        colors = np.array(colors)
        points = features(colors)
        distances = np.linalg.norm(points[:, None]-points, axis=-1)
        # Pick an observed color near the middle of the reliable readings.
        # Cap the influence of a distant reflection on the selected swatch.
        brightness = colors.max(axis=1)
        cost = distances + .05 * abs(brightness[:, None]-brightness)
        primary = np.argmin(np.minimum(cost, 25) @ weights)
        self.readings[face] = colors[primary]
        alternatives = self.examples[face]
        alternatives.clear()
        nearest = distances[primary].copy()
        for _ in range(4):
            score = np.where(distances[primary] < 22, nearest, 0.)
            index = score.argmax()
            if score[index] <= 5:
                break
            alternatives.append(colors[index])
            nearest = np.minimum(nearest, distances[index])
        self.revision += 1

    def observe(self, ms, image, detections):
        if self.last_frame is not None and ms <= self.last_frame:
            return []
        self.last_frame = ms
        outlines = []
        seen = set()
        revision = self.revision
        for _, corners in detections:
            result = solved_sample(image, corners)
            if result is None:
                continue
            face, color, quality, tilt = result
            self.last_visible = ms
            outlines.append(corners)
            recent = self.recent[face]
            if face in seen:
                continue
            seen.add(face)
            recent.append((ms, color, quality))
            matches = [(t, c, q) for t, c, q in recent
                       if ms-t <= 500 and np.max(abs(c-color)) < 30]
            if len(matches) < 3 or ms-matches[0][0] < 60:
                continue
            _, colors, weights = zip(*matches)
            group = self.views[face][tilt]
            group.append((np.median(colors, axis=0), np.mean(weights)))
            recent.clear()
            # Retain clear observations when later views are more occluded.
            if len(group) > 6:
                weakest = min(range(len(group)), key=lambda i: group[i][1])
                group.pop(weakest)
                if weakest == len(group):
                    continue
            self.refine(face)
        if self.revision != revision and len(self.readings) == len(ORDER):
            try:
                readings = {f: [c]*9 for f, c in self.readings.items()}
                self.palette = Palette(readings, self.examples, solved=True)
                self.error = ""
            except ValueError as exc:
                self.palette = None
                self.error = str(exc)
        return outlines
