"""Repeatable stress checks of the webcam reader and turn decisions. No camera."""

import argparse
from collections import Counter
import json

import cv2
import numpy as np

from cubealong.calibration import ORDER, Palette
from cubealong.faces import Face, SQUARE, read_face
from cubealong.geometry import COLORS, NORMALS, SOLVED, TURNS, moved, view
from cubealong.pose import ROTATIONS
from cubealong.scan import TOP, face_points
from cubealong.settled import SettledTracker


def grids(state):
    return {f: "".join(state[p] for p in face_points(f)) for f in TOP}


def project(yaw, elevation, focal=920, distance=14):
    """Physically visible faces from the camera, specified in the player frame."""
    right, up, eye = np.array(view(yaw, elevation))
    result = []
    for f, n in NORMALS.items():
        if eye @ n * distance <= 1.5:
            continue
        points = np.array(face_points(f))[[0, 2, 8, 6]]
        corners = 1.5*np.array(n) + (points-1.5*np.array(n))*1.5
        xy = corners @ np.stack([right, -up]).T
        xy = np.float32([216, 384] + focal * xy / (distance-corners @ eye)[:, None])
        area = cv2.contourArea(xy)
        if area > .10*np.max(np.sum((xy-np.roll(xy, 1, axis=0))**2, axis=1)):
            result.append((f, xy))
    return sorted(result, key=lambda pair: -cv2.contourArea(pair[1]))


class Measured:
    """Let read_face apply its real geometry checks to already labeled cells."""

    def __init__(self, cells):
        self.cells = cells

    def stickers(self, image, corners):
        return self.cells


FRAME = np.zeros((768, 432, 3), np.uint8)
ANGLES = [(0, 30), (-30, 30), (30, 30), (47, 12), (-18, 9), (70, 20)]
CONDITIONS = ("clear", "corner jitter", "occluded", "color flicker", "regrip", "hidden", "noisy idle")


def sequence(rng, start, move, angle, condition):
    before = grids(start)
    after = grids(moved(start, move))
    if condition == "regrip":
        after = grids(moved(start, "y"))
    if condition == "noisy idle":
        after = before
    initial = project(30, 30)
    target = project(*angle)
    for frame in range(20):
        if frame in (6, 7):
            yield []
            continue
        layout = initial if frame < 6 else target
        colors = before if frame < 6 else after
        faces = []
        for f, xy in layout:
            cells = list(colors[f])
            jitter = 1.5
            if frame >= 8:
                if condition == "corner jitter":
                    jitter = 7
                elif condition == "occluded":
                    for i in rng.choice(9, 3, replace=False):
                        cells[i] = "?"
                elif condition == "hidden":
                    if faces:
                        break
                    cells = [c if c == b else "?" for c, b in zip(cells, before[f])]
                elif condition in ("color flicker", "noisy idle") and not faces and frame%3:
                    i = int(rng.choice([0, 1, 2, 3, 5, 6, 7, 8]))
                    cells[i] = str(rng.choice([c for c in ORDER if c != cells[i]]))
            points = np.float32(xy+rng.normal(0, jitter, xy.shape))
            face = read_face(FRAME, points, .9, palette=Measured("".join(cells)))
            if face is not None:
                faces.append(face)
        yield faces


def show_pair(state, pair):
    """Rotate the held cube so the requested centers fill a two-face view."""
    anchor, other = pair
    rotation = next(r for r in ROTATIONS
                    if np.array_equal(r @ NORMALS[anchor], NORMALS["B"])
                    and np.array_equal(r @ NORMALS[other], NORMALS["R"]))
    visible = grids({tuple(rotation @ p): color for p, color in state.items()})
    return [Face(.9, xy, visible[f]) for f, xy in project(45, 0)]


def turns(seed, tracker_type=SettledTracker):
    results = {}
    for condition in CONDITIONS:
        rng = np.random.default_rng(seed)
        counts = Counter()
        by_angle = Counter()
        reveals = Counter()
        for angle in ANGLES:
            for move in TURNS:
                state = SOLVED
                for token in rng.choice(TURNS, 15):
                    state = moved(state, token)
                tracker = tracker_type(grids(state))
                pair = None
                changed = False
                for frame, faces in enumerate(sequence(rng, state, move, angle, condition)):
                    info = tracker.step(50*frame, faces)
                    changed |= info.get("recovered_layout", False) or info.get("layout") == "likely"
                    if frame >= 8 and info.get("reveal"):
                        pair = info["reveal"]
                negative = condition in ("regrip", "hidden", "noisy idle")
                if not tracker.locked:
                    outcome = "no grip"
                elif negative and changed:
                    outcome = "unexpected layout"
                elif tracker.moves == ([] if negative else [move]):
                    outcome = "withheld" if negative else "correct"
                elif not tracker.moves:
                    outcome = "missed"
                    by_angle[str(angle)] += 1
                    if pair:
                        # Score the initial miss separately. The ideal reveal
                        # has clean corners and no occlusion or color errors.
                        faces = show_pair(moved(state, move), pair)
                        for i in range(8):
                            tracker.step(1400+i*50, faces)
                        status = "correct" if tracker.moves == [move] else (
                            "wrong" if tracker.moves else "unresolved")
                        reveals[status] += 1
                else:
                    outcome = "wrong or extra"
                counts[outcome] += 1
        results[condition] = dict(counts=counts, misses=by_angle, second_view=reveals)
    return results


def lighting(seed):
    """Test the real color reader with projected synthetic sticker pixels."""
    results = {}
    colors = {f: np.array(COLORS[f][::-1]) for f in ORDER}
    palette = Palette({f: [c]*9 for f, c in colors.items()})
    for name, gain, offset in [
        ("neutral", [1, 1, 1], 0), ("shadow", [.52, .52, .52], 0),
        ("warm", [.76, .97, 1.24], 0), ("cool", [1.27, 1, .78], 0),
        ("reflection", [.82, .82, .82], 66),
    ]:
        counts = Counter()
        rng = np.random.default_rng(seed)
        for angle in ANGLES:
            for f, corners in project(*angle):
                for k in range(6):
                    names = rng.choice(list(ORDER), 9)
                    names[4] = ORDER[k]
                    patch = np.zeros((120, 120, 3), dtype=np.uint8)
                    for i, key in enumerate(names):
                        x, y = 40*(i%3), 40*(i//3)
                        pixels = colors[key]*gain + offset + rng.normal(0, 5, (36, 36, 3))
                        patch[y+2:y+38, x+2:x+38] = np.clip(pixels, 0, 255)
                    transform = cv2.getPerspectiveTransform(SQUARE*40, corners)
                    image = cv2.warpPerspective(patch, transform, (432, 768))
                    measured = read_face(image, corners, palette=palette)
                    for expected, got in zip(names, measured.stickers if measured else "?"*9):
                        counts["unknown" if got == "?" else "correct" if expected == got else "wrong"] += 1
        results[name] = counts
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    from cubealong.temporal import TemporalTracker
    from cubealong.estimation import StateTracker
    tracker_type = StateTracker if args.estimate else TemporalTracker if args.temporal else SettledTracker
    print(json.dumps(dict(seed=args.seed, lighting=lighting(args.seed),
                          turns=turns(args.seed, tracker_type)), indent=2))
