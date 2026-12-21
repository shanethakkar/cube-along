"""Perspective motion and display checks without a detector or camera."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install vision dependencies")

import cv2
import numpy as np

from check_angles import grids, project
from cubealong.faces import Face
from cubealong.framing import detail_view
from cubealong.geometry import COLORS, NORMALS, SOLVED, moved, rotation, view
from cubealong.layers import LayerMotion
from cubealong.probe import Probe
from cubealong.settled import observation


START = moved(moved(moved(SOLVED, "R"), "U"), "F'")


def faces(state):
    labels = grids(state)
    return [Face(.95, xy, labels[f]) for f, xy in project(32, 23, 614.4)]


def frame(state, move, angle, yaw=32, tilt=23, *, wide=False):
    """Project the sticker corners independently of the app's 3D renderer."""
    image = np.zeros((768, 432, 3), np.uint8)
    right, up, eye = np.array(view(yaw, tilt))
    patches = []
    turns, rotate = rotation(move, angle/90)
    if wide:
        def turns(point):
            return np.dot(point, NORMALS[move[0]]) >= 0
    for p, color in state.items():
        normal = NORMALS[SOLVED[p]]
        if eye @ (rotate(normal) if turns(p) else normal) <= 1.5/14:
            continue
        a, b = np.flatnonzero(np.array(normal) == 0)
        vertices = []
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            point = np.array(p, dtype=float)
            point[a] += x*.45
            point[b] += y*.45
            vertices.append(rotate(point) if turns(p) else point)
        corners = np.array(vertices)
        xy = [216, 384] + 614.4*(corners @ np.stack([right, -up]).T)/(14-corners@eye)[:, None]
        patches.append(((corners@eye).mean(), np.int32(xy), color))
    for _, points, color in sorted(patches, key=lambda x: x[0]):
        cv2.fillConvexPoly(image, points, COLORS[color][::-1], lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(image, (5, 5), .8)


class LayerTests(unittest.TestCase):
    def setUp(self):
        _, self.pose, self.fits = observation(faces(START))

    def track(self, move, angles):
        tracker = LayerMotion()
        tracker.step(0, frame(START, move, 0), self.pose, self.fits)
        return [tracker.step(i*40, frame(START, move, angle), None, [])
                for i, angle in enumerate(angles, 1)]

    def test_rotating_tangents_on_three_axes_and_both_directions(self):
        angles = range(10, 71, 10)
        for move in ("U", "U'", "R", "R'", "B", "B'"):
            with self.subTest(move=move):
                measured = self.track(move, angles)
                for expected, (name, progress) in zip(angles[1:], measured[1:]):
                    self.assertEqual(name, move)
                    self.assertAlmostEqual(progress*90, expected, delta=7)

    def test_early_strip_response_and_interrupted_turn(self):
        for move in ("U", "y"):
            tracker = LayerMotion(early=True)
            tracker.step(0, frame(START, move, 0), self.pose, self.fits)
            values = [tracker.step(i*40, frame(START, move, angle), None, [])
                      for i, angle in enumerate((8, 16, 24, 16, 8, 0), 1)]
            if move == "U":
                self.assertEqual(values[1][0], move)
                self.assertLess(values[1][1], values[2][1])
                self.assertIsNone(values[-1])
            else:
                self.assertFalse(any(values))

    def test_reverse_before_completion_and_regrip(self):
        values = self.track("U", [10, 20, 30, 40, 30, 20, 10, 0])
        self.assertGreater(values[3][1], values[4][1])
        self.assertIsNone(values[-1])
        self.assertFalse(any(self.track("y", range(10, 71, 10))))

    def test_ambiguous_or_stale_grip_cannot_start_a_turn(self):
        initial = frame(START, "R", 0)
        _, one, choices = observation(faces(START)[:1])
        for pose, fits, delay in [(one, choices, 40), (self.pose, self.fits, 140)]:
            tracker = LayerMotion()
            tracker.step(0, initial, pose, fits)
            self.assertIsNone(tracker.step(delay, frame(START, "R", 20), None, []))
        self.pose.faces[0].projected = True
        tracker.step(0, initial, self.pose, self.fits)
        self.assertIsNone(tracker.stamp)

    def test_preview_is_read_only_and_a_different_turn_can_win(self):
        probe = Probe(estimate=True)
        for ms in range(0, 400, 40):
            probe.step(ms, faces(SOLVED), frame(SOLVED, "U", 0))
        self.assertTrue(probe.locked)
        still = probe.model.picture(360)
        for i in range(1, 5):
            sample, _, _ = probe.step(360+i*40, [], frame(SOLVED, "U", i*10))
        self.assertEqual(sample["layer_preview"]["move"], "U")
        self.assertEqual(probe.model.layer[0], "U")
        self.assertNotEqual(still.tobytes(), probe.model.picture(520).tobytes())
        self.assertEqual(probe.model.state, SOLVED)
        self.assertEqual(probe.moves, [])
        self.assertEqual(probe.model.history, [])
        # The top layer returns unseen. Only a right turn is confirmed.
        for ms in range(560, 1040, 40):
            probe.step(ms, faces(moved(SOLVED, "R")))
        self.assertIsNone(probe.model.layer)
        self.assertEqual(probe.moves, ["R"])
        self.assertEqual(probe.model.state, moved(SOLVED, "R"))

    def test_matching_confirmation_finishes_the_preview(self):
        model = Probe().model
        model.update(0, np.eye(3), [])
        model.layer = "R", .6
        model.update(40, np.eye(3), ["R"])
        self.assertIsNone(model.layer)
        self.assertLess(model.animation[0][0], 40)
        model.picture(130)
        self.assertFalse(model.animation)

    def test_detail_crop_ignores_a_uniform_background(self):
        image = np.zeros((360, 640, 3), np.uint8)
        image[:] = COLORS["B"][::-1]
        self.assertIsNone(detail_view(image))
        image[140:180, 40:80] = COLORS["D"][::-1]
        crop = detail_view(image)
        self.assertEqual(crop.shape, (768, 432, 3))
        self.assertTrue(np.any(np.all(crop == COLORS["D"][::-1], axis=2)))
