"""Check the simulator independently of the optional neural network."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2")):
    raise unittest.SkipTest("Install vision dependencies")

import cv2
import numpy as np

from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.synthetic import PERMS, POINTS, SIZE, draw_cube, render
from cubealong.vision import FACES


class SyntheticTests(unittest.TestCase):
    def test_mixed_turns_follow_the_legal_cube(self):
        state = SOLVED
        labels = np.repeat(np.arange(1, 7), 9)
        for move, perm in zip(TURNS, PERMS):
            state = moved(state, move)
            labels = labels[perm]
            self.assertEqual([FACES[i] for i in labels], [state[p] for p in POINTS])

    def test_moving_the_crop_cannot_reveal_a_hidden_face(self):
        def view_at(center):
            return draw_cube(np.random.default_rng(123), np.zeros((SIZE, SIZE, 3), np.uint8),
                             np.zeros((SIZE, SIZE), np.uint8), np.array(center), 50, "L", 0)
        labels, faces, visible = view_at([20, 20])
        other, shifted, kept = view_at([140, 140])
        np.testing.assert_array_equal(labels, other)
        np.testing.assert_array_equal(visible, kept)
        np.testing.assert_allclose(shifted, faces+120, atol=.0001)

    def test_repeatable_geometry_and_backgrounds(self):
        for seed in (0, 1, 7):
            a, b = render(seed), render(seed)
            np.testing.assert_array_equal(a.image, b.image)
            np.testing.assert_array_equal(a.labels, b.labels)
            np.testing.assert_array_equal(a.faces, b.faces)
        blank = twisted = angled = False
        for seed in range(48):
            scene = render(seed)
            self.assertEqual(scene.image.shape, (SIZE, SIZE, 3))
            self.assertEqual(scene.labels.shape, (SIZE, SIZE))
            self.assertLess(scene.labels.max(), len(FACES))
            self.assertLessEqual(len(scene.faces), 3)
            for face in scene.faces:
                self.assertGreater(cv2.contourArea(face, oriented=True), 0)
            if not scene.labels.any():
                self.assertEqual(len(scene.faces), 0)
                blank = True
            twisted |= bool(scene.degrees and scene.labels.any())
            angled |= len(scene.faces) >= 2
        self.assertTrue(blank and twisted and angled)
