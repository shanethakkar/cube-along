"""Camera-free checks of detector conditioning and motion compensation."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import cv2
import numpy as np

from cubealong.faces import Face, SQUARE
from cubealong.finder import Stabilizer, detector_table
from cubealong.surface import read

BOX = SQUARE*30 + 38


class FinderTests(unittest.TestCase):
    def test_correction_only_for_cool_cast_preserves_source(self):
        for white in ([247, 246, 245], [158, 188, 244], [55, 48, 37]):
            self.assertIsNone(detector_table(np.float32(white)))
        white = np.float32([248, 189, 157])
        image = np.uint8([[white, [100, 30, 15]]])
        before = image.copy()
        adjusted = cv2.LUT(image, detector_table(white))
        self.assertLess(np.ptp(adjusted[0, 0]), np.ptp(white))
        self.assertGreater(adjusted[0, 1, 2], image[0, 1, 2])
        np.testing.assert_array_equal(image, before)

    def test_measured_translation_survives_jitter_and_corner_reordering(self):
        tracker = Stabilizer()
        texture = np.random.default_rng(5).integers(0, 256, (170, 170, 3), np.uint8)
        tracker.step(0, texture, [(.9, BOX)])
        noise = np.float32([[2, 3], [-2, 3], [-2, -3], [2, -3]])
        for ms, dx in ((35, 0), (70, 6)):
            image = np.roll(texture, dx, axis=1)
            truth = BOX + np.float32([dx, 0])
            observed = np.roll(truth+noise, 2, axis=0)
            (_, result), = tracker.step(ms, image, [(.9, observed)])
            np.testing.assert_allclose(result, truth, atol=1.)

    def test_missing_face_and_stale_history_are_not_reused(self):
        tracker = Stabilizer()
        image = np.random.default_rng(9).integers(0, 256, (170, 170, 3), np.uint8)
        tracker.step(0, image, [(.9, BOX)])
        self.assertEqual(tracker.step(35, image, []), [])
        (_, result), = tracker.step(70, image, [(.9, BOX+3)])
        np.testing.assert_array_equal(result, BOX+3)
        (_, result), = tracker.step(300, image, [(.9, BOX)])
        np.testing.assert_array_equal(result, BOX)

    def test_dim_orange_is_not_forced_to_red_if_the_scan_abstains(self):
        box = Face(.9, BOX, "?"*9)
        calibrated = Face(.9, BOX, "LL?LL?LL?")
        hsv = np.full((9, 25, 3), (5, 225, 120), np.uint8)
        pixels = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        result, = read([box], [calibrated], [pixels], cool=True)
        self.assertEqual(result.stickers, calibrated.stickers)

    def test_cool_light_needs_a_band_and_preserves_unknown_center(self):
        hsv = np.zeros((9, 25, 3), np.uint8)
        hsv[[0, 4]] = (150, 168, 129)
        hsv[6] = (111, 86, 230)
        hsv[7] = (118, 127, 218)

        def classify():
            box = Face(.9, BOX, "?"*9)
            pixels = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            return read([box], [], [pixels], cool=True)[0].stickers

        self.assertEqual(classify(), "??????U??")
        hsv[1] = (149, 118, 127)
        self.assertEqual(classify(), "RR????U??")
