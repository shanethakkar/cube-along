"""Exercise the camera preview with synthetic colors, occlusions and wrong priors."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import cv2
import numpy as np

from cubealong.geometry import SOLVED, moved
from cubealong.preview import PreviewTracker
from cubealong.surface import SurfaceTrack, read, sample, seam
from cubealong.tracking import initial_state
from test_intelligence import faces

START = initial_state([])
RIGHT = np.eye(12)[0]


class PatchTests(unittest.TestCase):
    def test_partial_green_and_finger_on_white(self):
        box = faces(SOLVED)[0]
        box.stickers = "?U??U????"
        hsv = np.zeros((9, 25, 3), np.uint8)
        hsv[0, :12] = (59, 72, 161)
        hsv[1] = (153, 65, 152)
        hsv[2, :12] = (59, 72, 161)
        hsv[2, 12:] = (31, 140, 205)
        hsv[3] = (94, 212, 203)
        hsv[4] = (104, 124, 218)
        patches = [cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]
        result, = read([box], [box], patches)
        self.assertEqual(result.stickers, "F???U????")
        self.assertEqual(box.stickers, "?U??U????")
        box.projected = True
        self.assertEqual(read([box], [box], patches)[0].stickers[4], "?")

    def test_projected_samples_are_isolated_by_sticker(self):
        box = faces(SOLVED)[0]
        image = np.zeros((768, 432, 3), np.uint8)
        image[:] = (0, 200, 255)
        patches = sample(image, [box])
        self.assertEqual(patches.shape, (1, 9, 25, 3))
        self.assertEqual(read([box], [], patches)[0].stickers, "D"*9)
        self.assertEqual(read([], [], sample(image, [])), [])

    def test_shared_edge_respects_winding_and_rejects_separate_faces(self):
        left, right = faces(SOLVED)[:2]
        slots = seam(left.corners, right.corners)
        self.assertIsNotNone(slots)
        shifted = seam(left.corners, np.roll(right.corners, 1, axis=0))
        self.assertEqual(slots[4], shifted[4])
        self.assertIsNone(seam(left.corners, right.corners+400))


class SurfaceTests(unittest.TestCase):
    def test_readable_changed_strip_responds_without_logging_wrong_prior(self):
        tracker = PreviewTracker(START)
        tracker.observe(0, faces(SOLVED), 0., RIGHT, patches=faces(SOLVED))
        observed = faces(moved(SOLVED, "U"))
        tracker.observe(40, observed, .9, RIGHT, patches=observed)
        self.assertEqual(tracker.preview.reason, "surface")
        np.testing.assert_array_equal(tracker.preview.state, initial_state(["U"]))
        np.testing.assert_array_equal(tracker.search.anchor, START)

    def test_single_plane_needs_recent_roll_and_repeated_evidence(self):
        for initial in (False, True):
            tracker = SurfaceTrack(START)
            if initial:
                tracker.step(0, faces(SOLVED), START, START)
            strip = faces(moved(SOLVED, "U"))[:1]
            for ms in (40, 80):
                self.assertIsNone(tracker.step(ms, strip, START, START))
            result = tracker.step(120, strip, START, START)
            if initial:
                np.testing.assert_array_equal(result, initial_state(["U"]))
            else:
                self.assertIsNone(result)
            self.assertIsNone(tracker.step(600, strip, START, START))
            self.assertIsNone(tracker.row)

    def test_lone_strip_cannot_replace_one_turn_with_an_unrelated_turn(self):
        tracker = SurfaceTrack(START)
        tracker.step(0, faces(SOLVED), START, START)
        for ms in (40, 80, 120, 160):
            result = tracker.step(ms, faces(moved(SOLVED, "R"))[:1], START, initial_state(["U"]))
            self.assertIsNone(result)

    def test_colorless_outline_expires_and_mixed_scan_uses_full_search(self):
        tracker = SurfaceTrack(START)
        tracker.step(0, faces(SOLVED), START, START)
        blank = faces(SOLVED)[:1]
        blank[0].stickers = "?"*9
        for ms in (40, 80, 120, 160):
            self.assertIsNone(tracker.step(ms, blank, START, START))
        self.assertIsNone(tracker.row)
        mixed = initial_state(["U", "F"])
        tracker = SurfaceTrack(mixed)
        tracker.step(0, faces(moved(moved(SOLVED, "U"), "F")), mixed, mixed)
        self.assertFalse(tracker.simple)
