"""Check webcam geometry against known cube views with missing detections."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2")):
    raise unittest.SkipTest("Install vision dependencies")

import cv2
import numpy as np

from check_angles import project
from cubealong.bridge import GridMemory
from cubealong.calibration import ORDER, Palette
from cubealong.estimation import StateTracker
from cubealong.faces import read_grids
from cubealong.geometry import COLORS
from cubealong.refine import cube_grids


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        self.memory = GridMemory()

    def scene(self, yaw, elevation, distance=21):
        image = np.zeros((768, 432, 3), np.uint8)
        detections = []
        for face, corners in project(yaw, elevation, 960, distance):
            cv2.fillConvexPoly(image, np.int32(corners), COLORS[face][::-1])
            detections.append((.9, corners))
        return image, detections

    def test_rigid_fit_recovers_an_observed_but_displaced_center(self):
        image, detections = self.scene(0, 17, distance=24)
        detections[1][1][:, 1] -= 14
        raw = read_grids(image, detections, palette=self.palette)
        self.assertEqual(raw[1].stickers[4], "?")
        result = cube_grids(0, image, detections, self.palette, self.memory)
        self.assertEqual([f.stickers[4] for f in result], ["B", "U"])
        self.assertFalse(result[1].projected)
        self.assertIn("?", result[1].stickers)

    def test_missing_side_is_measured_but_cannot_lock_or_confirm_turns(self):
        tracker = StateTracker()
        for i in range(15):
            image, detections = self.scene(25, 0)
            if i >= 7:
                cv2.fillConvexPoly(image, np.int32(detections[1][1]), COLORS["U"][::-1])
            faces = cube_grids(50*i, image, detections[:1], self.palette, self.memory)
            self.assertEqual(faces[1].stickers, ("U" if i >= 7 else "R")*9)
            self.assertTrue(faces[1].projected)
            tracker.step(50*i, faces)
        self.assertFalse(tracker.locked)
        self.assertFalse(tracker.moves)
        self.assertIsNone(self.memory.anchor)

    def test_background_opposite_color_and_ambiguous_tilts_abstain(self):
        for fill in ("flat", "opposite", "two sides"):
            with self.subTest(fill=fill):
                image, detections = self.scene(25, 25 if fill == "two sides" else 0)
                if fill == "flat":
                    image[:] = COLORS["R"][::-1]
                    cv2.fillConvexPoly(image, np.int32(detections[0][1]), COLORS["B"][::-1])
                elif fill == "opposite":
                    cv2.fillConvexPoly(image, np.int32(detections[1][1]), COLORS["F"][::-1])
                faces = cube_grids(0, image, detections[:1], self.palette, self.memory)
                self.assertEqual(len(faces), 1)
                self.assertEqual(faces[0].stickers, "B"*9)
