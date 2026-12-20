"""Geometry checks with known projection, independent of the corner detector."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2")):
    raise unittest.SkipTest("Install requirements-vision.txt for geometry checks")

import cv2
import numpy as np

from cubealong.faces import CENTERS, Face, Lighting, read_face
from cubealong.geometry import COLORS
from cubealong.pose import CORNERS, ROTATIONS, SLOTS, camera_matrix, fit_pose


class GridTests(unittest.TestCase):
    def test_sticker_voting_and_missing_patch(self):
        colors = "RLDUBFFRD"
        block = np.uint8([COLORS[c][::-1] for c in colors]).reshape(3, 3, 3)
        image = cv2.resize(block, (180, 180), interpolation=cv2.INTER_NEAREST)
        image[0:60, 60:120] = 0
        corners = np.float32([[0, 0], [180, 0], [180, 180], [0, 180]])
        dest = np.float32([[49, 15], [201, 45], [165, 186], [12, 160]])
        patch = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, dest), (240, 200))
        face = read_face(patch, dest)
        self.assertEqual(face.stickers, "R?DUBFFRD")
        self.assertLess(np.linalg.norm(face.project(CENTERS)[4]-[106, 102]), 5)
        self.assertIsNone(read_face(patch, dest[::-1]))
        self.assertIsNone(read_face(np.zeros_like(patch), dest))

    def test_cool_light_and_glare(self):
        hsv = np.full((150, 150, 3), (42, 156, 230), np.uint8)
        hsv[50:100, 50:100] = (0, 0, 255)
        hsv[100:, :50] = (80, 255, 200)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        corners = np.float32([[0, 0], [150, 0], [150, 150], [0, 150]])
        self.assertEqual(read_face(image, corners, cool=True).stickers, "DDDD?DFDD")

    def test_cube_rotations_are_proper_permutations(self):
        self.assertEqual(len(set(map(tuple, SLOTS))), 24)
        for grip, slots in zip(ROTATIONS, SLOTS):
            self.assertEqual(np.linalg.det(grip), 1)
            self.assertEqual(sorted(slots), list(range(54)))

    def test_known_right_face_and_depth(self):
        # Camera sees green in front, red at image right, and white above.
        rot = np.diag([1., -1., -1.]) @ cv2.Rodrigues(np.array([.35, -.52, .02]))[0]
        t = np.array([.3, -.1, 10.])
        cam = camera_matrix((768, 432))
        right = np.array([[1.5, 1.5, 1.5], [1.5, 1.5, -1.5],
                          [1.5, -1.5, -1.5], [1.5, -1.5, 1.5]])
        top = np.array([[-1.5, 1.5, -1.5], [1.5, 1.5, -1.5],
                        [1.5, 1.5, 1.5], [-1.5, 1.5, 1.5]])

        def face(coords, color):
            xy = cv2.projectPoints(coords, rot, t, cam, None)[0][:, 0]
            return Face(.94, np.float32(xy), color*9)

        faces = [face(CORNERS, "F"), face(right, "R"), face(top, "U")]
        self.assertGreater(faces[1].corners[:, 0].mean(), faces[0].corners[:, 0].mean())
        pose = fit_pose(faces, (768, 432))
        self.assertEqual(len(pose.faces), 3)
        np.testing.assert_allclose(pose.rotation, rot, atol=1e-5)
        np.testing.assert_allclose(pose.translation, t, atol=1e-5)
        self.assertIsNone(fit_pose([], (768, 432)))

    def test_automatic_lighting_needs_cube_evidence(self):
        light = Lighting()
        self.assertFalse(light.finish_frame())
        patch = np.full((72, 72, 3), (42, 175, 203), np.uint8)
        light.observe(patch)
        self.assertTrue(light.finish_frame())
        self.assertTrue(light.finish_frame())
        patch[:] = (30, 195, 240)
        for _ in range(5):
            light.observe(patch)
            light.finish_frame()
        self.assertFalse(light.cool)

    def test_cool_white_rejects_finger_tint(self):
        hsv = np.full((150, 150, 3), (98, 68, 224), np.uint8)
        hsv[50:100, 50:100] = (7, 41, 190)
        corners = np.float32([[0, 0], [150, 0], [150, 150], [0, 150]])
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual(read_face(image, corners, cool=True).stickers, "UUUU?UUUU")
