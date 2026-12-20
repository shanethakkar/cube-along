"""The model is a read-only reconstruction in the player's coordinate system."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install vision dependencies")

import cv2
import numpy as np

from check_angles import grids, project
from cubealong.faces import Face
from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.model_view import (CAMERA, PLAYER, PRESENTATION, CubeView, describe,
                                  nearest_grip, relative_face, render)
from cubealong.pose import ROTATIONS
from cubealong.probe import Probe


class ModelTests(unittest.TestCase):
    def test_player_right_is_camera_left(self):
        # White up, green facing the player, red on the player's right.
        for temporal in (False, True):
            probe = Probe(grids(SOLVED), temporal=temporal)
            for i in range(14):
                cells = grids(SOLVED if i < 6 else moved(SOLVED, "R"))
                view = [Face(.95, corners, cells[f]) for f, corners in project(22, 20)]
                probe.step(i*40, view)
            model = probe.model
            self.assertEqual(model.history, [("R", "Right (red) · clockwise")])
            self.assertEqual(model.state, moved(SOLVED, "R"))
            self.assertGreater((PLAYER @ model.rotation)[0, 0], 0)
            self.assertLess((CAMERA @ model.rotation)[0, 0], 0)
            self.assertEqual(model.centers()["R"], "R")
            self.assertIsNotNone(model.picture(600, camera=True))

    def test_regrip_preserves_turn_names_and_state(self):
        model = CubeView()
        model.update(0, PLAYER, ["R"])
        # Red moves to the top, orange to the bottom.
        roll = cv2.Rodrigues(np.array([0., 0., np.pi/2]))[0]
        model.update(500, PLAYER @ roll, ["R"])
        self.assertEqual(model.centers()["U"], "R")
        self.assertEqual(model.centers()["D"], "L")
        self.assertEqual(model.state, moved(SOLVED, "R"))
        model.update(600, PLAYER @ roll, ["R", "R'"])
        self.assertEqual(model.history, [("R", "Right (red) · clockwise"),
                                         ("U'", "Top (red) · counterclockwise")])
        self.assertEqual(model.state, SOLVED)

    def test_unknown_grip_never_assumes_a_relative_direction(self):
        model = CubeView()
        self.assertIsNone(model.picture(0))
        model.update(0, PLAYER, [])
        model.update(500, None, ["L"])
        self.assertEqual(model.history[-1], ("?", "Orange center · clockwise"))
        self.assertEqual(model.seen, 0)
        diagonal = cv2.Rodrigues(np.array([0., np.pi/4, 0.]))[0]
        self.assertIsNone(nearest_grip(PLAYER @ diagonal))

    def test_every_grip_preserves_direction_and_six_distinct_faces(self):
        for r in ROTATIONS:
            grip = nearest_grip(PLAYER @ r)
            self.assertEqual({relative_face(f, grip) for f in "UDFBLR"}, set("UDFBLR"))
            for move in TURNS:
                self.assertEqual(describe(move, grip)[0][1:], move[1:])

    def test_last_known_layout_survives_missing_and_ambiguous_frames(self):
        scan = moved(SOLVED, "F")
        probe = Probe(grids(scan), temporal=True)
        view = [Face(.95, corners, grids(scan)[f]) for f, corners in project(20, 20)]
        for i in range(6):
            probe.step(i*40, view)
        model = probe.model
        previous = np.array(model.picture(200))
        self.assertEqual(model.seen, 200)
        for i in range(6, 25):
            probe.step(i*40, view[:1] if i < 12 else [])
        np.testing.assert_array_equal(previous, np.array(model.picture(1000)))
        self.assertEqual(model.seen, 200)
        self.assertEqual(model.state, scan)
        self.assertFalse(model.history)

    def test_pair_animation_and_all_endpoints(self):
        model = CubeView()
        model.update(0, PLAYER, ["R", "U"])
        self.assertEqual(model.state, moved(moved(SOLVED, "R"), "U"))
        first = np.array(model.picture(75))
        second = np.array(model.picture(240))
        self.assertFalse(np.array_equal(first, second))
        np.testing.assert_array_equal(np.array(model.picture(400)),
                                      np.array(render(model.state, PRESENTATION)))
        for move in TURNS:
            last = np.array(render(SOLVED, PRESENTATION, move, 1), dtype=float)
            target = np.array(render(moved(SOLVED, move), PRESENTATION))
            self.assertLess(np.mean(abs(last-target)), .01)
