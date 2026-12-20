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
from cubealong.settled import observation


class ModelTests(unittest.TestCase):
    def test_steady_grip_rejects_noise_but_follows_a_deliberate_tilt(self):
        model = CubeView()
        model.update(0, PLAYER, [])
        for i in range(1, 21):
            angle = np.deg2rad(5*(-1)**i)
            model.update(i*60, cv2.Rodrigues(np.array([angle, 0., 0.]))[0] @ PLAYER, [])
            self.assertLess(np.linalg.norm(cv2.Rodrigues(model.rotation @ PLAYER.T)[0]),
                            np.deg2rad(2))
        target = cv2.Rodrigues(np.deg2rad([20., 0., 0.]))[0] @ PLAYER
        for i in range(21, 26):
            model.update(i*60, target, [])
        self.assertLess(np.linalg.norm(cv2.Rodrigues(model.rotation @ target.T)[0]),
                        np.deg2rad(4))

    def test_single_plane_tilt_flip_and_one_frame_jump_do_not_move_model(self):
        model = CubeView()
        view = [Face(.95, corners, f*9) for f, corners in project(20, 20)]
        _, pose, fits = observation(view)
        model.follow(0, pose, fits, [])
        start = model.rotation.copy()
        _, partial, choices = observation(view[:1])
        jump = cv2.Rodrigues(np.deg2rad([40., 0., 0.]))[0]
        model.follow(50, partial, choices, [], continued=jump @ start)
        np.testing.assert_allclose(model.rotation, start)
        pose.rotation = jump @ pose.rotation
        model.follow(100, pose, fits, [])
        self.assertEqual(model.seen, 50)
        np.testing.assert_allclose(model.rotation, start)
        model.follow(150, pose, fits, [])
        self.assertEqual(model.seen, 150)
        self.assertGreater(np.linalg.norm(model.rotation-start), .3)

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
        self.assertEqual(model.seen, 440)
        self.assertEqual(model.state, scan)
        self.assertFalse(model.history)

    def test_one_center_can_follow_a_small_roll_but_cannot_acquire_a_grip(self):
        model = CubeView()
        view = project(20, 20, focal=614.4)

        def show(ms, roll, count):
            r = cv2.Rodrigues(np.array([0., 0., roll]))[0][:2, :2]
            center = np.array([216, 384])
            faces = [Face(.95, np.float32((xy-center) @ r.T + center), f*9)
                     for f, xy in view[:count]]
            _, pose, fits = observation(faces)
            model.follow(ms, pose, fits, [])

        show(0, 0., 1)
        self.assertIsNone(model.seen)
        show(40, 0., 2)
        initial = model.rotation.copy()
        show(80, .15, 1)
        show(120, .30, 1)
        self.assertTrue(model.partial)
        self.assertEqual(model.seen, 120)
        self.assertGreater(model.rotation[0, 1]-initial[0, 1], .1)
        show(160, 1., 1)  # Too far from every recent alignment.
        self.assertEqual(model.seen, 120)
        show(400, .30, 1)
        self.assertEqual(model.seen, 120)
        show(440, .30, 2)
        self.assertEqual(model.seen, 440)
        self.assertFalse(model.partial)
        self.assertEqual(model.state, SOLVED)
        self.assertFalse(model.history)

    def test_brief_opposite_center_read_does_not_flip_the_display(self):
        model = CubeView()
        faces = [Face(.95, xy, f*9) for f, xy in project(20, 20)[:2]]
        self.assertEqual(faces[1].stickers, "U"*9)
        for ms, face in [(0, "U"), (40, "D"), (80, "U")]:
            faces[1].stickers = face*9
            _, pose, fits = observation(faces)
            self.assertEqual(len(fits), 1)
            model.follow(ms, pose, fits, [])
            self.assertEqual(model.seen, 0 if ms == 40 else ms)
            self.assertEqual(model.centers()["U"], "U")

    def test_late_sequence_keeps_full_history_without_a_long_animation_queue(self):
        model = CubeView()
        model.update(0, PLAYER, ["R", "U", "F", "L'"])
        self.assertEqual([token for token, _ in model.history], ["R", "U", "F", "L'"])
        self.assertEqual([move for _, _, move in model.animation], ["F", "L'"])
        self.assertEqual(model.animation[0][1], moved(moved(SOLVED, "R"), "U"))
        target = moved(moved(model.animation[0][1], "F"), "L'")
        self.assertEqual(model.state, target)
        np.testing.assert_array_equal(np.array(model.picture(330)), np.array(render(target, PRESENTATION)))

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
