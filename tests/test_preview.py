"""Camera-to-preview boundaries. Synthetic views have no lesson prompts."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import cv2
import numpy as np

from cubealong.calibration import GUIDE, ORDER
from cubealong.faces import Face
from cubealong.geometry import SOLVED, moved
from cubealong.layers import SliceMotion
from cubealong.live import AdaptiveCrop, green_edges
from cubealong.model_view import CubeView, PLAYER, render
from cubealong.pose import CENTER
from cubealong.preview import GripCandidates, LayoutPreview, NearbyLayouts, StickerMemory
from cubealong.recovery import measure
from cubealong.tracking import initial_state
from cubealong.vision import FACES
from test_intelligence import faces
from test_layers import START, frame, faces as layer_faces

STARTING = initial_state([])
TOP = initial_state(["U'"])


class CropTests(unittest.TestCase):
    def test_scale_ignores_forecasts_and_outliers(self):
        crop = AdaptiveCrop()
        face = faces(SOLVED)[0]
        image = np.zeros((768, 432, 3), np.uint8)
        square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        self.assertEqual(crop.update_size([]), 384)
        for _ in range(15):
            face.corners = 100*square
            self.assertEqual(crop.step(image, [face]).shape, (64, 64, 3))
            self.assertEqual(crop.size, 260)
        face.corners = 10*square
        self.assertEqual(crop.update_size([face]), 260)
        face.projected = True
        for _ in range(20):
            self.assertEqual(crop.update_size([face]), 260)
        face.projected = False
        for _ in range(15):
            crop.update_size([face])
        self.assertEqual(crop.size, 160)
        face.corners = 200*square
        for _ in range(15):
            crop.update_size([face])
        self.assertEqual(crop.size, 384)

    def test_green_recheck_leaves_center_occlusions_and_original_alone(self):
        frame = np.full((768, 432, 3), (60, 135, 60), np.uint8)
        votes = np.zeros((9, 6))
        votes[:, ORDER.index("D")] = 1
        votes[1, :] = 0
        votes[1, ORDER.index("F")] = .4
        face = Face(.95, GUIDE, "D?D?DDUFD", votes, visibility=np.ones(9))
        face.visibility[2] = 0
        checked, = green_edges(frame, [face])
        self.assertEqual(checked.stickers, "FFD?DFUFF")
        self.assertEqual(face.stickers, "D?D?DDUFD")
        frame[:] = (60, 160, 155)
        self.assertEqual(green_edges(frame, [face])[0].stickers, face.stickers)
        face.projected = True
        frame[:] = (60, 135, 60)
        self.assertIs(green_edges(frame, [face])[0], face)


class RescueTests(unittest.TestCase):
    def test_stuck_wrong_leader_and_undo_without_changing_anchor(self):
        guard = NearbyLayouts()
        preview = LayoutPreview(STARTING)
        wrong = initial_state(["R", "U", "L"])
        preview.step(0, wrong, 10, wrong[None], wrong)
        for offset, observed in [(100, TOP), (400, STARTING)]:
            for ms in range(offset, offset+101, 50):
                nearby = guard.step(ms, observed[None], STARTING, preview.state)
                reason = preview.step(ms, wrong, 10, observed[None], None, nearby=nearby)
            self.assertEqual(reason, "nearby")
            np.testing.assert_array_equal(preview.state, observed)
            np.testing.assert_array_equal(guard.anchor, STARTING)

    def test_two_turns_need_direct_evidence_and_reset_on_anchor_change(self):
        guard = NearbyLayouts()
        pair = initial_state(["B", "R"])
        for ms in range(0, 301, 50):
            self.assertIsNone(guard.step(ms, np.stack([pair, pair]), STARTING, STARTING))
        for ms in (400, 450):
            self.assertIsNone(guard.step(ms, pair[None], STARTING, STARTING))
        np.testing.assert_array_equal(guard.step(500, pair[None], STARTING, STARTING), pair)
        self.assertIsNone(guard.step(550, pair[None], TOP, STARTING))

    def test_rolls_must_agree_on_a_unique_short_explanation(self):
        guard = NearbyLayouts()
        wrong = initial_state(["B", "R", "U"])
        for ms in range(0, 301, 50):
            for rival in (STARTING, initial_state(["F"])):
                self.assertIsNone(guard.step(ms, np.stack([TOP, rival]), STARTING, wrong))
        for ms in (400, 450, 500):
            result = guard.step(ms, np.stack([TOP, initial_state(["U", "F"])]), STARTING, wrong)
        np.testing.assert_array_equal(result, TOP)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = LayoutPreview(STARTING)
        self.views = TOP[None]

    def step(self, ms, views=None, best=TOP, gap=5):
        return self.preview.step(ms, best, gap, self.views if views is None else views, None)

    def test_all_rolls_must_rule_out_current_and_a_missing_frame_cannot_trigger(self):
        for ms in range(0, 240, 40):
            self.assertIsNone(self.step(ms, np.stack([TOP, STARTING])))
        self.assertIsNone(self.step(240))
        self.assertIsNone(self.step(280, gap=2))
        self.assertIsNone(self.step(320, []))
        self.assertIsNone(self.step(360, STARTING[None]))
        self.assertEqual(self.step(400), "repeated")
        self.assertTrue(self.preview.stale(750))
        np.testing.assert_array_equal(self.preview.state, TOP)
        self.preview.step(800, TOP, 6, self.views, STARTING)
        np.testing.assert_array_equal(self.preview.state, STARTING)

    def test_lost_cadence_and_changed_leader_reset_the_wait(self):
        self.step(0)
        self.step(40)
        self.assertIsNone(self.step(500))
        self.step(535, best=STARTING)
        self.assertIsNone(self.step(570))
        self.assertIsNone(self.step(610))
        self.assertEqual(self.step(650), "repeated")

    def test_half_turn_waits_for_more_than_a_red_orange_swap(self):
        half = initial_state(["D2"])
        warm = np.where((STARTING == FACES.index("R")) & (half == FACES.index("L")), half, 0)
        self.assertEqual(np.count_nonzero(warm), 3)
        for ms in range(0, 240, 40):
            self.assertIsNone(self.step(ms, warm[None], best=half))
        self.assertIsNone(self.step(240, half[None], best=half))
        self.assertEqual(self.step(280, half[None], best=half), "repeated")

    def test_weak_votes_can_only_supplement_an_observed_change(self):
        diff = np.flatnonzero(TOP != STARTING)
        partial = TOP.copy()
        partial[diff] = 0
        for ms in (0, 40, 80):
            self.assertIsNone(self.preview.step(ms, TOP, 6, partial[None], None, TOP))
        partial[diff[0]] = TOP[diff[0]]
        self.assertEqual(self.preview.step(120, TOP, 6, partial[None], None, TOP), "pooled")

    def test_votes_align_across_grid_reindexing_and_exclude_occlusions(self):
        memory = StickerMemory()
        grids = faces(SOLVED)
        for f in grids:
            f.votes = .4*np.eye(6)[[ORDER.index(c) for c in f.stickers]]
            f.visibility = np.ones(9)
            f.visibility[0] = 0
        # Preserve a trustworthy center for this test of weak edge votes.
        for f in grids:
            f.votes[4] /= .4
        for ms in [0, 35, 70]:
            for f in grids:
                f.corners = np.roll(f.corners, 1, axis=0)
                f.visibility = np.rot90(f.visibility.reshape(3, 3), -1).ravel()
            pose, fits, views, _ = measure(grids)
            pooled = memory.step(ms, pose, fits, False)
            if ms < 70:
                self.assertIsNone(pooled)
        self.assertEqual(np.count_nonzero(pooled), 7*len(pose.faces))
        self.assertFalse(pooled[CENTER].any())
        np.testing.assert_array_equal(pooled[pooled != 0], STARTING[pooled != 0])
        self.assertIsNone(memory.step(105, pose, fits, True))
        self.assertIsNone(memory.step(140, pose, fits, False))
        self.assertIsNone(memory.step(175, pose, fits, False))
        self.assertIsNone(memory.step(210, None, [], False))

    def test_stale_is_distinct_from_repeated_visual_disagreement(self):
        self.step(0, STARTING[None])
        self.step(400, [])
        self.assertTrue(self.preview.stale(400))
        self.assertFalse(self.preview.disputed)
        for ms in (420, 470, 520):
            self.step(ms, TOP[None], gap=0)
        self.assertTrue(self.preview.disputed)
        self.step(570, STARTING[None])
        self.assertFalse(self.preview.disputed)

    def test_unobserved_votes_do_not_survive(self):
        memory = StickerMemory()
        grids = faces(SOLVED)
        for f in grids:
            f.votes = np.eye(6)[[ORDER.index(c) for c in f.stickers]]
        pose, fits, _, _ = measure(grids)
        for ms in (0, 40, 80):
            pooled = memory.step(ms, pose, fits, False)
        self.assertTrue(pooled.any())
        for f in pose.faces:
            f.votes[:] = 0
        self.assertFalse(memory.step(120, pose, fits, False).any())


class GripTests(unittest.TestCase):
    def test_unresolved_roll_cannot_start_or_reacquire_a_grip(self):
        view, memory = CubeView(), GripCandidates()
        full, direct, _, _ = measure(faces(SOLVED))
        one, fits, _, _ = measure(faces(SOLVED, one=True))
        memory.follow(view, 0, one, fits)
        self.assertIsNone(view.rotation)
        memory.follow(view, 40, full, direct)
        base = view.rotation.copy()
        # Lose one center but retain a measured corner and its two planes.
        grids = faces(SOLVED)[:2]
        grids[1].stickers = grids[1].stickers[:4]+"?"+grids[1].stickers[5:]
        partial, fits, _, _ = measure(grids)
        self.assertEqual(len(fits), 4)
        partial.rotation = cv2.Rodrigues(np.array([.0, .2, .0]))[0] @ full.rotation
        memory.follow(view, 80, partial, fits)
        self.assertTrue(view.partial)
        self.assertEqual(view.seen, 80)
        self.assertFalse(np.allclose(view.rotation, base))
        self.assertEqual(len(memory.angles), 4)
        memory.follow(view, 400, partial, fits)
        self.assertEqual(view.seen, 80)
        memory.follow(view, 450, full, direct)
        self.assertEqual(view.seen, 450)

    def test_weak_center_only_recovers_the_view_after_repetition(self):
        view, memory = CubeView(), GripCandidates()
        full, direct, _, _ = measure(faces(SOLVED))
        memory.follow(view, 0, full, direct)
        grids = faces(SOLVED)[:2]
        weak = grids[0]
        weak.votes = np.zeros((9, 6))
        weak.votes[4, ORDER.index("F")] = .5
        pose, fits, views, _ = measure(grids)
        self.assertEqual(len(fits), 4)
        for ms in (500, 540):
            memory.follow(view, ms, pose, fits, grids)
            self.assertEqual(view.seen, 0)
        memory.follow(view, 580, pose, fits, grids)
        self.assertTrue(view.partial)
        self.assertEqual(view.seen, 580)
        self.assertEqual(len(views), 4)
        np.testing.assert_array_equal(measure(grids)[2], views)

    def test_roll_can_continue_but_never_resume_after_a_gap(self):
        view, memory = CubeView(), GripCandidates()
        full, direct, _, _ = measure(faces(SOLVED))
        memory.follow(view, 0, full, direct)
        one, fits, _, _ = measure(faces(SOLVED, one=True))
        for ms in range(50, 1601, 50):
            memory.follow(view, ms, one, fits)
        self.assertTrue(view.partial)
        self.assertEqual(view.seen, 1600)
        memory.follow(view, 1900, one, fits)
        self.assertEqual(view.seen, 1600)


class SliceTests(unittest.TestCase):
    def test_slice_axis_directions_regrip_and_outer_turn(self):
        pose, fits, _, _ = measure(layer_faces(START))
        for move in ("M", "M'", "E", "E'", "S", "S'", "U", "y"):
            with self.subTest(move=move):
                motion = SliceMotion()
                motion.step(0, frame(START, move, 0), pose, fits)
                for i in range(1, 4):
                    value = motion.step(i*40, frame(START, move, 10*i), None, [])
                    if move in ("U", "y") or i == 1:
                        self.assertIsNone(value)
                    else:
                        self.assertEqual(value[0], move)
                        self.assertAlmostEqual(value[1]*90, i*10, delta=6)
                self.assertIsNone(motion.step(500, frame(START, move, 50), None, []))

    def test_reversing_a_slice_and_rejecting_a_wide_turn(self):
        pose, fits, _, _ = measure(layer_faces(START))
        for move in "MESUDLRFB":
            with self.subTest(move=move):
                motion = SliceMotion()
                motion.step(0, frame(START, move, 0), pose, fits)
                wide = move not in "MES"
                values = [motion.step(i*40, frame(START, move, a, wide=wide), None, [])
                          for i, a in enumerate((10, 20, 30, 40, 30, 20, 10, 0), 1)]
                if wide:
                    self.assertFalse(any(values))
                else:
                    self.assertGreater(values[3][1], values[5][1])
                    self.assertIsNone(values[-1])

    def test_rendered_slice_matches_physical_endpoint(self):
        for move in ("M", "E'", "S"):
            actual = np.array(render(START, PLAYER, move, 1.))
            expected = np.array(render(moved(START, move), PLAYER))
            self.assertLess(np.abs(actual.astype(float)-expected).mean(), .5)
