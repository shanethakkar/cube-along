"""State recovery, observation boundaries, and the player-facing presentation."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install vision dependencies")

import numpy as np

from cubealong.estimation import StateTracker, neighborhoods, sticker_map
from cubealong.geometry import NORMALS, SOLVED, moved
from cubealong.pose import ROTATIONS
from cubealong.probe import Probe
from test_intelligence import START, faces
from test_scan import grids


def camera(state, front, top):
    """Show a fixed-center state with the requested camera-facing axes."""
    rotation = next(r for r in ROTATIONS if np.array_equal(r @ NORMALS[front], NORMALS["F"])
                    and np.array_equal(r @ NORMALS[top], NORMALS["U"]))
    return faces({tuple(rotation @ p): color for p, color in state.items()})


class EstimationTests(unittest.TestCase):
    def test_search_counts_layouts_once_even_for_commuting_moves(self):
        permutations, depth = neighborhoods()
        self.assertEqual(np.bincount(depth).cumsum().tolist(), [1, 19, 262, 3502])
        self.assertEqual(len(set(row.tobytes() for row in permutations)), len(depth))

    def test_recover_layout_with_unknown_move_order_then_follow_a_real_turn(self):
        probe = Probe(grids(START), estimate=True)
        end = moved(moved(START, "R"), "L")
        self.assertEqual(end, moved(moved(START, "L"), "R"))
        for i in range(6):
            probe.step(i*40, faces(START))
        for i in range(6, 10):
            probe.step(i*40, [])
        for i in range(10, 19):
            row, _, _ = probe.step(i*40, faces(end))
        self.assertEqual(probe.model.state, end)
        self.assertEqual(probe.state, end)
        self.assertEqual(sticker_map(probe.tracker.state), end)
        self.assertTrue(row["history_gap"])
        self.assertFalse(probe.model.history)
        self.assertFalse(probe.moves)
        wrong_turn = moved(end, "R'")
        for i in range(19, 27):
            row, _, _ = probe.step(i*40, faces(wrong_turn))
        self.assertEqual(probe.moves, ["R'"])
        self.assertEqual(probe.model.state, wrong_turn)
        self.assertTrue(row["history_gap"])

    def test_recover_three_steps_after_a_gap_without_adding_moves(self):
        tracker = StateTracker()
        end = moved(moved(moved(SOLVED, "R"), "U"), "F")
        for i in range(6):
            tracker.step(i*40, faces(SOLVED))
        for i in range(10):
            row = tracker.step(620+i*40, faces(end))
        self.assertTrue(row["history_gap"])
        self.assertEqual(sticker_map(tracker.state), end)
        self.assertFalse(tracker.moves)

    def test_later_evidence_can_replace_a_recovery_using_the_prior_layout(self):
        tracker = StateTracker(grids(START))
        for i in range(6):
            tracker.step(i*40, faces(START))
        # Four turns apart, but each is two turns from the last scan.
        for ms, first, second in ((550, "R", "U"), (1100, "L", "F")):
            end = moved(moved(START, first), second)
            for i in range(8):
                tracker.step(ms+i*40, faces(end))
            self.assertEqual(sticker_map(tracker.state), end)
            self.assertFalse(tracker.moves)

    def test_partial_face_needs_a_continuous_grip_and_stays_tentative(self):
        # Two different two-turn states show the exact same partial red grid.
        likely = moved(moved(SOLVED, "U"), "B")
        rival = moved(moved(SOLVED, "D'"), "F'")
        for top, expected in (("B", likely), ("F", rival), (None, None)):
            with self.subTest(top=top):
                probe = Probe(estimate=True)
                for i in range(6):
                    probe.step(i*40, camera(SOLVED, "R", top or "B"))
                partial = camera(SOLVED, "R", "B")[:1]
                partial[0].stickers = "DD??R?B??"
                start = 240 if top else 900
                for i in range(16):
                    row, _, _ = probe.step(start+i*40, partial)
                self.assertEqual(row["layout"], "likely" if top else "holding")
                self.assertEqual(probe.model.preview, expected)
                self.assertEqual(probe.model.state, SOLVED)
                self.assertEqual(probe.state, SOLVED)
                self.assertFalse(probe.moves)
                if top:
                    for i in range(12):
                        probe.step(start+640+i*40, camera(expected, "R", top))
                    self.assertEqual(probe.model.state, expected)
                    self.assertFalse(probe.moves)
                probe.step(start+1100, [])
                self.assertIsNone(probe.model.preview)

    def test_one_frame_or_projected_grids_cannot_recover_a_layout(self):
        tracker = StateTracker()
        for i in range(6):
            tracker.step(i*40, faces(SOLVED))
        end = moved(moved(SOLVED, "U"), "R'")
        tracker.step(240, faces(end))
        projected = faces(end)
        projected[1].projected = True
        for i in range(7, 25):
            row = tracker.step(i*40, projected)
        self.assertEqual(row["layout"], "holding")
        self.assertEqual(sticker_map(tracker.estimate), SOLVED)
        self.assertFalse(tracker.moves)

    def test_estimator_keeps_player_right_opposite_camera_right(self):
        from check_angles import project
        from cubealong.faces import Face
        probe = Probe(estimate=True)
        for i in range(15):
            state = SOLVED if i < 6 else moved(SOLVED, "R")
            probe.step(i*40, [Face(.95, xy, grids(state)[f]) for f, xy in project(22, 20)])
        self.assertEqual(probe.model.centers()["R"], "R")
        self.assertEqual(probe.model.centers()["L"], "L")
        self.assertEqual(probe.model.history, [("R", "Right (red) · clockwise")])
