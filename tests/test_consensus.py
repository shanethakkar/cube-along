"""Practice recognition from incomplete grids, independently of prompts."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import numpy as np

from check_sticker_reads import isolated
from cubealong.estimation import StateTracker, sticker_map
from cubealong.geometry import SOLVED, moved
from cubealong.sequence import HiddenTurn, TurnConsensus
from cubealong.settled import observation
from cubealong.surface import practice_colors
from cubealong.tracking import initial_state
from test_intelligence import faces


def started():
    tracker = StateTracker(practice=True)
    for i in range(6):
        tracker.step(i*40, faces(SOLVED))
    return tracker


class ConsensusTests(unittest.TestCase):
    def test_missing_second_center_both_directions_and_half_turn(self):
        for move in ("U", "U'", "U2", "D", "D'", "D2"):
            for covered in (0, 1):
                with self.subTest(move=move, covered=covered):
                    tracker = started()
                    state = moved(SOLVED, move)
                    pair = faces(state)[:2]
                    colors = pair[covered].stickers
                    pair[covered].stickers = colors[:4]+"?"+colors[5:]
                    for ms in (240, 280, 320):
                        tracker.step(ms, pair)
                    self.assertFalse(tracker.moves)
                    row = tracker.step(360, pair)
                    self.assertEqual(tracker.moves, [move])
                    self.assertEqual(sticker_map(tracker.state), state)
                    self.assertTrue(row["consensus"])
                    self.assertEqual(row["decision"], "uncertain")
                    self.assertNotEqual(row["grip"], "direct")

    def test_a_disputed_cell_requires_direct_centers(self):
        for center in ("R", "?"):
            tracker = started()
            pair = faces(moved(SOLVED, "U"))[:2]
            pair[1].stickers = "BBBR"+center+"RRLR"
            for i in range(6, 14):
                tracker.step(i*40, pair)
            self.assertEqual(tracker.moves, ["U"] if center == "R" else [])

    def test_one_face_can_verify_an_undo_but_cannot_decide_an_ambiguous_strip(self):
        tracker = started()
        turn = moved(SOLVED, "R")
        for i in range(6, 16):
            tracker.step(i*40, faces(turn, one=True))
        self.assertFalse(tracker.moves)
        for i in range(16, 22):
            tracker.step(i*40, faces(turn))
        self.assertEqual(tracker.moves, ["R"])
        # Reorient the striped face. One roll still matches staying put.
        regrip = faces(turn, one=True)
        regrip[0].stickers = "".join(np.rot90(np.array(list(regrip[0].stickers)).reshape(3, 3)).flat)
        for i in range(22, 28):
            tracker.step(i*40, regrip)
        self.assertEqual(tracker.moves, ["R"])
        for i in range(28, 35):
            tracker.step(i*40, faces(SOLVED, one=True))
        self.assertEqual(tracker.moves, ["R", "R'"])

    def test_hidden_projected_and_expired_evidence(self):
        pair = faces(moved(SOLVED, "U"))[:2]
        pair[1].stickers = "BBBR?RRRR"
        _, pose, fits = observation(pair)
        state = initial_state([])
        history = HiddenTurn()
        vote = TurnConsensus()
        for ms in (20, 70, 120, 800, 850, 900):
            self.assertIsNone(vote.observe(ms, pose, fits, state, history))
        history.possible[2] = True
        self.assertIsNone(vote.observe(950, pose, fits, state, history))
        history.clear()
        pair[1].projected = True
        for ms in range(1000, 1600, 40):
            self.assertIsNone(vote.observe(ms, pose, fits, state, history))

    def test_red_center_needs_a_saturated_majority(self):
        h = np.full((9, 25), 176, np.uint8)
        v = np.full_like(h, 165)
        for n, expected in ((14, "?"), (15, "R")):
            s = np.zeros_like(h)
            s[4, :n] = 235
            self.assertEqual(practice_colors("?"*9, None, h, s, v, False)[4], expected)
        h[4] = 6
        self.assertEqual(practice_colors("?"*9, None, h, s, v, False)[4], "?")

    def test_isolated_sensor_scoring_uses_only_start_and_camera(self):
        times = np.arange(0, 1040, 40)
        grids = [faces(SOLVED if t < 500 else moved(SOLVED, "F")) for t in times]
        for actual, result in (("F", "exact"), ("R", "incorrect")):
            states = [initial_state([]), initial_state([actual])]
            scores = isolated(times, [500], states, grids)
            self.assertEqual(scores["practice_"+result], 1)
        self.assertFalse(isolated(times, [500, 700], states, grids))
