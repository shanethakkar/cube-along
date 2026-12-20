"""Camera-free sequence recognition and scoring against independent logs."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install the vision dependencies first")

import numpy as np

from check_stream import score_updates
from cubealong.estimation import StateTracker, sticker_map
from cubealong.geometry import SOLVED, moved
from cubealong.paths import PathEvidence
from cubealong.probe import Probe
from cubealong.settled import observation
from cubealong.tracking import initial_state
from test_intelligence import START, faces
from test_scan import grids


class StreamTests(unittest.TestCase):
    def test_brief_intermediates_preserve_wrong_direction_and_continue(self):
        for start in (SOLVED, START):
            probe = Probe(grids(start), estimate=True)
            views = [start]*6
            # Only two frames of each intermediate. The second move
            # is a different face, despite the prompt asking for undo.
            for move in ("U", "R'", "F"):
                views.extend([moved(views[-1], move)]*2)
            sequence = []
            for i, state in enumerate(views + [views[-1]]*6):
                sample, _, _ = probe.step(i*33, faces(state))
                if sample.get("sequence"):
                    sequence.append(i)
            self.assertEqual(len(sequence), 1)
            self.assertEqual(probe.moves, ["U", "R'", "F"])
            self.assertEqual(probe.model.state, views[-1])
            self.assertFalse(sample["history_gap"])
            end = moved(views[-1], "F'")
            for i in range(18, 26):
                probe.step(i*33, faces(end))
            self.assertEqual(probe.moves, ["U", "R'", "F", "F'"])
            self.assertEqual(probe.model.state, end)

    def test_direct_intermediates_disambiguate_order_after_dropouts(self):
        for path in (["L", "R"], ["R", "L"], ["F", "U", "R'"]):
            for direct in (True, False):
                state = START
                tracker = StateTracker(grids(state))
                views = [faces(state)]*6
                for move in path:
                    state = moved(state, move)
                    pair = faces(state)
                    if not direct:
                        for face in pair:
                            face.projected = True
                    views += [pair]*2 + [[]]*3
                restored = 0
                for i, view in enumerate(views+[faces(state)]*9):
                    sample = tracker.step(i*40, view)
                    restored += int(sample.get("path_recovered", False))
                self.assertEqual(sticker_map(tracker.state), state)
                self.assertEqual(tracker.moves, path if direct else [])
                self.assertEqual(restored, int(direct))
                self.assertEqual(sample["history_gap"], not direct)

    def test_repeated_two_turn_evidence_vetoes_one_fleeting_single(self):
        start = initial_state([], None)
        single = initial_state(["F'"])
        pair = moved(moved(SOLVED, "U2"), "F'")
        evidence = PathEvidence()
        for ms, state in enumerate([pair]*3 + [moved(SOLVED, "F'")]*2):
            _, pose, fits = observation(faces(state))
            evidence.observe(ms*40, pose, fits, start)
            if ms == 3:
                self.assertTrue(evidence.conflicts(start, single))
        self.assertFalse(evidence.conflicts(start, single))
        evidence.observe(900, None, [], start)
        self.assertFalse(evidence.conflicts(start, single))

    def test_no_claim_about_order_for_a_hidden_opposite_pair(self):
        target = moved(moved(START, "R"), "L")
        for middle in ([], [faces(moved(START, "L"))]):
            tracker = StateTracker(grids(START))
            frames = [faces(START)]*6 + middle + [[]]*3 + [faces(target)]*12
            for i, view in enumerate(frames):
                row = tracker.step(i*40, view)
            self.assertTrue(row["history_gap"])
            self.assertEqual(sticker_map(tracker.state), target)
            self.assertFalse(tracker.moves)

    def test_ambiguous_row_needs_repeated_direct_disambiguation(self):
        tracker = StateTracker()
        for i in range(6):
            tracker.step(40*i, faces(SOLVED))
        end = moved(SOLVED, "D")
        for i in range(6, 24):
            partial = faces(SOLVED if i < 14 else end)[:2]
            for face in partial:
                face.stickers = "???" + face.stickers[3:]
            tracker.step(40*i, partial)
        tracker.step(960, faces(end))
        self.assertFalse(tracker.moves)
        for i in range(25, 35):
            tracker.step(40*i, faces(end))
        self.assertEqual(tracker.moves, ["D"])

    def test_retired_decoder_restarts_only_from_a_stable_matching_view(self):
        tracker = StateTracker()
        for i in range(8):
            tracker.step(40*i, faces(SOLVED))
        first = tracker.stream.decoder
        first.confirmations.rescan = True
        for i in range(8, 18):
            tracker.step(i*40, faces(SOLVED, one=True))
        tracker.step(720, faces(SOLVED))
        tracker.step(920, faces(SOLVED))
        self.assertIs(first, tracker.stream.decoder)
        for i in range(24, 31):
            tracker.step(i*40, faces(SOLVED))
        self.assertIsNot(first, tracker.stream.decoder)
        np.testing.assert_array_equal(tracker.state, tracker.stream.decoder.beam.states[0])
        self.assertFalse(tracker.moves)


class StreamScoreTests(unittest.TestCase):
    def test_grouping_gap_and_incorrect_history(self):
        half = moved(SOLVED, "R2")
        end = moved(moved(half, "L"), "R")
        expected = ["R", "R", "L", "R"]
        a = score_updates(SOLVED, expected, [(8, half, ["R2"]), (30, end, [])])
        self.assertEqual((a["through_turn"], a["matched_updates"]), (4, 2))
        # The same final state cannot validate the wrong move order.
        b = score_updates(SOLVED, expected, [(8, half, ["R2"]), (30, end, ["R", "L"])])
        self.assertEqual((b["through_turn"], b["first_unmatched_frame"]), (2, 30))

    def test_stop_scoring_at_first_wrong_layout_even_if_tracker_later_recovers(self):
        result = score_updates(SOLVED, ["R"], [(2, moved(SOLVED, "L"), []),
                                                (4, moved(SOLVED, "R"), ["R"])])
        self.assertEqual(result, dict(updates=2, matched_updates=0, through_turn=0,
                                      first_unmatched_frame=2))
