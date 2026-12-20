"""Causal decisions, real pixel sampling, and conservative occlusion handling."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install vision dependencies")

import cv2
import numpy as np

from cubealong.bridge import GridMemory
from cubealong.calibration import ORDER, Palette
from cubealong.faces import CENTERS
from cubealong.geometry import COLORS, SOLVED, moved
from cubealong.motion import Flow
from cubealong.occlusion import covered_cells, mask_whites
from cubealong.probe import Probe
from cubealong.temporal import TemporalTracker
from test_intelligence import START, faces
from test_scan import grids


class TemporalTests(unittest.TestCase):
    def test_interrupted_pair_requires_a_distinct_intermediate_and_clear_endpoint(self):
        middle = moved(SOLVED, "U")
        end = moved(middle, "R'")
        for mode in ("missing centers", "no grids", "one frame", "projected",
                     "contradictory center", "gap", "projected endpoint"):
            with self.subTest(mode=mode):
                probe = Probe(temporal=True)
                for i in range(6):
                    probe.step(i*40, faces(SOLVED))
                partial = faces(middle)
                for face in partial:
                    face.stickers = face.stickers[:4]+"?"+face.stickers[5:]
                if mode == "projected":
                    partial[1].projected = True
                if mode == "contradictory center":
                    front = partial[0]
                    front.stickers = front.stickers[:4]+"B"+front.stickers[5:]
                for i in range(6, 10):
                    hidden = mode == "no grids" or (mode == "one frame" and i != 8)
                    probe.step(i*40, [] if hidden else partial)
                self.assertFalse(probe.moves)
                target = faces(end)
                target[1].projected = mode == "projected endpoint"
                for i in range(10, 14):
                    row, title, _ = probe.step(i*40 + (400 if mode == "gap" else 0), target)
                    if i < 13:
                        self.assertFalse(probe.moves)
                if mode == "missing centers":
                    self.assertTrue(row["recovered_pair"])
                    self.assertEqual(probe.moves, ["U", "R'"])
                    self.assertEqual(probe.model.state, end)
                    self.assertEqual(title, "Check mismatch")
                else:
                    self.assertFalse(probe.moves)
                    self.assertEqual(probe.model.state, SOLVED)

    def test_one_face_change_requests_another_side_without_confirming(self):
        probe = Probe(temporal=True)
        for i in range(6):
            probe.step(i*40, faces(SOLVED))
        partial = faces(SOLVED, one=True)
        partial[0].stickers = "RR??F?U??"
        for i in range(6, 13):
            sample, title, hint = probe.step(i*40, partial)
            if i < 9:
                self.assertNotIn("changed_face", sample)
        self.assertEqual(title, "Possible change")
        self.assertIn("green", hint)
        self.assertEqual(sample["decision"], "uncertain")
        self.assertFalse(probe.model.history)
        partial[0].stickers = "R???F?F??"
        self.assertNotIn("changed_face", probe.step(520, partial)[0])
        self.assertEqual(probe.step(560, faces(SOLVED))[1], "Grip found")

    def test_a_rotated_matching_grid_is_not_a_change(self):
        tracker = TemporalTracker(grids(START))
        for i in range(6):
            tracker.step(i*40, faces(START))
        partial = faces(START, one=True)
        cells = np.array(list(partial[0].stickers)).reshape(3, 3)
        partial[0].stickers = "".join(np.rot90(cells).ravel())
        for i in range(6, 20):
            self.assertNotIn("changed_face", tracker.step(i*40, partial))
        self.assertFalse(tracker.moves)

    def test_unexpected_second_turn_is_reported_instead_of_undo(self):
        probe = Probe(grids(START), temporal=True)
        one = moved(START, "R")
        two = moved(one, "U")
        for i, state in enumerate([START]*6 + [one]*2 + [two]*6):
            _, title, _ = probe.step(40*i, faces(state))
        self.assertEqual(probe.moves, ["R", "U"])
        self.assertEqual(probe.state, two)
        self.assertEqual(title, "Check mismatch")

    def test_ambiguous_grip_expires_even_if_the_face_remains_visible(self):
        tracker = TemporalTracker()
        for i in range(5):
            tracker.step(40*i, faces(SOLVED))
        self.assertTrue(tracker.step(200, faces(SOLVED, one=True))["continued"])
        for i in range(6, 20):
            row = tracker.step(40*i, faces(SOLVED, one=True), Flow(True, (0, 0, 1)))
        self.assertNotIn("continued", row)
        self.assertEqual(row["decision"], "uncertain")
        self.assertFalse(tracker.moves)
        self.assertEqual(tracker.step(800, faces(SOLVED))["decision"], "ready")

    def test_hidden_row_needs_repeated_direct_evidence(self):
        for hidden in (True, False):
            tracker = TemporalTracker()
            before = moved(SOLVED, "U2") if hidden else SOLVED
            after = moved(before, "D")
            for i in range(5):
                tracker.step(40*i, faces(SOLVED))
            for i in range(5, 20):
                partial = faces(before if i < 12 else after)[:2]
                for face in partial:
                    face.stickers = "???" + face.stickers[3:]
                row = tracker.step(40*i, partial)
            self.assertTrue(row["hidden"])
            self.assertFalse(tracker.moves)
            tracker.step(800, faces(after))
            self.assertFalse(tracker.moves)
            for i in range(21, 30):
                tracker.step(40*i, faces(after))
            self.assertEqual(tracker.moves, [] if hidden else ["D"])

    def test_projection_cannot_invent_a_turn_or_initialize_a_grip(self):
        tracker = TemporalTracker()
        view = faces(SOLVED)[:2]
        view[1].projected = True
        for i in range(6):
            tracker.step(i*40, view)
        self.assertFalse(tracker.locked)
        for i in range(6, 12):
            tracker.step(i*40, faces(SOLVED))
        target = faces(moved(SOLVED, "U"))[:2]
        target[1].projected = True
        for i in range(12, 22):
            tracker.step(i*40, target)
        self.assertFalse(tracker.moves)
        tracker.step(1000, [])
        for i in range(26, 32):
            tracker.step(i*40, faces(SOLVED))
        self.assertFalse(tracker.moves)

    def test_direct_change_can_finish_on_partial_views(self):
        tracker = TemporalTracker()
        for i in range(6):
            tracker.step(i*40, faces(SOLVED))
        changed = moved(SOLVED, "U")
        tracker.step(240, faces(changed))
        for i in range(7, 11):
            tracker.step(i*40, faces(changed, one=True))
        self.assertEqual(tracker.moves, ["U"])

    def test_bad_registration_never_locks(self):
        tracker = TemporalTracker()
        bad = faces(SOLVED)
        bad[0].stickers = "B"+"F"*8
        for i in range(12):
            tracker.step(i*40, bad)
        self.assertFalse(tracker.locked)


class ImageTests(unittest.TestCase):
    def test_side_colors_are_reread_and_anchor_is_never_refreshed_by_projection(self):
        memory = GridMemory()
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        frame = np.zeros((768, 432, 3), np.uint8)
        pair = faces(SOLVED)[:2]
        memory.step(0, frame, pair, palette)
        offset = np.float32([12, 5])
        current = faces(SOLVED)[:1]
        current[0].corners += offset
        for i, pt in enumerate(pair[1].project(CENTERS)+offset):
            cv2.circle(frame, tuple(np.int32(pt)), 27, COLORS["B" if i < 3 else "R"][::-1], -1)
        view = memory.step(100, frame, current, palette)
        self.assertTrue(view[1].projected)
        self.assertEqual(view[1].stickers, "BBBRRRRRR")
        self.assertEqual(len(memory.step(150, np.zeros_like(frame), current, palette)), 1)
        self.assertEqual(len(memory.step(480, frame, current, palette)), 1)

    def test_fingertip_overlap_cannot_supply_color(self):
        face = faces(SOLVED)[0]
        face.stickers = "UFFFFFFFF"
        face.votes = np.ones((9, 6))
        hand = np.zeros((21, 2))
        hand[7:9] = face.project(CENTERS)[0]
        covered = covered_cells([face], [hand])
        self.assertEqual(covered, [[0]])
        result = mask_whites([face], covered)[0]
        self.assertEqual(result.stickers, "?FFFFFFFF")
        self.assertFalse(result.votes[0].any())
        self.assertEqual(face.stickers, "UFFFFFFFF")
        self.assertTrue(face.votes[0].all())
