"""Camera-free checks of motion, orientation and recovery across turns."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install the vision dependencies first")

import cv2
import numpy as np

from cubealong.calibration import GUIDE, ORDER, Palette
from cubealong.faces import Face, read_face
from cubealong.geometry import COLORS, SOLVED, moved
from cubealong.motion import Flow, Motion, sliding_band
from cubealong.pose import CENTER, fit_pose
from cubealong.probe import Probe
from cubealong.settled import FACE_CELLS, SettledTracker
from cubealong.tracking import measured_faces
from test_scan import grids
from test_tracking import sample


def faces(state, **kwargs):
    return measured_faces(sample(0, state, **kwargs))


START = moved(moved(moved(SOLVED, "U"), "R"), "F'")


class FlowTests(unittest.TestCase):
    def test_forward_backward_points_and_timeout(self):
        random = np.random.default_rng(7)
        frame = random.integers(0, 256, (768, 432, 3), dtype=np.uint8)
        frame = cv2.GaussianBlur(frame, (5, 5), 1)
        face = Face(.9, GUIDE, "F"*9)
        later = frame.copy()
        later[264:344] = np.roll(frame[264:344], 10, axis=1)
        motion = Motion()
        self.assertIsNone(motion.step(0, frame, [face]))
        flow = motion.step(40, later, [face])
        self.assertTrue(flow.moving)
        self.assertEqual(flow.band, (0, 0, 1))
        self.assertEqual(flow.turn(FACE_CELLS["F"]), "U'")
        self.assertIsNone(motion.step(500, frame, [face]))
        self.assertIsNone(motion.step(530, np.roll(frame, 10, axis=1), []).band)
        self.assertIsNone(motion.step(560, frame, [face]))

    def test_motion_direction_depends_on_grip_and_needs_a_stationary_reference(self):
        grid = np.zeros((3, 3, 2))
        grid[:, 2, 1] = -.25
        flow = Flow(True, sliding_band(grid))
        self.assertEqual(flow.turn(FACE_CELLS["F"]), "R")
        self.assertEqual(flow.turn(FACE_CELLS["B"]), "L")
        grid[:, :2] = np.nan
        self.assertIsNone(sliding_band(grid))

    def test_motion_alone_never_casts_a_turn_vote(self):
        tracker = SettledTracker()
        for i in range(20):
            tracker.step(i*40, faces(SOLVED), Flow(True, (0, 0, 1)))
        self.assertTrue(tracker.locked)
        self.assertFalse(tracker.moves)

    def test_motion_must_agree_with_repeated_changes(self):
        for band, expected in (((0, 0, -1), ["U"]), ((0, 0, 1), []), (None, [])):
            tracker = SettledTracker()
            for i in range(5):
                tracker.step(i*40, faces(SOLVED))
            for i in range(4):
                current = faces(moved(SOLVED, "U"))[:2]
                # Two repeated changes in front, two different glimpses on the right.
                current[0].stickers = current[0].stickers[:2]+"?"+current[0].stickers[3:]
                right = current[1].stickers
                current[1].stickers = "".join(right[j] if i == j < 2 else "?"
                                              for j in range(3)) + right[3:]
                tracker.step(200+i*40, current, Flow(True, band) if i == 0 else None)
            self.assertEqual(tracker.moves, expected)


class ConfidenceTests(unittest.TestCase):
    def test_red_cast_on_a_covered_patch_does_not_vote_white(self):
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        labels = palette.classify(np.uint8([[96, 98, 136], [184, 209, 218]]))
        self.assertEqual(labels.tolist(), [len(ORDER), ORDER.index("U")])

    def test_color_competition_survives_reading(self):
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        frame = np.full((768, 432, 3), COLORS["R"][::-1], dtype=np.uint8)
        frame[:, 96:128] = COLORS["F"][::-1]
        face = read_face(frame, GUIDE, palette=palette)
        self.assertEqual(face.stickers, "R"*9)
        self.assertGreater(face.votes[0, ORDER.index("F")], .1)
        self.assertLess(face.votes[0, ORDER.index("R")], .9)
        self.assertEqual(face.votes[1, ORDER.index("R")], 1)

    def test_contested_center_cannot_flip_orientation_or_overwrite_preview(self):
        front = faces(SOLVED, one=True)[0]
        front.stickers = "FFFFBFFFF"
        front.votes = np.zeros((9, 6))
        front.votes[4, :3] = [.2, 0, .68]
        self.assertFalse(fit_pose([front], (768, 432)).colors[CENTER].any())
        self.assertEqual(front.stickers[4], "B")

    def test_only_one_doubtful_sticker_can_be_ignored_at_start(self):
        for confidence, count, expected in ((.66, 1, True), (1, 1, False), (.66, 2, False)):
            tracker = SettledTracker()
            view = faces(SOLVED)
            view[0].votes = np.zeros((9, 6))
            view[0].votes[:, 0] = 1
            view[0].votes[:count] = 0
            view[0].votes[:count, 2] = confidence
            view[0].stickers = "B"*count + "F"*(9-count)
            for i in range(6):
                tracker.step(i*40, view)
            self.assertEqual(tracker.locked, expected)
            self.assertFalse(tracker.moves)


class HistoryTests(unittest.TestCase):
    def test_hidden_row_stays_ambiguous_across_a_visible_turn(self):
        for hidden in (False, True):
            tracker = SettledTracker()
            initial = moved(SOLVED, "U2") if hidden else SOLVED
            later = moved(initial, "D")
            for i in range(20):
                if i < 5:
                    tracker.step(i*40, faces(SOLVED))
                    continue
                limited = faces(initial if i < 12 else later)[:2]
                for face in limited:
                    face.stickers = "???" + face.stickers[3:]
                sample_row = tracker.step(i*40, limited)
            self.assertTrue(sample_row["hidden"])
            self.assertEqual(sample_row["decision"], "uncertain")
            self.assertFalse(tracker.moves)
            for i in range(20, 28):
                tracker.step(i*40, faces(later))
            self.assertEqual(tracker.moves, [] if hidden else ["D"])

    def test_covered_center_uses_recent_pose_until_it_expires(self):
        tracker = SettledTracker()
        for i in range(5):
            tracker.step(i*40, faces(SOLVED))
        self.assertTrue(tracker.step(200, faces(SOLVED, one=True))["continued"])
        self.assertNotIn("continued", tracker.step(400, faces(SOLVED, one=True)))
        self.assertFalse(tracker.moves)

    def test_partial_finish_after_rotation_requires_strong_recent_evidence(self):
        for delay, expected in ((40, ["U"]), (300, [])):
            tracker = SettledTracker(grids(START))
            after = moved(START, "U")
            for i in range(8):
                tracker.step(i*40, faces(START if i < 5 else after))
            self.assertFalse(tracker.moves)
            tracker.step(280+delay, faces(after, one=True))
            self.assertEqual(tracker.moves, expected)

    def test_second_turn_recovers_short_first_and_reports_wrong_undo(self):
        probe = Probe(grids(START))
        one = moved(START, "R")
        two = moved(one, "U")
        for i, state in enumerate([START]*5 + [one]*2 + [two]*4):
            row, title, _ = probe.step(i*40, faces(state))
            if i < 10:
                self.assertEqual(probe.moves, [])
        self.assertTrue(row["recovered_pair"])
        self.assertEqual(probe.moves, ["R", "U"])
        self.assertEqual(probe.state, two)
        self.assertEqual(title, "Check mismatch")

    def test_do_not_invent_intermediate_turn_after_a_gap(self):
        one = moved(START, "R")
        two = moved(one, "U")
        for glimpse in ([], [one], [one, one, None, None, None, None, None, None, None]):
            tracker = SettledTracker(grids(START))
            for i, state in enumerate([START]*5 + glimpse + [two]*10):
                tracker.step(i*40, faces(state) if state else [])
            self.assertFalse(tracker.moves)
