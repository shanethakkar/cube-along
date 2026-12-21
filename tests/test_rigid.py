"""Measured edges can guide the preview without confirming a turn."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import numpy as np

from check_latency import layout, recorded, score
from cubealong.geometry import SOLVED, moved
from cubealong.live import LiveRecovery
from cubealong.preview import LayoutPreview, PreviewTracker
from cubealong.rigid import outlines
from cubealong.tracking import initial_state
from test_intelligence import faces

START = initial_state([])
RIGHT = np.eye(12)[0]


def pair():
    grids = faces(moved(moved(SOLVED, "F"), "D"))[:2]
    grids[1].stickers = grids[1].stickers[:2]+"?"*7
    return grids


class RigidTests(unittest.TestCase):
    def test_two_turn_preview_with_wrong_motion_prior_and_missing_center(self):
        tracker = PreviewTracker(START)
        tracker.observe(0, faces(SOLVED)[:2], 0., RIGHT)
        for ms in (40, 80, 120):
            _, fits, views, _, update = tracker.observe(ms, pair(), .9, RIGHT)
            self.assertEqual(len(fits), 4)
            self.assertEqual(np.count_nonzero(views[0]), 11)
            self.assertIsNone(update)
            np.testing.assert_array_equal(tracker.search.anchor, START)
            if ms < 120:
                np.testing.assert_array_equal(tracker.preview.state, START)
        self.assertEqual(tracker.preview.reason, "joint")
        np.testing.assert_array_equal(tracker.preview.state, initial_state(["F", "D"]))

    def test_missing_or_expired_reference_keeps_roll_unresolved(self):
        for prior in (False, True):
            tracker = PreviewTracker(START)
            if prior:
                tracker.observe(0, faces(SOLVED)[:2], 0., RIGHT)
            for ms in (700, 740, 780):
                tracker.observe(ms, pair(), .9, RIGHT)
                self.assertIsNone(tracker.body.index)
                np.testing.assert_array_equal(tracker.preview.state, START)

    def test_unreadable_neighbor_only_supplies_geometry(self):
        grids = faces(SOLVED)[:2]
        boxes = outlines([(1., f.corners) for f in grids]+[(1., []), (.2, grids[0].corners)])
        self.assertEqual(len(boxes), 2)
        tracker = PreviewTracker(START)
        tracker.observe(0, grids, 0., RIGHT)
        _, fits, views, _, _ = tracker.observe(40, grids[:1], 0., RIGHT, boxes)
        self.assertEqual(tracker.body.source, "outlines")
        self.assertIsNone(tracker.body.index)
        self.assertEqual(len(fits), 4)
        self.assertEqual(np.count_nonzero(views[0]), 9)
        self.assertEqual(np.count_nonzero(tracker.body.pose.colors), 1)
        self.assertTrue(all(f.stickers == "?"*9 for f in boxes))

    def test_roll_with_sparse_stickers_requires_same_recent_measured_face(self):
        frame = np.zeros((768, 432, 3), np.uint8)
        live = LiveRecovery(lambda times, crops: (0., RIGHT))
        live.step(0, frame, faces(SOLVED))
        face = faces(SOLVED)[0]
        face.stickers = "FF??F????"
        face.projected = True
        self.assertEqual(live.step(150, frame, [face])["grip_source"], "held")
        face.projected = False
        self.assertEqual(live.step(240, frame, [face])["grip_source"], "edges")
        self.assertEqual(live.step(540, frame, [face])["grip_source"], "held")

    def test_persistent_single_misread_and_supported_undo(self):
        preview = LayoutPreview(START)
        turned = initial_state(["U"])
        changed = np.flatnonzero(turned != START)
        sparse = turned.copy()
        sparse[changed[1:]] = 0
        for ms in (0, 40, 80, 120):
            preview.step(ms, turned, 6, sparse[None], None, anchor=START)
        np.testing.assert_array_equal(preview.state, START)
        preview.step(160, turned, 6, turned[None], None, nearby=turned, anchor=START)
        for ms in (200, 240, 280):
            reason = preview.step(ms, START, 2.4, START[None], None, anchor=START)
        self.assertEqual(reason, "return")
        np.testing.assert_array_equal(preview.state, START)

    def test_motion_veto_reversal_and_stale_pose(self):
        live = LiveRecovery(None)
        live.motion.support = {1, 2, 3}
        live.motion.started = live.view.seen = 0
        live.motion.active = 0
        twist = ("R", .21)
        self.assertEqual(live.preview_motion(0, "checking", twist, None), twist)
        self.assertIsNone(live.preview_motion(40, "checking", None, None))
        self.assertIsNone(live.preview_motion(80, "consistent", twist, None))
        self.assertIsNone(live.preview_motion(120, "checking", twist, None))
        self.assertIsNone(live.preview_motion(220, "partial", twist, None))


class TimingTests(unittest.TestCase):
    def test_do_not_credit_guesses_muted_or_wrong_direction(self):
        goal = dict(start_ms=40, end_ms=240, layout=["R"], move="R")
        rows = []
        for i, turn in enumerate(("R", "R", "R'", "R", None), 1):
            display = dict(experimental=layout(["R"]), muted=i == 1, guesses=i == 2,
                           experimental_layer=dict(move=turn) if turn else None)
            rows.append(dict(ms=40*i, comparison=dict(display=display)))
        trace = list(recorded(rows, "experimental"))
        result = score(trace, goal)
        self.assertEqual(result["wrong_twist_frames"], 1)
        self.assertEqual(result["unavailable_frames"], 2)
        self.assertEqual(result["first_frame"], 4)
        self.assertEqual(result["first_ms"], 120)
        self.assertEqual(result["layout_ms"], 160)
        self.assertIsNone(score(trace, dict(goal, end_ms=200))["layout_ms"])
