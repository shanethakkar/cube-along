"""Camera-only tracking checks independent of external video and weights."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2")):
    raise unittest.SkipTest("Install the vision dependencies for tracking tests")

import cv2
import numpy as np

from cubealong.batch import evaluate
from cubealong.geometry import moved, SOLVED
from cubealong.pose import CORNERS, camera_matrix
from cubealong.tracking import decode, initial_state, MoveBeam, PERMUTATIONS

HEADER = dict(fps=30, frames=30, stride=1, sha256="test")
RIGHT = np.array([[1.5, 1.5, 1.5], [1.5, 1.5, -1.5],
                  [1.5, -1.5, -1.5], [1.5, -1.5, 1.5]])
TOP = np.array([[-1.5, 1.5, -1.5], [1.5, 1.5, -1.5],
                [1.5, 1.5, 1.5], [-1.5, 1.5, 1.5]])


def sample(index, state, yaw=-.55, pitch=.45, roll=0, one=False):
    rot = np.diag([1., -1., -1.]) @ cv2.Rodrigues(np.array([pitch, yaw, roll]))[0]
    trans = np.array([0., 0., 10.])
    faces = []
    for corners in ([CORNERS] if one else [CORNERS, RIGHT, TOP]):
        xy = cv2.projectPoints(corners, rot, trans, camera_matrix((768, 432)), None)[0][:, 0]
        origin = corners.mean(axis=0)
        u, v = (corners[[1, 3]] - corners[0])/3
        colors = "".join(state[tuple(origin+x*u+y*v)] for y in (-1, 0, 1) for x in (-1, 0, 1))
        faces.append(dict(confidence=1, corners=xy, stickers=colors))
    return dict(frame=index, faces=faces)


class TrackingTests(unittest.TestCase):
    def test_regrip_cover_recovery_and_wrong_turn(self):
        rows = [sample(i, SOLVED, roll=i*.065) for i in range(10)]
        rows += [dict(frame=i, faces=[]) for i in range(10, 20)]
        # After a gap a face alone cannot tell us which way up it is.
        rows.append(sample(20, SOLVED, one=True))
        rows += [sample(i, SOLVED) for i in range(21, 24)]
        # Actual inverse turn, then undo. No prompt is passed to the decoder.
        rows += [sample(i, moved(SOLVED, "R'")) for i in range(24, 27)]
        rows += [sample(i, SOLVED) for i in range(27, 30)]
        result = decode(HEADER, rows, [])
        self.assertEqual([e["move"] for e in result["turns"]], ["R'", "R"])
        self.assertEqual(result["timeline"][20]["status"], "lost")
        self.assertEqual(result["timeline"][21]["status"], "tracked")
        self.assertNotEqual(result["timeline"][0]["rotation"], result["timeline"][8]["rotation"])

    def test_one_uniform_face_cannot_establish_grip_or_turn(self):
        rows = [sample(i, SOLVED, one=True) for i in range(10)]
        result = decode(HEADER, rows, [])
        self.assertEqual(result["turns"], [])
        self.assertTrue(all(t["status"] == "lost" for t in result["timeline"]))

    def test_grip_can_change_which_face_is_largest(self):
        rows = [sample(i, SOLVED) for i in range(6)]
        for row in rows[2:]:
            row["faces"].reverse()
        result = decode(HEADER, rows, [])
        self.assertEqual(result["turns"], [])
        np.testing.assert_allclose(result["timeline"][0]["rotation"],
                                   result["timeline"][3]["rotation"], atol=.0001)

    def test_shadowed_orange_center_does_not_flip_grip(self):
        rows = [sample(i, SOLVED) for i in range(6)]
        # In the established grip, one warm center is misread for several frames.
        for row in rows[1:]:
            row["faces"][1]["stickers"] = "RRRRLRRRR"
        result = decode(HEADER, rows, [])
        self.assertEqual(result["turns"], [])
        self.assertEqual(result["timeline"][-1]["visible"], 26)
        np.testing.assert_allclose(result["timeline"][0]["rotation"],
                                   result["timeline"][-1]["rotation"], atol=.0001)

    def test_sustained_ambiguity(self):
        start = initial_state([])
        beam = MoveBeam(start)
        # Only one uniform face is visible before and after the hidden action.
        colors = np.where(start == 4, 4, 0)
        for i in range(20):
            beam.update(i, colors)
        self.assertEqual(beam.paths[0], ())
        self.assertEqual(beam.states[0].tolist(), start.tolist())

    def test_long_gap_and_whole_cube_rotation(self):
        # Switch to a different physical front after the camera is blocked.
        before = moved(moved(SOLVED, "U"), "R")
        rows = [sample(i, before) for i in range(3)]
        rows.extend(dict(frame=i, faces=[]) for i in range(3, 14))
        after = moved(before, "y")
        rows.extend(sample(i, after) for i in range(14, 19))
        result = decode(HEADER, rows, ["U", "R"])
        self.assertEqual(result["turns"], [])
        a, b = result["timeline"][0], result["timeline"][-1]
        self.assertEqual(b["status"], "tracked")
        relative = np.array(a["rotation"]).T @ np.array(b["rotation"])
        self.assertAlmostEqual(np.trace(relative), 1, places=4)

    def test_single_glitch_does_not_commit(self):
        start = initial_state([])
        beam = MoveBeam(start)
        for i in range(8):
            beam.update(i, start[PERMUTATIONS[1]] if i == 3 else start)
        self.assertEqual(beam.paths[0], ())

    def test_score_misses_and_duplicate(self):
        log = dict(clip=dict(frame_count=30, sha256="test"),
                   moves=[dict(frame=5, move="F"), dict(frame=16, move="L")])
        pred = dict(source=HEADER, revisions=0, timeline=[],
                    turns=[dict(frame=6, move="F"), dict(frame=7, move="F")])
        report = evaluate(pred, log)
        self.assertEqual(report["matches"], 1)
        self.assertEqual(report["missed_indices"], [1])
        self.assertEqual(len(report["extra"]), 1)
        log["clip"]["sha256"] = "other"
        with self.assertRaises(ValueError):
            evaluate(pred, log)
