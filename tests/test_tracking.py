"""Camera-only tracking checks independent of external video and weights."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2")):
    raise unittest.SkipTest("Install the vision dependencies for tracking tests")

import cv2
import numpy as np

from cubealong.batch import evaluate, recording_start
from cubealong.geometry import moved, SOLVED
from cubealong.pose import CORNERS, camera_matrix
from cubealong.tracking import Confirmations, decode, initial_state, MoveBeam, PERMUTATIONS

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


class DecisionTests(unittest.TestCase):
    def test_wrong_turn_undo_and_prefix_invariance(self):
        rows = [sample(i, SOLVED) for i in range(4)]
        rows += [sample(i, moved(SOLVED, "R'")) for i in range(4, 14)]
        rows += [sample(i, SOLVED) for i in range(14, 24)]
        prefix = decode(HEADER, rows[:14], [])
        result = decode(HEADER, rows, [])
        self.assertEqual([e["move"] for e in result["confirmed"]], ["R'", "R"])
        self.assertEqual(result["confirmed"][:1], prefix["confirmed"])
        self.assertEqual(result["timeline"][:14], prefix["timeline"])
        self.assertLess(result["confirmed"][0]["confirmed_at"], 14)
        self.assertGreater(result["confirmed"][0]["confirmed_at"], 4)

    def test_scan_and_recorded_scramble_start(self):
        solved = {f: f*9 for f in "URFDLB"}
        data = dict(initial_state=dict(recording_start_facelets="".join(solved.values())),
                    scramble=dict(moves=["F"]))
        self.assertEqual(recording_start(data), (None, solved))
        rows = [sample(i, SOLVED) for i in range(4)]
        result = decode(HEADER, rows, None, solved)
        self.assertEqual(result["timeline"], decode(HEADER, rows, [])["timeline"])
        log = dict(start_state_source="solved_on_camera_attested", moves=[])
        self.assertEqual(evaluate(result, log)["confirmed"]["count"], 0)
        with self.assertRaisesRegex(ValueError, "starting state"):
            evaluate(result, dict(scramble="F", moves=[]))

    def test_cover_turn_and_recovery(self):
        rows = [sample(i, SOLVED) for i in range(5)]
        rows.extend(dict(frame=i, faces=[]) for i in range(5, 16))
        rows += [sample(i, moved(SOLVED, "L"), one=True) for i in range(16, 20)]
        rows += [sample(i, moved(SOLVED, "L")) for i in range(20, 30)]
        result = decode(HEADER, rows, [])
        for entry in result["timeline"][5:20]:
            self.assertEqual(entry["decision"], "uncertain")
            self.assertEqual(entry["confirmed_count"], 0)
        self.assertEqual([e["move"] for e in result["confirmed"]], ["L"])
        self.assertGreater(result["confirmed"][0]["confirmed_at"], 20)
        self.assertEqual(result["timeline"][-1]["decision"], "ready")

    def test_near_tie_then_revision(self):
        # Multi-face readings in the fast clip favored a phantom U2 by
        # under three points for several frames. Later the no-op won.
        gate = Confirmations(120)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((164, "U2"),), ()]
        for i in range(208, 244, 4):
            beam.costs = [0, 2.3]
            status = gate.update(beam, dict(frame=i, status="tracked", visible=16))
            self.assertIn(status, ("uncertain", "provisional"))
        beam.paths.reverse()
        gate.update(beam, dict(frame=244, status="tracked", visible=20))
        self.assertEqual(gate.events, [])

    def test_conflict_latches_rescan_without_rewriting(self):
        gate = Confirmations(25)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((1, "F"),)]
        for i in range(1, 5):
            gate.update(beam, dict(frame=i, status="tracked", visible=12))
        committed = gate.events.copy()
        self.assertEqual(len(committed), 1)
        for path in [(), ((1, "F"), (5, "R"))]:
            beam.paths = [path]
            self.assertEqual(gate.update(beam, dict(frame=6, status="tracked", visible=12)),
                             "rescan")
            self.assertEqual(gate.events, committed)

    def test_decision_clock_separate_from_onset(self):
        log = dict(clip=dict(frame_count=30, sha256="test"), moves=[dict(frame=4, move="R")])
        result = dict(source=HEADER, revisions=0, timeline=[], turns=[dict(frame=5, move="R")],
                      confirmed=[dict(frame=5, move="R", confirmed_at=16)])
        score = evaluate(result, log)
        self.assertEqual(score["median_offset_ms"], 33.3)
        self.assertEqual(score["confirmed"]["median_ms"], 400)

    def test_late_backlog_requires_scan(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((1, "R"), (2, "F"))]
        gate.update(beam, dict(frame=1, status="lost"))
        for frame in (47, 48, 49):
            status = gate.update(beam, dict(frame=frame, status="tracked", visible=15))
            self.assertEqual(status, "rescan")
        self.assertEqual(gate.events, [])

    def test_grip_jump_defers_action(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((1, "U"),)]
        gate.update(beam, dict(frame=1, status="uncertain", grip_jump=True, conflicts=7))
        for i in range(2, 10):
            self.assertEqual(gate.update(beam, dict(frame=i, status="tracked", visible=16)),
                             "uncertain")
        self.assertFalse(gate.events)
        self.assertEqual(gate.update(beam, dict(frame=10, status="tracked", visible=16)), "ready")
        self.assertEqual(gate.events[0]["confirmed_at"], 10)

    def test_intermediate_error_cannot_hide_behind_correct_endpoint(self):
        result = dict(source=HEADER, revisions=0, timeline=[], scramble=[], turns=[],
                      confirmed=[dict(move="R", frame=2, confirmed_at=5),
                                 dict(move="R'", frame=8, confirmed_at=11)])
        score = evaluate(result, dict(scramble="", moves=[]))["confirmed"]
        self.assertEqual(score["reduced_edits"], 0)
        self.assertIn(5, score["unmatched_decision_frames"])

    def test_sparse_views_do_not_confirm(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((1, "L'"),)]
        for frame in range(1, 10):
            gate.update(beam, dict(frame=frame, status="tracked", visible=9))
        self.assertEqual(gate.events, [])

    def test_same_face_effect_is_grouped_only_within_one_decision(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((1, "R"), (2, "R"), (4, "B"), (5, "B'"))]
        for frame in range(6, 10):
            gate.update(beam, dict(frame=frame, status="tracked", visible=12))
        self.assertEqual(gate.events, [dict(frame=1, move="R2", confirmed_at=8)])

    def test_recent_clear_view_allows_bounded_recovery(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((0, "R"),), ()]
        beam.costs = [0, 1]
        for frame in range(46):
            gate.update(beam, dict(frame=frame, status="tracked", visible=12))
        self.assertFalse(gate.events)
        beam.costs = [0, 7]
        for frame in (46, 47):
            status = gate.update(beam, dict(frame=frame, status="tracked", visible=12))
        self.assertEqual(status, "ready")
        self.assertEqual(gate.events, [dict(frame=0, move="R", confirmed_at=47)])

    def test_close_alternatives_cannot_extend_recovery_indefinitely(self):
        gate = Confirmations(30)
        beam = MoveBeam(initial_state([]))
        beam.paths = [((0, "R"),), ()]
        beam.costs = [0, 1]
        for frame in range(92):
            status = gate.update(beam, dict(frame=frame, status="tracked", visible=12))
        self.assertEqual(status, "rescan")
        self.assertFalse(gate.events)

    def test_recent_sparse_or_conflicting_views_cannot_extend_recovery(self):
        for status, visible in (("tracked", 8), ("uncertain", 17)):
            gate = Confirmations(30)
            beam = MoveBeam(initial_state([]))
            beam.paths = [((0, "R"),)]
            for frame in range(47):
                decision = gate.update(beam, dict(frame=frame, status=status, visible=visible))
            self.assertEqual(decision, "rescan")
            self.assertFalse(gate.events)
