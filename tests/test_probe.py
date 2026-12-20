"""Camera-free checks of the interactive probe and offline comparison."""

import importlib.util
import os
import unittest
from unittest.mock import Mock, patch

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install requirements-vision.txt for the preview")

import numpy as np

from cubealong.compare import compare, offline_moves
from cubealong.geometry import SOLVED, moved
from cubealong.probe import Probe, Window, center_view, preview, turn_label, visibility
from cubealong.tracking import measured_faces
from test_tracking import HEADER, sample


class ProbeTests(unittest.TestCase):
    def test_wrong_face_is_reported_instead_of_assuming_an_undo(self):
        self.assertEqual(turn_label("L"), "Orange center · clockwise")
        self.assertEqual(turn_label("R'"), "Red center · counterclockwise")
        probe = Probe()
        left = moved(SOLVED, "L")
        for i, state in enumerate((SOLVED, left, moved(left, "R'"))):
            faces = measured_faces(sample(0, state))
            for j in range(10):
                _, title, _ = probe.step((i*10+j)*40, faces)
        self.assertEqual(probe.moves, ["L", "R'"])
        self.assertEqual(title, "Check mismatch")
        self.assertNotEqual(probe.state, SOLVED)

    def test_cropped_webcam_pose_can_recover_a_second_face(self):
        from cubealong.pose import fit_pose
        # Synthetic front and right faces with noisy corner estimates.
        faces = measured_faces(sample(0, SOLVED))[:2]
        faces[0].corners[:] = [[101, 341], [240, 340], [254, 516], [96, 478]]
        faces[1].corners[:] = [[238, 364], [319, 286], [322, 422], [252, 512]]
        self.assertEqual(len(fit_pose(faces, (768, 432)).faces), 1)
        reading, _, _ = Probe().step(0, faces)
        self.assertEqual(reading["faces"], 2)
        self.assertEqual(reading["view"], "Clear view")

    def test_single_face_cannot_build_a_pending_turn_or_trigger_rescan(self):
        probe = Probe()
        solved = measured_faces(sample(0, SOLVED))
        for i in range(10):
            probe.step(i*40, solved)
        self.assertTrue(probe.locked)
        one = measured_faces(sample(0, moved(SOLVED, "R"), one=True))
        for i in range(10, 90):
            reading, title, _ = probe.step(i*40, one)
            self.assertEqual(reading["decision"], "uncertain")
            self.assertEqual(reading["pending"], [])
        self.assertEqual(title, "Uncertain")
        for i in range(90, 96):
            _, title, _ = probe.step(i*40, solved)
        self.assertEqual(title, "Grip found")
        self.assertEqual(probe.moves, [])

    def test_visibility_diagnostics_keep_missing_and_conflicting_views_separate(self):
        probe = Probe()
        for i, faces in enumerate(([], measured_faces(sample(1, SOLVED, one=True)),
                                   measured_faces(sample(2, SOLVED)))):
            probe.step(i*40, faces)
        self.assertEqual(probe.views, {"No readable grid": 1, "Only one face fits": 1, "Clear view": 1})
        self.assertEqual(probe.grids, {0: 1, 1: 1, 3: 1})
        self.assertEqual(visibility(dict(faces=0), 2), "Grid geometry unclear")
        self.assertEqual(visibility(dict(faces=2, status="lost"), 2), "Grip unclear")
        view = dict(faces=2, status="uncertain", conflicts=2, visible=12)
        self.assertEqual(visibility(view, 2), "Colors disagree")
        self.assertEqual(visibility(dict(view, conflicts=0, visible=9), 2), "Too few stickers")

    def test_grip_inverse_undo_and_cover(self):
        probe = Probe()
        solved = measured_faces(sample(0, SOLVED))
        inverse = measured_faces(sample(0, moved(SOLVED, "R'")))
        for i in range(8):
            probe.step(i*40, measured_faces(sample(0, SOLVED, one=True)))
        self.assertFalse(probe.locked)
        for i in range(8, 15):
            probe.step(i*40, solved)
        self.assertTrue(probe.locked)
        for i in range(15, 23):
            probe.step(i*40, inverse)
        self.assertEqual(probe.moves, ["R'"])
        for i in range(23, 31):
            probe.step(i*40, solved)
        self.assertEqual(probe.moves, ["R'", "R"])
        self.assertEqual(probe.state, SOLVED)
        for i in range(31, 44):
            _, title, _ = probe.step(i*40, [])
            self.assertEqual(title, "View lost")
        for i in range(44, 50):
            _, title, _ = probe.step(i*40, solved)
        self.assertEqual(title, "View recovered")
        self.assertEqual(probe.moves, ["R'", "R"])

    def test_landscape_center_is_not_flipped(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[:, :640, 0] = 255
        image[:, 640:, 2] = 255
        cropped = center_view(image)
        self.assertEqual(cropped.shape, (768, 432, 3))
        view = preview(cropped, [])
        self.assertEqual(view.getpixel((25, 100)), (0, 0, 255))
        self.assertEqual(view.getpixel((300, 100)), (255, 0, 0))

    @unittest.skipUnless(os.environ.get("DISPLAY") and importlib.util.find_spec("tkinter"),
                         "Tk display unavailable")
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_camera_opens_only_on_click_and_releases(self, capture):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera = capture.return_value
        camera.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        window = Window(root, Mock(return_value=measured_faces(sample(0, SOLVED))), 0)
        capture.assert_not_called()
        window.toggle()
        capture.assert_called_once_with(0)
        self.assertIsNotNone(window.photo)
        window.toggle()
        camera.release.assert_called_once()
        self.assertIsNone(window.timer)
        self.assertIsNone(window.photo)
        camera.read.return_value = (False, None)
        window.toggle()
        self.assertEqual(camera.release.call_count, 2)
        self.assertIsNone(window.capture)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.ours = dict(source=HEADER, turns=[], timeline=[], revisions=0, scramble=["U2"])
        self.core = dict(schema="cubed-core/decode-result", schema_version=1,
                         inputs=[dict(id="video", sha256="test")], profile="local_camera_v1",
                         status="completed", moves=["U2"])
        self.log = dict(scramble="U2", moves=[dict(move="U", t_ms=0), dict(move="U", t_ms=120),
                                            dict(move="D", t_ms=1100)])

    def test_same_cutoff_and_half_turn_grouping(self):
        report = compare(self.ours, self.core, self.log)
        self.assertEqual(report["cubealong"]["reference"], 2)
        self.assertEqual(report["cubed_core"]["sequence_edits"], 2)
        self.assertEqual(report["cubed_core"]["reduced_edits"], 0)

    def test_abstention_has_no_score(self):
        self.core.update(status="abstained", moves=[])
        report = compare(self.ours, self.core, self.log)
        self.assertEqual(report["cubed_core"], dict(status="abstained"))
        self.assertEqual(offline_moves(self.ours, self.core)["source"], "cubealong")
        for moves in (["R"], "U", None):
            with self.assertRaises(ValueError):
                offline_moves(self.ours, dict(self.core, moves=moves))

    def test_offline_selection_does_not_rewrite_decisions(self):
        self.ours["confirmed"] = []
        selected = offline_moves(self.ours, self.core)
        self.assertEqual(selected["source"], "cubed_core")
        self.assertEqual(selected["moves"], ["U2"])
        self.assertEqual(self.ours["confirmed"], [])
        self.assertNotIn("confirmed", selected)
        self.ours["turns"] = [dict(move="U"), dict(move="U")]
        self.assertEqual(offline_moves(self.ours, self.core)["source"], "cubealong")
        with self.assertRaises(ValueError):
            offline_moves(self.ours, dict(self.core, moves=["L"]))

    def test_wrong_recording_or_evaluation_profile(self):
        with self.assertRaises(ValueError):
            compare(self.ours, dict(self.core, inputs=[]), self.log)
        with self.assertRaises(ValueError):
            compare(self.ours, dict(self.core, profile="canonical_eval_reference"), self.log)


class AlignmentTests(unittest.TestCase):
    def test_retry_only_used_when_more_samples_are_supported(self):
        from cubealong.alignment import retry
        from cubealong.tracking import decode
        rows = [sample(i, SOLVED) for i in range(10)]
        baseline = decode(HEADER, rows, [])
        scores = [0.1] * 3 + [0.8] * 7
        result = retry(baseline, rows, scores)
        self.assertFalse(result["alignment_retry"]["selected"])
        self.assertNotIn("confirmed", result)
        self.assertIn("confirmed", baseline)
        # Simulate a first pass with only four well-supported observations.
        for item in baseline["timeline"][:6]:
            item["status"] = "uncertain"
        result = retry(baseline, rows, scores)
        self.assertTrue(result["alignment_retry"]["selected"])
        self.assertEqual(result["alignment_retry"]["filtered_support"], 7)
        self.assertEqual(result["timeline"][1]["status"], "skipped")
        self.assertNotIn("decision", result["timeline"][-1])
        self.assertTrue(all(row["faces"] for row in rows))

    def test_mismatched_alignment_scores(self):
        from cubealong.alignment import retry
        for scores in ([], [float("nan")], [1.1]):
            with self.assertRaises(ValueError):
                retry({}, [dict(frame=0, faces=[])], scores)
