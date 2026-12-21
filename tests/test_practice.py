"""Camera-free checks for calibration, prompted trials and independent labels."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL", "tkinter")):
    raise unittest.SkipTest("Install the webcam dependencies first")

import cv2
import numpy as np

from cubealong.baseline import Scores, evaluate, events
from cubealong.calibration import ORDER, Palette
from cubealong.geometry import COLORS, SOLVED, moved
from cubealong.practice import CUES, PracticeWindow, check_view, crop, next_split
from cubealong.review_practice import Review, label
from test_intelligence import faces
from test_tracking import sample


class PracticeTests(unittest.TestCase):
    def test_native_crop_and_small_camera(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[156, 744] = [1, 2, 3]
        self.assertEqual(crop(image)[0, 0].tolist(), [1, 2, 3])
        self.assertEqual(crop(image[:720]).shape, (768, 432, 3))

    def test_quality_requires_real_neighbors_light_size_and_position(self):
        image = np.full((768, 432, 3), 165, np.uint8)
        grids = faces(SOLVED)
        self.assertEqual(check_view(image, grids), "")
        self.assertIn("dim", check_view(image*0, grids))
        self.assertIn("adjacent", check_view(image, grids[:1]))
        grids[1].projected = True
        self.assertIn("adjacent", check_view(image, grids[:2]))
        grids[1].projected = False
        grids[1].stickers = "B"*9
        self.assertIn("adjacent", check_view(image, grids[:2]))
        for face in grids:
            face.corners[:] = (face.corners - [216, 384])*.25 + [216, 384]
        self.assertIn("closer", check_view(image, grids))
        grids[0].corners += [0, 300]
        self.assertIn("inside", check_view(image, grids))

    def test_replay_ignores_request_and_prior_guess(self):
        rows = [dict(sample(i, SOLVED if i < 9 else moved(SOLVED, "F")),
                     ms=40*i, phase=int(i >= 9), flow=None, estimates=["R"]) for i in range(25)]
        for source in ("state", "settled"):
            self.assertEqual(list(events(rows, source).values()), [["F"]])
            scores = Scores()
            scores.session(rows, [{}, {"requested": "R"}],
                           {"0": {"action": "hold"}, "1": dict(action="F", onset=9, settled=10)}, source)
            self.assertEqual(scores.report()["wrong_turn_exact"], 1)
            self.assertEqual(scores.report()["requested_instead"], 0)
        blank = [dict(r, faces=[]) for r in rows]
        self.assertFalse(events(blank, "state"))

    def test_exact_direction_false_turns_missing_labels_latency_and_held_pose(self):
        rows = []
        moves = []
        for i in range(30):
            moves += {1: ["B"], 4: ["R"], 8: ["F"], 11: ["R"], 15: ["U2"],
                      19: ["R", "R"]}.get(i, [])
            rotation = cv2.Rodrigues(np.array([0., 0., np.radians(i)]))[0]
            rows.append(dict(ms=i*40, frame=i, phase=i//3, estimates=moves.copy(),
                             practice=dict(processing_ms=10, fresh=i != 2, rotation=rotation)))
        for i in (0, 1):
            rows[i]["faces"] = sample(i, SOLVED)["faces"]
            for face in rows[i]["faces"]:
                face["corners"] += [10*i, 0]
        labels = {"0": dict(action="hold"), "1": dict(action="regrip"), "8": dict(action="unclear")}
        for j, action in enumerate(["F", "R'", "L", "U2", "R2", "F'"], 2):
            labels[str(j)] = dict(action=action, onset=3*j+1, settled=3*j+1)
        scores = Scores()
        scores.session(rows, [dict(requested="R")]*10, labels)
        r = scores.report()
        self.assertEqual((r["exact"], r["incorrect"], r["missed"]), (1, 3, 2))
        self.assertEqual((r["false_on_hold"], r["false_on_regrip"]), (1, 1))
        self.assertEqual((r["unclear"], r["unreviewed"]), (1, 1))
        self.assertEqual((r["commit_minus_settled_ms_p50"], r["live_fps"]), (40, 25))
        self.assertEqual((r["live_hold_grid_pairs"], r["live_hold_grid_px_p95"]), (3, 0))
        self.assertEqual((r["live_hold_degrees_per_frame_p95"], r["live_hold_pairs"]), (1, 1))

    def test_labels_and_holdout_are_separate(self):
        with self.assertRaises(ValueError):
            label("F", [(1, 50)], 1, 2)
        with self.assertRaises(ValueError):
            label("F", [(1, 50)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                folder = root/next_split(root)/str(i)
                folder.mkdir(parents=True)
                (folder/"complete.json").write_text("{}")
            self.assertTrue((root/"holdout"/"4").exists())
            self.assertEqual(next_split(root), "development")
            with tempfile.TemporaryDirectory() as dev:
                (Path(dev)/"holdout").symlink_to(root/"holdout")
                self.assertEqual(evaluate(Path(dev))["sessions"], 0)
                self.assertIsNone(evaluate(Path(dev))["exact_pct"])

    @unittest.skipUnless(os.environ.get("DISPLAY") and shutil.which("ffmpeg"), "Needs Tk and FFmpeg")
    def test_full_script_record_review_and_stop_with_simulated_camera(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        reader = Mock()
        grids = faces(SOLVED)
        reader.detect.return_value = [(.98, f.corners) for f in grids]
        image = np.zeros((768, 432, 3), np.uint8)
        for f in grids:
            cv2.fillConvexPoly(image, f.corners.astype(int), COLORS[f.stickers[4]][::-1])
        with tempfile.TemporaryDirectory() as tmp, patch("cubealong.practice.ROOT", Path(tmp)):
            with patch("cubealong.probe.cv2.VideoCapture") as camera:
                window = PracticeWindow(root, reader, 0)
                camera.assert_not_called()
                cap = camera.return_value
                cap.read.return_value = True, image
                window.toggle()
                root.after_cancel(window.timer)
                cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                window.scan.palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER}, solved=True)
                window.accept()

                def step(ms):
                    window.elapsed = lambda: ms
                    window.tick()
                    if window.timer:
                        root.after_cancel(window.timer)

                step(1)
                window.record.invoke()
                step(101)
                window.record.invoke()
                self.assertIsNone(window.armed_at)
                window.record.invoke()
                for ms in range(201, 2101, 100):
                    step(ms)
                self.assertIsNone(window.recording)
                step(2101)
                self.assertIsNotNone(window.recording)
                ms = 2101
                for i, cue in enumerate(CUES):
                    for j in range(int(i == 0), 4):
                        step(ms+40*j)
                    self.assertEqual(window.phase, i)
                    ms += cue.seconds*1000
                step(ms)
                cap.release.assert_called_once()
                self.assertIsNone(window.capture)
            self.assertEqual(evaluate(Path(tmp))["unreviewed"], len(CUES))
            review = Review(root, window.folder)
            self.assertEqual(review.labels, {})
            review.mark("onset")
            review.shift(1)
            review.mark("settled")
            review.save("F")
            self.assertEqual(review.index, 1)
            review.save("hold")
            result = evaluate(Path(tmp))
            self.assertEqual(result["missed"], 1)
            self.assertEqual(result["hold"], 1)
            self.assertEqual(result["unreviewed"], len(CUES)-2)
            self.assertFalse(json.loads((window.folder/"labels.json").read_text())["1"].get("requested"))
