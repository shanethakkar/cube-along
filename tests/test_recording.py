"""Exercise the local recorder with synthetic frames and mocked camera access."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from cubealong.recording import Recording


class RecordingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg") and
                         importlib.util.find_spec("numpy"), "Requires FFmpeg, ffprobe and NumPy")
    def test_silent_crop_with_ordered_camera_estimates(self):
        import numpy as np
        frame = np.zeros((768, 432, 3), np.uint8)
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for _ in range(2):
                recorder = Recording(Path(root))
                for ms in (100, 150, 230):
                    recorder.write(frame, ms, dict(view="Clear view", decision="ready"),
                                   ["R"] if ms > 200 else [], phase=3)
                video = recorder.close()
                self.assertNotIn(video, paths)
                paths.append(video)
                streams = subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames",
                    "-of", "json", str(video)])
                self.assertEqual(json.loads(streams)["streams"], [
                    dict(codec_type="video", width=432, height=768, nb_frames="3")])
                log = (video.parent/"frames.jsonl").read_text().splitlines()
                rows = [json.loads(line) for line in log]
                self.assertEqual([r["ms"] for r in rows], [0, 50, 130])
                self.assertEqual([r["estimates"] for r in rows], [[], [], ["R"]])
                self.assertEqual(rows[-1]["phase"], 3)
                self.assertTrue(all(row["sync"] == "index" for row in rows))
                self.assertNotIn("faces", rows[-1])

    @unittest.skipUnless(shutil.which("ffmpeg") and all(importlib.util.find_spec(m)
                         for m in ("numpy", "cv2", "PIL")), "Requires FFmpeg and vision dependencies")
    def test_replay_reads_measurements_independently_of_prompts_and_estimates(self):
        import numpy as np
        from check_webcam_log import replay
        from cubealong.calibration import ORDER
        from cubealong.geometry import SOLVED, moved
        from cubealong.motion import Flow
        from cubealong.tracking import measured_faces
        from test_intelligence import faces

        image = np.zeros((768, 432, 3), np.uint8)
        with tempfile.TemporaryDirectory() as root:
            recorder = Recording(Path(root))
            for i in range(14):
                grids = faces(SOLVED if i < 6 else moved(SOLVED, "U"))
                for grid in grids:
                    grid.votes = np.eye(6)[[ORDER.index(c) for c in grid.stickers]]
                    grid.visibility = np.linspace(.5, 1, 9)
                sample = dict(view="Test", decision="uncertain", layer_preview=dict(move="B", degrees=20),
                              comparison=dict(status="partial", changes=0, differences=12))
                recorder.write(image, 500+i*40, sample,
                               ["L"], 4, faces=grids, flow=Flow(False))
            path = recorder.close().parent/"frames.jsonl"
            lines = path.read_text().splitlines()
            row = json.loads(lines[0])
            self.assertEqual(row["layer_preview"], dict(move="B", degrees=20))
            self.assertEqual(row["comparison"], sample["comparison"])
            self.assertFalse(row["flow"]["moving"])
            self.assertEqual(len(row["faces"][0]["votes"]), 9)
            np.testing.assert_array_equal(measured_faces(row)[0].visibility, np.linspace(.5, 1, 9))
            self.assertEqual(list(replay(lines)), [(360, ["U"])])
            with self.assertRaisesRegex(ValueError, "lacks live measurements"):
                list(replay(['{"estimates": []}']))


@unittest.skipUnless(os.environ.get("DISPLAY") and all(importlib.util.find_spec(m)
                     for m in ("cv2", "PIL", "tkinter", "numpy")), "Needs desktop probe")
class ControlsTests(unittest.TestCase):
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_state_recovery_marks_a_gap_without_fabricating_move_labels(self, camera):
        import tkinter as tk
        import numpy as np
        from cubealong.geometry import SOLVED, moved
        from cubealong.probe import Window
        from test_intelligence import faces
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera.return_value.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        reader = Mock(return_value=faces(SOLVED))
        window = Window(root, reader, 0, baseline=True, estimate=True)
        window.elapsed = Mock(side_effect=range(0, 2000, 40))
        window.toggle()
        self.addCleanup(window.stop)
        end = moved(moved(SOLVED, "U"), "R'")
        for state in [SOLVED]*6 + [None]*4 + [end]*8:
            root.after_cancel(window.timer)
            reader.return_value = faces(state) if state else []
            window.tick()
        self.assertEqual(window.history["text"], "…")
        self.assertIn("Layout recovered", window.latest["text"])
        self.assertIn("Grip direct", window.stats["text"])
        self.assertEqual(window.probe.model.state, end)
        self.assertFalse(window.probe.moves)

    @patch("cubealong.probe.cv2.VideoCapture")
    def test_baseline_can_continue_during_a_rescan_without_a_turn(self, camera):
        import tkinter as tk
        import numpy as np
        from cubealong.probe import Window
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera.return_value.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        reader = Mock(return_value=[])
        reader.detect.return_value = []
        window = Window(root, reader, 0, guided=True, baseline=True, temporal=True)
        window.toggle()
        window.advance()
        self.assertEqual(window.phase, 0)
        window.scan.face = None
        window.scan.scan = {f: f*9 for f in "URFDLB"}
        window.scan.palette = Mock()
        window.show_scan()
        window.action.invoke()
        self.assertIn("1/4", window.status["text"])
        from cubealong.temporal import TemporalTracker
        self.assertIsInstance(window.probe.tracker, TemporalTracker)
        window.action.invoke()
        self.assertEqual(window.advance(), "break")
        sample = dict(decision="rescan", faces=2, visible=13, view="Colors disagree")
        window.probe.step = Mock(return_value=(sample, "State unclear", "Restart"))
        root.after_cancel(window.timer)
        window.tick()
        self.assertIn("3/4", window.status["text"])
        self.assertIn("State unclear", window.stats["text"])
        self.assertIn("Next step", window.action["text"])
        window.action.invoke()
        self.assertIn("4/4", window.status["text"])
        window.advance()
        self.assertEqual(window.probe.moves, [])
        self.assertIsNone(window.recording)
        window.action.invoke()
        camera.return_value.release.assert_called_once()
        self.assertIsNone(window.capture)
        self.assertIsNone(window.memory)
        self.assertFalse(window.action.winfo_manager())
        window.toggle()
        window.action.invoke()
        self.assertFalse(window.automatic)
        self.assertIsNotNone(window.capture)
        window.stop()

    @patch("cubealong.probe.Recording")
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_explicit_start_stop_and_camera_restart(self, camera, recording):
        import tkinter as tk
        import numpy as np
        from cubealong.probe import Window
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera.return_value.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        window = Window(root, Mock(return_value=[]), 0, baseline=True)
        window.record.invoke()
        window.toggle()
        recording.assert_not_called()
        window.record.invoke()
        recording.assert_called_once()
        window.advance()
        root.after_cancel(window.timer)
        window.tick()
        args = recording.return_value.write.call_args.args
        self.assertEqual(args[0].shape, (768, 432, 3))
        self.assertEqual(args[-1], 2)
        window.stop()
        recording.return_value.close.assert_called_once()
        self.assertIsNone(window.recording)
        window.toggle()
        self.assertEqual(window.phase, 0)
        recording.assert_called_once()
        window.record.invoke()
        window.record.invoke()
        self.assertIsNone(window.recording)
        self.assertIsNotNone(window.capture)
        window.stop()
