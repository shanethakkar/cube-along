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


@unittest.skipUnless(os.environ.get("DISPLAY") and all(importlib.util.find_spec(m)
                     for m in ("cv2", "PIL", "tkinter", "numpy")), "Needs desktop probe")
class ControlsTests(unittest.TestCase):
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
