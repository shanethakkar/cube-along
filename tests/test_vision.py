"""Offline regression checks for the optional vision tools."""

import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "PIL")):
    raise unittest.SkipTest("Install requirements-vision.txt to run the vision tests")

import cv2
import numpy as np

from cubealong.geometry import COLORS, SOLVED
from cubealong.review import Reference, export, letterbox
from cubealong.vision import FACES, observe


class DetectorTests(unittest.TestCase):
    def test_blank_and_uniform_color_are_ambiguous(self):
        for value in ((0, 0, 0), (255, 255, 255), (0, 0, 245)):
            observation = observe(np.full((240, 320, 3), value, np.uint8))
            self.assertIsNone(observation.box)
            self.assertEqual(sum(observation.areas().values()), 0)

    def test_six_sticker_colors_and_remote_distractor(self):
        frame = np.zeros((360, 480, 3), np.uint8)
        frame[10:38, 400:430] = (255, 0, 0)
        truth = []
        for row, faces in enumerate(["BDR", "FUL", "DRF"]):
            for col, face in enumerate(faces):
                y, x = 70 + row*60, 55 + col*60
                frame[y:y+58, x:x+58] = COLORS[face][::-1]
                truth.append((y+29, x+29, face))
        observation = observe(frame)
        self.assertEqual(observation.box, (55, 70, 178, 178))
        self.assertEqual(observation.labels[20, 415], 0)
        for y, x, face in truth:
            self.assertEqual(FACES[observation.labels[y, x]], face)

    def test_landscape_keeps_aspect_ratio(self):
        image = letterbox(np.full((120, 240, 3), 255, np.uint8))
        self.assertEqual(image.shape, (768, 432, 3))
        self.assertEqual(np.count_nonzero(image[:, 200, 0]), 216)


class ReviewTests(unittest.TestCase):
    def test_sensor_reference_is_bound_to_video_and_verified(self):
        with TemporaryDirectory() as tmp:
            video, labels = Path(tmp)/"clip.mp4", Path(tmp)/"reference.json"
            video.write_bytes(b"clip")
            data = {"clip": {"sha256": hashlib.sha256(b"clip").hexdigest(), "frame_count": 90},
                    "moves": [{"frame": 15, "move": "R'"}], "solve": {"scramble": "R"}}
            labels.write_text(json.dumps(data))
            ref = Reference.load(labels, video)
            self.assertEqual(ref.states[-1], SOLVED)
            self.assertEqual(ref.snapshot(14)[0], 0)
            self.assertEqual(ref.snapshot(15)[0], 1)
            data["moves"][0]["move"] = "R"
            labels.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "do not solve"):
                Reference.load(labels, video)
            video.write_bytes(b"another recording")
            with self.assertRaisesRegex(ValueError, "different recording"):
                Reference.load(labels, video)

    def test_export_without_reference_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            video, output = Path(tmp)/"clip.avi", Path(tmp)/"test.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 60, (320, 240))
            for _ in range(8):
                writer.write(np.zeros((240, 320, 3), np.uint8))
            writer.release()
            result = export(video, output)
            self.assertEqual(result["sampled"], 4)
            self.assertEqual(result["with_cluster"], 0)
            self.assertEqual(len(json.loads(output.with_suffix(".json").read_text())["samples"]), 4)
            reader = cv2.VideoCapture(str(output))
            self.assertTrue(reader.read()[0])
            reader.release()
            with self.assertRaisesRegex(ValueError, "new .mp4"):
                export(video, output)
