"""Offline comparisons must share measurements of the same clip and time base."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install the vision dependencies first")

from benchmark import compare


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        clip = self.root/"abcd"
        clip.mkdir()
        (clip/"video.mp4").write_bytes(b"source")
        (clip/"scramble.json").write_text(json.dumps(dict(scramble=dict(moves=[]))))
        session = dict(scramble="", moves=[dict(t_ms=10, move="R")])
        (clip/"cube_session.json").write_text(json.dumps(session))
        self.a, self.b = self.root/"a", self.root/"b"
        self.a.mkdir()
        self.b.mkdir()
        self.write(self.a)

    def write(self, path, fps=30):
        header = dict(fps=fps, stride=1, frames=1, sha256=hashlib.sha256(b"source").hexdigest())
        row = dict(frame=0, faces=[])
        (path/"abc.jsonl").write_text(json.dumps(header)+"\n"+json.dumps(row))

    def test_missing_and_mistimed_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching"):
            compare(self.root, self.a, self.b)
        self.write(self.b, 15)
        with self.assertRaisesRegex(ValueError, "frame rate"):
            compare(self.root, self.a, self.b)

    def test_unlocked_video_counts_toward_total(self):
        self.write(self.b)
        result = compare(self.root, self.a, self.b)["totals"]
        self.assertEqual(result["baseline"], result["candidate"])
        self.assertEqual(result["candidate"]["registered"], 0)
        self.assertEqual(result["candidate"]["locked"], 0)
        self.assertEqual(result["candidate"]["verified"], 0)
        self.assertEqual(result["candidate"]["logged"], 1)
