"""CPU checks for optional synthetic perception and offline replay."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(m) for m in ("torch", "numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install training dependencies")

import numpy as np
import torch

from check_perception import matches, simulated
from cubealong.calibration import ORDER
from cubealong.faces import Face, SQUARE
from cubealong.perception import LearnedReader, proposals, supplement
from cubealong.train import train
from cubealong.vision import FACES


class PerceptionTests(unittest.TestCase):
    def test_votes_align_cyclically_but_never_reflect(self):
        grid = np.zeros((9, 8, 8), dtype=np.float32)
        quad = SQUARE*6+3
        for y in range(2, 5):
            for x in range(2, 5):
                grid[0, y, x] = .95 if (x, y) == (3, 3) else .6
                grid[1:, y, x] = ((np.roll(quad, x+y, axis=0)-[4*x, 4*y])/40).ravel()
        detections = proposals(grid, np.ones(2))
        self.assertEqual(len(detections), 1)
        self.assertEqual(matches([quad], detections*2), 1)
        self.assertEqual(matches([quad[::-1]], detections), 0)

    def test_abstains_on_centers_rivals_coverage_and_ambiguous_colors(self):
        prob = np.zeros((60, 60, 7), np.float32)
        prob[:, :, FACES.index("B")] = 1
        votes = np.zeros((9, 6))
        votes[2, ORDER.index("R")] = .5
        face = Face(.98, SQUARE*40, "F????????", votes, visibility=np.ones(9))
        face.visibility[1] = .2
        projected = Face(.9, SQUARE*40, "?"*9, projected=True)
        direct, carried = supplement([face, projected], prob, (120, 120))
        self.assertEqual(direct.stickers, "F??B?BBBB")
        self.assertEqual(face.stickers, "F????????")
        self.assertEqual(votes[3].max(), 0)
        self.assertEqual(direct.votes[3, ORDER.index("B")], .6)
        self.assertEqual(carried.stickers, "?"*9)
        prob[:, :, FACES.index("B")] = .5
        prob[:, :, FACES.index("R")] = .5
        self.assertEqual(supplement([face], prob, (120, 120))[0].stickers, face.stickers)

    def test_no_inferred_white_even_when_the_network_is_confident(self):
        prob = np.zeros((60, 60, 7), np.float32)
        prob[:, :, FACES.index("U")] = 1
        face = Face(.98, SQUARE*40, "U????????")
        self.assertEqual(supplement([face], prob, (120, 120))[0].stickers, face.stickers)

    def test_train_reload_predict_and_reject_seed_overlap(self):
        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            path = Path(folder)/"smoke"
            train(path, seed=5, steps=2, batch=2, workers=0, device="cpu")
            reader = LearnedReader(path/"2.pt")
            _, probabilities = reader.predict(np.zeros((192, 128, 3), np.uint8), 128)
            self.assertEqual(probabilities.shape, (96, 64, 7))
            np.testing.assert_allclose(probabilities.sum(2), 1, atol=1e-6)
            self.assertEqual(reader.training, range(5, 9))
            with self.assertRaisesRegex(ValueError, "overlap"):
                simulated(reader, 6)
