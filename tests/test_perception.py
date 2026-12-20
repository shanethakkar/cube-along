"""CPU checks for optional synthetic perception and offline replay."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(m) for m in ("torch", "numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install training dependencies")

import cv2
import numpy as np
import torch

from check_perception import matches, simulated
from cubealong.annotations import IGNORE, augment, load_annotations
from cubealong.calibration import ORDER
from cubealong.faces import Face, SQUARE
from cubealong.perception import LearnedReader, neighbor, proposals, supplement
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

    def test_sparse_crop_labels_and_reversed_outline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cv2.imwrite(str(root/"cube.png"), np.zeros((120, 120, 3), np.uint8))
            marks = root/"marks.json"
            face = dict(quad=(SQUARE*30+15).tolist(), labels="R????????")
            data = [dict(image="cube.png", faces=[face], background=[[4, 4]])]
            marks.write_text(json.dumps(data))
            scene, = load_annotations(marks)
            self.assertEqual(scene.labels[30, 30], FACES.index("R"))
            self.assertEqual(scene.labels[60, 60], IGNORE)
            self.assertEqual(scene.labels[4, 4], 0)
            rotated = augment(scene, np.random.default_rng(31))
            x, y = np.int32(rotated.faces[0].mean(0))
            self.assertEqual(rotated.labels[y, x], IGNORE)
            face["quad"].reverse()
            marks.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "clockwise"):
                load_annotations(marks)

    def test_neighbor_requires_color_and_pose_agreement(self):
        from test_continuity import ContinuityTests
        scene = ContinuityTests()
        scene.setUp()
        face = scene.direct[:1]
        prob = np.zeros((384, 216, 7), np.float32)

        def detected():
            return neighbor(scene.image, face, scene.detections, prob, scene.palette)

        self.assertEqual(len(detected()), 1)
        prob[:, :, FACES.index("R")] = 1
        self.assertEqual([f.stickers for f in detected()], ["B"*9, "R"*9])
        self.assertIs(detected()[0], face[0])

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
            marks = path/"marks.json"
            cv2.imwrite(str(path/"crop.png"), np.zeros((120, 120, 3), np.uint8))
            marks.write_text(json.dumps([dict(image="crop.png", source="example", faces=[
                dict(quad=(SQUARE*30+15).tolist(), labels="?????????")])]))
            train(path/"next", seed=20, steps=2, batch=1, workers=0, device="cpu",
                  annotations=marks, initial=path/"2.pt")
            child = LearnedReader(path/"next"/"2.pt")
            self.assertEqual(child.ancestors, [reader.training])
            self.assertEqual(child.videos, {"example"})
            self.assertTrue(all(torch.isfinite(p).all() for p in child.model.parameters()))
            with self.assertRaisesRegex(ValueError, "overlap"):
                simulated(child, 6)
