"""Practice motion needs both sliding stickers and a consistent new layout."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import cv2
import numpy as np

from cubealong.estimation import sticker_map
from cubealong.geometry import SOLVED, moved
from cubealong.model_view import CAMERA, PLAYER
from cubealong.motion import Flow, Motion
from cubealong.probe import Probe
from cubealong.sequence import HiddenTurn
from cubealong.settled import observation
from cubealong.strips import StickerTracks
from cubealong.tracking import ACTIONS, initial_state
from test_consensus import started
from test_intelligence import faces

LEFT = Flow(True, (0, 0, -1))


class StripTests(unittest.TestCase):
    def test_slide_and_changed_strip_survive_a_covered_center_and_cycled_corners(self):
        for roll in range(4):
            tracker = started()
            grid = faces(moved(SOLVED, "U"), one=True)
            grid[0].corners = np.roll(grid[0].corners, roll, axis=0)
            labels = np.array(list("RR?F?FFF?")).reshape(3, 3)
            grid[0].stickers = "".join(np.rot90(labels, -roll).flat)
            tracker.step(240, grid, LEFT)
            tracker.step(280, grid)
            self.assertFalse(tracker.moves)
            result = tracker.step(320, grid)
            self.assertTrue(result["slide"])
            self.assertEqual(result["decision"], "uncertain")
            self.assertEqual(tracker.moves, ["U"])
            self.assertEqual(sticker_map(tracker.state), moved(SOLVED, "U"))
            for ms in range(360, 600, 40):
                tracker.step(ms, grid)
            self.assertEqual(tracker.moves, ["U"])

    def test_wrong_direction_wrong_edge_occlusion_and_stale_or_projected_grid(self):
        for case, flow in (("reverse", Flow(True, (0, 0, 1))),
                           ("bottom", Flow(True, (0, 2, -1))),
                           ("covered", LEFT), ("gap", LEFT), ("projected", LEFT),
                           ("unchanged", LEFT), ("no motion", None)):
            with self.subTest(case=case):
                tracker = started()
                grid = faces(moved(SOLVED, "U"), one=True)
                if case == "projected":
                    grid[0].projected = True
                if case == "covered":
                    grid[0].stickers = "R??FFFFFF"
                if case == "unchanged":
                    grid[0].stickers = "FFFFFFFFF"
                start = 700 if case == "gap" else 240
                for i in range(8):
                    tracker.step(start+i*40, grid, flow if not i else None)
                self.assertFalse(tracker.moves)

    def test_hidden_opposite_layer_stays_unresolved(self):
        tracks = StickerTracks()
        hidden = HiddenTurn()
        hidden.possible[ACTIONS.index("B")] = True
        state = initial_state([])
        for i in range(12):
            view = faces(SOLVED) if i < 6 else faces(moved(SOLVED, "U"), one=True)
            if i >= 6:
                # The covered corner distinguishes U from a concealed B then U.
                view[0].stickers = "RR?FFFFFF"
            _, pose, fits = observation(view)
            self.assertIsNone(tracks.observe(i*40, view, LEFT if i == 6 else None,
                                             pose, fits, i < 6, state, hidden))

    def test_measured_motion_distinguishes_a_row_from_translation_and_a_local_patch(self):
        rng = np.random.default_rng(23)
        image = rng.integers(0, 256, (768, 432, 3), np.uint8)
        image = cv2.GaussianBlur(image, (5, 5), 1)
        box = faces(SOLVED, one=True)
        box[0].corners = np.float32([[96, 264], [336, 264], [336, 504], [96, 504]])
        for count in (0, 1, 3):
            motion = Motion()
            motion.step(0, image, box)
            after = image.copy()
            if count:
                patch = image[264:344, 96:96+80*count]
                after[264:344, 96:96+80*count] = np.roll(patch, -10, axis=1)
            else:
                after = np.roll(image, -10, axis=1)
            flow = motion.step(40, after, box)
            self.assertEqual(flow.band, LEFT.band if count == 3 else None)

    def test_two_planes_continue_tilt_without_a_second_measured_center(self):
        probe = Probe(estimate=True, practice=True)
        for i in range(6):
            probe.step(i*40, faces(SOLVED)[:2])
        model = probe.model
        start = model.rotation.copy()
        for i in range(6, 15):
            view = faces(SOLVED, pitch=.68)[:2]
            view[1].stickers = "RRRR?RRRR"
            probe.step(i*40, view)
        self.assertTrue(model.partial)
        self.assertEqual(model.seen, 560)
        self.assertGreater(np.linalg.norm(model.rotation-start), .12)
        self.assertLess((PLAYER @ model.rotation)[0, 0], 0)
        self.assertGreater((CAMERA @ model.rotation)[0, 0], 0)
        self.assertFalse(probe.moves)
        probe.step(600, [])
        self.assertEqual(model.seen, 560)
        self.assertIsNone(probe.tracker.tracks.partial)
