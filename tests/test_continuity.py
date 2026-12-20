"""Camera-free checks for uncertain colors, grips and detector dropouts."""

import importlib.util
import unittest
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install the vision dependencies first")

import cv2
import numpy as np

from check_angles import project
from check_tracking import align
from cubealong.calibration import GUIDE, ORDER, Palette, RotationScan
from cubealong.continuity import CubeMemory
from cubealong.estimation import StateTracker
from cubealong.faces import Face, project_grid
from cubealong.geometry import COLORS, SOLVED, moved
from cubealong.model_view import CubeView
from cubealong.pose import INDEX
from cubealong.scan import face_points
from cubealong.probe import preview
from cubealong.refine import cube_grids
from cubealong.settled import observation, reliability
from cubealong.visibility import screen
from test_intelligence import faces
from test_webcam import image


def palette():
    return Palette({name: [COLORS[name][::-1]]*9 for name in ORDER})


class VisibilityTests(unittest.TestCase):
    def test_half_covered_sticker_keeps_its_vote_fraction(self):
        reader = palette()
        for name in ORDER:
            frame = image(name*9)
            frame[264:344, 96:136] = [96, 98, 136]
            frame[344:424, 176:216] = [96, 98, 136]
            labels, votes = reader.read(frame, GUIDE)
            self.assertEqual(labels[0], name if name in "FBD" else "?")
            self.assertEqual(labels[4], "?")
            self.assertEqual(votes[0, ORDER.index(name)], .5)
            frame[264:344, 96:136] = COLORS["R" if name != "R" else "B"][::-1]
            self.assertEqual(reader.stickers(frame, GUIDE)[0], "?")

    def test_one_cool_white_can_correct_edges_but_cannot_change_grip(self):
        reader = palette()
        frame = image("U" + "L"*8, [1.27, 1, .78])
        self.assertEqual(reader.stickers(frame, GUIDE), "ULLL?LLLL")
        self.assertEqual(reader.stickers(image("L"*9), GUIDE), "L"*9)

    def test_warm_center_needs_obstruction_as_well_as_rival_colors(self):
        frame = image("LLLRRRRRR")
        face = Face(.98, GUIDE, "LLLRR????", np.eye(6)[[3]*3+[1]*6])
        self.assertEqual(screen(frame, [face])[0].stickers, face.stickers)
        frame[344:424, 176:216] = [26, 22, 136]
        frame[344:424, 216:256] = [70, 65, 210]
        checked = screen(frame, [face])[0]
        self.assertEqual(checked.stickers, "LLLR?????")
        self.assertEqual(checked.visibility[4], 0)
        self.assertFalse(checked.votes[4].any())
        self.assertEqual(face.stickers[4], "R")
        self.assertEqual(preview(frame, [checked]).size, (342, 608))

    def test_partial_edge_reduces_vote_weight_and_keeps_color(self):
        frame = image("R"*9)
        frame[242:336, 96:120] = [110, 125, 190]
        face = Face(.98, GUIDE, "R"*9, np.eye(6)[[1]*9])
        checked = screen(frame, [face])[0]
        self.assertGreater(checked.visibility[0], .2)
        self.assertLess(checked.visibility[0], .95)
        self.assertEqual(checked.stickers, face.stickers)
        _, pose, _ = observation([checked])
        weights = reliability(pose)[pose.cells[0]]
        self.assertLess(weights[0], weights[1])

    def test_free_scan_variants_are_bounded_and_forgotten_on_retake(self):
        scan = RotationScan()
        for j, bgr in enumerate((COLORS["R"][::-1], (75, 80, 210))):
            frame = image("R"*9)
            frame[frame.max(axis=2) > 0] = bgr
            for i in range(3):
                scan.observe(j*600+i*60, frame, [(.9, GUIDE)])
        self.assertEqual(len(scan.examples["R"]), 1)
        readings = {f: [COLORS[f][::-1]]*9 for f in ORDER}
        variants = {"R": scan.examples["R"] + [COLORS["L"][::-1]]}
        calibrated = Palette(readings, variants)
        self.assertEqual(len(calibrated.variants), 1)
        self.assertEqual(calibrated.stickers(image("L"*9), GUIDE), "L"*9)
        scan.retake("R")
        self.assertEqual(scan.examples["R"], [])

    def test_competing_grips_withhold_a_flip_then_accept_a_clear_regrip(self):
        tracker = StateTracker()
        pair = faces(SOLVED)[:2]
        tracker.observe(0, pair)
        pair[1].stickers = "????L????"
        sample, _, fits = tracker.observe(50, pair)
        self.assertTrue(sample["ambiguous_grip"])
        self.assertEqual(len(fits), 4)
        pair[1].stickers = "L"*9
        sample, _, fits = tracker.observe(100, pair)
        self.assertNotIn("ambiguous_grip", sample)
        self.assertEqual(len(fits), 1)

    def test_real_inverse_and_half_turn_survive_ambiguous_view(self):
        for move in ("R'", "D2"):
            tracker = StateTracker()
            for i in range(16):
                state = SOLVED if i < 8 else moved(SOLVED, move)
                tracker.step(40*i, faces(state)[:1] if 6 <= i <= 8 else faces(state))
            self.assertEqual(tracker.moves, [move])


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.memory = CubeMemory()
        self.palette = palette()
        self.image = np.zeros((768, 432, 3), np.uint8)
        self.detections = []
        for name, corners in project(30, 0, 960, 21):
            self.detections.append((.95, corners))
            cv2.fillConvexPoly(self.image, np.int32(corners), COLORS[name][::-1])
            for a in (1, 2):
                for line in ([(a, 0), (a, 3)], [(0, a), (3, a)]):
                    cv2.line(self.image, *np.int32(project_grid(corners, line)), (0, 0, 0), 2)
        self.direct = cube_grids(0, self.image, self.detections, self.palette, self.memory)
        self.assertEqual(self.memory.last_direct, 0)

    def test_single_plane_forecast_tracks_slots_but_needs_a_second_side(self):
        self.memory.predict = True
        cube_grids(40, self.image, self.detections, self.palette, self.memory)
        self.memory.anchor = None  # Also disable the ordinary planar transfer.
        with patch.object(self.memory, "follow", return_value=False):
            frame = np.roll(self.image, 4, axis=1)
            grids = cube_grids(80, frame, [(.95, self.detections[0][1]+[4, 0])],
                               self.palette, self.memory)
            self.assertEqual(self.memory.seen, 80)
            self.assertEqual(self.memory.last_direct, 40)
            self.assertEqual([f.projected for f in grids], [False, True])
            self.assertEqual(self.memory.positions.shape, (54, 2))
            for face in grids:
                slot = INDEX[face_points(face.stickers[4])[4]]
                center = project_grid(face.corners, [(1.5, 1.5)])[0]
                np.testing.assert_allclose(self.memory.positions[slot], center, atol=1)
            blank = np.zeros_like(frame)
            cv2.fillConvexPoly(blank, np.int32(grids[0].corners), COLORS["B"][::-1])
            self.memory.step(120, blank, grids[:1], self.palette)
            self.assertIsNone(self.memory.positions)
            self.assertIsNone(self.memory.last_direct)

    def test_seams_follow_translation_without_renewing_the_anchor(self):
        tracker, model = StateTracker(), CubeView()
        model.follow(0, *observation(self.direct)[1:], [])
        for i in range(1, 5):
            frame = np.roll(self.image, i*4, axis=1)
            grids = cube_grids(i*100, frame, [], self.palette, self.memory)
            self.assertEqual([f.stickers for f in grids], ["B"*9, "R"*9])
            self.assertTrue(all(f.projected for f in grids))
            for start, current in zip(self.direct, grids):
                delta = (current.corners-start.corners).mean(axis=0)
                np.testing.assert_allclose(delta, [4*i, 0], atol=1.)
            self.assertEqual(self.memory.last_direct, 0)
            tracker.step(i*100, grids)
            model.follow(i*100, *tracker.observation, [])
            self.assertTrue(model.partial)
            self.assertEqual(model.seen, i*100)
        self.assertFalse(tracker.locked)
        self.assertFalse(tracker.moves)
        self.assertEqual(len(self.memory.guides), 2)
        self.assertEqual(preview(frame, grids, guides=self.memory.guides).size, (342, 608))
        self.assertFalse(cube_grids(500, frame, [], self.palette, self.memory))
        self.assertFalse(self.memory.guides)

    def test_missing_third_side_has_geometry_but_no_sticker_votes(self):
        views = project(30, 25, 960, 21)
        self.assertEqual(len(views), 3)
        observed = [Face(.95, corners, name*9) for name, corners in views[:2]]
        current = self.memory.step(40, self.image, observed, self.palette)
        self.assertEqual(len(current), 2)
        self.assertFalse(any(f.projected for f in current))
        self.assertEqual(len(self.memory.guides), 1)
        np.testing.assert_allclose(self.memory.guides[0].mean(axis=0),
                                   views[2][1].mean(axis=0), atol=1.)

    def test_no_stale_pixels_and_recover_from_fresh_pair(self):
        blank = np.zeros_like(self.image)
        self.assertFalse(cube_grids(40, blank, [], self.palette, self.memory))
        self.assertFalse(cube_grids(80, self.image, [], self.palette, self.memory))
        grids = cube_grids(120, self.image, self.detections, self.palette, self.memory)
        self.assertFalse(any(g.projected for g in grids))
        self.assertEqual(self.memory.last_direct, 120)

    def test_new_center_contradicts_predicted_side(self):
        frame = self.image.copy()
        frame[(frame == COLORS["R"][::-1]).all(axis=2)] = COLORS["L"][::-1]
        grids = cube_grids(40, frame, [], self.palette, self.memory)
        self.assertFalse(any(f.stickers[4] in "RL" for f in grids))


class ReplayTests(unittest.TestCase):
    def test_new_index_and_legacy_nearest_timestamp_alignment(self):
        rows = [dict(frame=i, ms=40*i) for i in range(3)]
        frames = [(0, "first"), (80, "last")]
        self.assertEqual([f for _, f in align(rows, iter(frames))], ["first", "first", "last"])
        rows[0]["sync"] = "index"
        with self.assertRaises(ValueError):
            list(align(rows, iter(frames)))
        delayed = [(0, "a"), (90, "b"), (130, "c")]
        self.assertEqual([f for _, f in align(rows, iter(delayed))], list("abc"))
