"""Camera-free tests of six-face capture and slow turns under changing grips."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install the vision dependencies first")

import cv2
import numpy as np

from cubealong.calibration import GUIDE, ORDER, GuidedScan, Palette, RotationScan
from cubealong.faces import SQUARE, read_face, read_grids
from cubealong.geometry import COLORS, SOLVED, TURNS, moved
from cubealong.pose import ROTATIONS
from cubealong.probe import Probe, Window
from cubealong.settled import SettledTracker
from cubealong.tracking import measured_faces
from test_tracking import sample
from test_scan import grids

START = moved(moved(moved(SOLVED, "U"), "R"), "F'")


def image(stickers, gain=1.):
    frame = np.zeros((768, 432, 3), np.uint8)
    for i, name in enumerate(stickers):
        x, y = 96 + i%3*80, 264 + i//3*80
        frame[y+2:y+78, x+2:x+78] = np.clip(np.array(COLORS[name][::-1])*gain, 0, 255)
    return frame


def capture(scan, stickers):
    for i in range(9):
        scan.observe(i*50, image(stickers, .98 + .005*i))
    scan.capture(425)


def view(state, rotation):
    rotated = {tuple(rotation @ p): color for p, color in state.items()}
    return measured_faces(sample(0, rotated))


class RotationScanTests(unittest.TestCase):
    def test_two_opposite_corners_at_camera_speed(self):
        from check_angles import project
        scan = RotationScan()
        for i, (yaw, elevation) in enumerate(((45, 35), (-135, -35))):
            frame = np.zeros((768, 432, 3), np.uint8)
            detected = []
            for f, corners in project(yaw, elevation):
                cv2.fillConvexPoly(frame, np.int32(corners), COLORS[f][::-1])
                detected.append((.95, corners))
            for ms in (0, 33, 67):
                scan.observe(500*i+ms, frame, detected)
            self.assertEqual(len(scan.readings), 3*(i+1))
        self.assertIsNotNone(scan.palette)

    def test_cool_white_can_use_outer_stickers_with_logo_and_occlusion(self):
        for bgr in ((190, 144, 120), (244, 197, 130)):
            scan = RotationScan()
            frame = np.full((768, 432, 3), bgr, np.uint8)
            frame[344:424, 176:256] = (30, 20, 15)
            frame[264:504, 96:176] = (145, 130, 179)
            for ms in (0, 40, 80):
                scan.observe(ms, frame, [(.9, GUIDE)])
            self.assertEqual(set(scan.readings), {"U"})
            np.testing.assert_array_equal(scan.readings["U"], bgr)

    def test_reject_finger_and_conflicting_stickers_on_white(self):
        for frame in (image("UUUUUUUUB"), image("UUUURUUUU"),
                      np.full((768, 432, 3), (147, 128, 180), np.uint8)):
            scan = RotationScan()
            for ms in (0, 40, 80):
                scan.observe(ms, frame, [(.9, GUIDE)])
            self.assertFalse(scan.readings)

    def test_refine_after_ready_and_preserve_clear_samples_during_occlusion(self):
        scan = RotationScan()
        for i, face in enumerate(ORDER):
            frame = image(face*9)
            if face == "U":
                frame[:] = (210, 182, 160)
            for j in range(3):
                scan.observe(i*500+j*40, frame, [(.9, GUIDE)])
        initial = scan.palette
        np.testing.assert_array_equal(initial.white, (210, 182, 160))
        for i in range(9):
            scan.observe(3000+i*40, image("U"*9), [(.9, GUIDE)])
        np.testing.assert_array_equal(scan.palette.white, COLORS["U"][::-1])
        np.testing.assert_array_equal(initial.white, (210, 182, 160))
        covered = np.full((768, 432, 3), (210, 182, 160), np.uint8)
        covered[264:504, 96:176] = 0
        for i in range(30):
            scan.observe(4000+i*40, covered, [(.9, GUIDE)])
        np.testing.assert_array_equal(scan.palette.white, COLORS["U"][::-1])
        scan.retake("U")
        self.assertFalse(any(scan.views["U"]))
        self.assertIsNone(scan.palette)

    def test_pale_green_and_yellow_highlight_remain_distinct(self):
        scan = RotationScan()
        colors = {face: COLORS[face][::-1] for face in ORDER}
        colors.update(F=(150, 196, 153), D=(118, 252, 252))
        for i, face in enumerate(ORDER):
            frame = np.full((768, 432, 3), colors[face], np.uint8)
            for j in range(3):
                scan.observe(i*400+j*40, frame, [(.9, GUIDE)])
        for expected, color in (("F", colors["F"]), ("D", (188, 253, 252)), ("U", (250, 250, 250))):
            frame = np.full((768, 432, 3), color, np.uint8)
            self.assertEqual(scan.palette.stickers(frame, GUIDE), expected*9)

    def test_two_faces_per_view_arbitrary_order_roll_and_logo(self):
        scan = RotationScan()
        left = np.float32([[27, 130], [195, 210], [202, 420], [34, 308]])
        right = np.float32([[195, 210], [370, 140], [380, 315], [202, 420]])
        for i, pair in enumerate(("BU", "LF", "RD")):
            frame = np.zeros((768, 432, 3), np.uint8)
            for f, corners in zip(pair, (left, right)):
                patch = image(f*9)[264:504, 96:336]
                if f == "U":
                    patch[100:140, 100:140] = 0
                transform = cv2.getPerspectiveTransform(SQUARE*80, corners)
                cv2.warpPerspective(patch, transform, (432, 768), frame, borderMode=cv2.BORDER_TRANSPARENT)
            for j in range(3):
                detections = [(.9, np.roll(c, j, axis=0)) for c in (left, right)]
                scan.observe(i*400+j*60, frame, detections)
            self.assertEqual(len(scan.readings), 2*(i+1))
        for face in grids(START).values():
            self.assertEqual(scan.palette.stickers(image(face), GUIDE), face)
        scan.retake("U")
        self.assertIsNone(scan.palette)
        self.assertEqual(len(scan.readings), 5)
        scan.observe(1050, image("U"*9), [(.9, GUIDE)])
        self.assertIsNone(scan.palette)

    def test_mixed_faces_unclear_colors_and_stale_or_duplicate_frames(self):
        scan = RotationScan()
        ambiguous = image("R"*9)
        ambiguous[ambiguous.max(axis=2) > 0] = (0, 42, 250)  # shaded orange or red
        for frame in (ambiguous, image("DDDFFFFFF"), image("RRRRRRRRL"), image("BBBBUBBBB")):
            for i in range(5):
                scan.observe(i*60, frame, [(.9, GUIDE)])
        for ms in (600, 700, 1500, 1500, 1500):
            scan.observe(ms, image("U"*9), [(.9, GUIDE)]*3)
        self.assertFalse(scan.readings)
        self.assertIsNone(scan.palette)

    @unittest.skipUnless(os.environ.get("DISPLAY") and importlib.util.find_spec("tkinter"),
                         "Tk display unavailable")
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_rotation_window_review_retake_and_guided_fallback(self, camera):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        reader = Mock()
        reader.detect.return_value = [(.9, GUIDE)]
        camera.return_value.read.return_value = (True, image("F"*9))
        window = Window(root, reader, 0, rotate=True, estimate=True, baseline=True)
        camera.assert_not_called()
        window.toggle()
        window.auto_mode()
        window.accept()
        self.assertIsInstance(window.scan, RotationScan)
        self.assertEqual(str(window.record["state"]), "disabled")
        window.switch.invoke()
        self.assertEqual(window.scan.face, "U")
        window.switch.invoke()
        for i, face in enumerate("ULBDRF"):
            for j in range(3):
                window.scan_frame(image(face*9), i*300+j*60)
        self.assertEqual(window.status["text"], "Review colors")
        self.assertIsNone(window.palette)
        window.retake(SimpleNamespace(x=24, y=548))
        window.accept()
        self.assertIsNone(window.palette)
        for j in range(3):
            window.scan_frame(image("F"*9), 2000+j*60)
        palette = window.scan.palette
        for j in range(9):
            window.scan_frame(image("U"*9, .85), 2400+j*40)
        self.assertIsNot(window.scan.palette, palette)
        self.assertIn("refine", window.hint["text"])
        window.action.invoke()
        self.assertEqual(window.probe.start, SOLVED)
        self.assertIsNotNone(window.palette)
        self.assertIsNone(window.scan)
        self.assertEqual(str(window.record["state"]), "normal")
        self.assertFalse(window.switch.winfo_manager())
        window.stop()
        self.assertIsNone(window.palette)
        camera.return_value.release.assert_called_once()


class CalibrationTests(unittest.TestCase):
    def test_small_top_can_supply_the_only_visible_row_change(self):
        from check_angles import project
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        layout = project(0, 22, distance=37)
        self.assertEqual([f for f, _ in layout], ["B", "U"])
        detections = [(.9, corners) for _, corners in layout]
        probe = Probe()
        for start, state in [(0, SOLVED), (400, moved(SOLVED, "F"))]:
            frame = np.zeros((768, 432, 3), np.uint8)
            for face, corners in layout:
                cells = np.uint8([COLORS[c][::-1] for c in grids(state)[face]]).reshape(3, 3, 3)
                patch = cv2.resize(cells, (120, 120), interpolation=cv2.INTER_NEAREST)
                matrix = cv2.getPerspectiveTransform(SQUARE*40, corners)
                cv2.warpPerspective(patch, matrix, (432, 768), frame, borderMode=cv2.BORDER_TRANSPARENT)
            self.assertFalse(read_grids(frame, detections[1:], palette=palette))
            self.assertEqual(len(read_grids(frame, detections)), 1)
            faces = read_grids(frame, detections, palette=palette)
            self.assertEqual([f.stickers for f in faces], ["B"*9, grids(state)["U"]])
            for ms in range(start, start+400, 40):
                probe.step(ms, faces)
        self.assertEqual(probe.moves, ["F"])

    def test_small_side_needs_spacing_and_cannot_override_a_readable_pair(self):
        from check_angles import project
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        frame = np.full((768, 432, 3), COLORS["B"][::-1], np.uint8)
        compressed = [(.9, xy) for _, xy in project(0, 17, distance=37)]
        self.assertEqual(len(read_grids(frame, compressed, palette=palette)), 1)
        pair = [(.9, xy) for _, xy in project(45, 0)]
        extra = (1., dict(project(0, 22, distance=37))["U"])
        self.assertEqual(len(read_grids(frame, pair+[extra], palette=palette)), 2)

    def test_dim_magenta_cast_is_unknown_unless_it_matches_the_white_cap(self):
        colors = {f: [COLORS[f][::-1]]*9 for f in ORDER}
        patch = np.uint8([[160, 135, 159], [240, 205, 239]])
        self.assertEqual(Palette(colors).classify(patch).tolist(), [len(ORDER), ORDER.index("U")])
        colors["U"] = [patch[0]]*9
        self.assertEqual(Palette(colors).classify(patch[:1]).item(), ORDER.index("U"))

    def test_local_white_reference_resolves_orange_without_changing_palette(self):
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        saved = palette.centers.copy()
        for stickers in ("UUULLLBBB", "LLLRRRDDD"):
            cool = np.uint8(np.clip(image(stickers)*[1.27, 1, .78], 0, 255))
            labels = palette.stickers(cool, GUIDE)
            if "U" in stickers:
                self.assertEqual(labels, stickers)
            else:
                self.assertEqual(labels, "???RRRDDD")
        np.testing.assert_array_equal(saved, palette.centers)

    def test_angled_faces_require_enough_resolution_at_both_ends(self):
        from check_angles import project
        palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
        frame = np.full((768, 432, 3), COLORS["B"][::-1], np.uint8)
        narrow = dict(project(-18, 9))["L"]
        self.assertIsNone(read_face(frame, narrow))
        self.assertEqual(read_face(frame, narrow, palette=palette).stickers, "B"*9)
        self.assertIsNone(read_face(frame, .6*narrow, palette=palette))

    def test_dark_logo_and_glare_do_not_supply_the_center_color(self):
        scan = GuidedScan()
        start = grids(START)
        for k, face in enumerate(ORDER):
            frame = image(start[face])
            if face == "U":
                white = frame.copy()
                white[364:404, 196:236] = (20, 12, 15)
                frame = white
            if face == "R":
                red = frame.copy()
                red[364:404, 196:236] = 255
                frame = red
            for i in range(9):
                scan.auto(k*1000+i*45, frame, [(.9, GUIDE)])
        self.assertEqual(scan.scan, start)
        self.assertEqual(read_face(white, GUIDE, palette=scan.palette).stickers, start["U"])
        self.assertEqual(read_face(red, GUIDE, palette=scan.palette).stickers, start["R"])
        scan.select("U")
        for i in range(9):
            scan.auto(i*45, red, [(.9, GUIDE)])
        self.assertEqual(scan.face, "U")
        self.assertIsNone(scan.palette)

    def test_auto_scan_uses_sticker_edges_without_pose_model(self):
        scan = GuidedScan()
        start = grids(START)
        for k, face in enumerate(ORDER):
            for i in range(9):
                frame = image(start[face])
                scan.auto(k*1000+i*45, frame, [])
            self.assertIn(face, scan.readings)
        self.assertEqual(scan.scan, start)
        self.assertIsNotNone(scan.palette, scan.error)

    def test_auto_capture_follows_a_moving_face_in_any_corner_order(self):
        scan = GuidedScan()
        start = grids(START)
        for k, face in enumerate(ORDER):
            for i in range(9):
                corners = np.float32([[41, 128], [189, 122], [202, 254], [56, 267]]) + [i*6., i*4.]
                corners = np.float32(corners)
                matrix = cv2.getPerspectiveTransform(GUIDE, corners)
                frame = cv2.warpPerspective(image(start[face]), matrix, (432, 768))
                detected = [(0.9, np.roll(corners, (k+i)%4, axis=0))]
                scan.auto(k*1000+i*45, frame, detected)
            self.assertIn(face, scan.readings)
        self.assertEqual(scan.scan, start)
        self.assertIsNotNone(scan.palette, scan.error)

    def test_auto_capture_waits_through_wrong_center_and_missing_face(self):
        scan = GuidedScan()
        for i in range(12):
            scan.auto(i*45, image("B"*9), [(.9, GUIDE)])
        self.assertEqual(scan.blocked, [4])
        scan.auto(800, np.zeros_like(image("F"*9)), [])
        self.assertFalse(scan.recent)
        self.assertFalse(scan.readings)

    def test_scan_scramble_and_track_under_shadow(self):
        scan = GuidedScan()
        start = grids(START)
        for f in ORDER:
            self.assertEqual(scan.face, f)
            capture(scan, start[f])
        self.assertIsNotNone(scan.palette, scan.error)
        self.assertEqual(scan.scan, start)
        for face in start.values():
            grid = read_face(image(face, .72), GUIDE, palette=scan.palette)
            self.assertEqual(grid.stickers, face)
        probe = Probe(scan.scan)
        for i, state in enumerate([START, moved(START, "B'"), START]):
            faces = measured_faces(sample(0, state))
            for j in range(7):
                _, title, _ = probe.step((i*7+j)*40, faces)
        self.assertEqual(probe.moves, ["B'", "B"])
        self.assertEqual(title, "Back to start")

    def test_unsteady_stale_glare_and_wrong_center(self):
        scan = GuidedScan()
        with self.assertRaisesRegex(ValueError, "Hold still"):
            scan.capture(100)
        with self.assertRaisesRegex(ValueError, "green"):
            capture(scan, "R"*9)
        with self.assertRaisesRegex(ValueError, "Hold still"):
            scan.capture(1000)
        scan.select("F")
        for i in range(10):
            frame = image("F"*9)
            frame[290:320, 120:136] = 255
            scan.observe(i*45, frame)
        with self.assertRaisesRegex(ValueError, "amber dots"):
            scan.capture(410)
        self.assertFalse(scan.readings)

    def test_wrong_orientation_can_be_repaired_one_face_at_a_time(self):
        start = grids(START)
        scan = GuidedScan()
        for f in ORDER:
            capture(scan, start[f][::-1] if f == "R" else start[f])
        self.assertTrue(scan.error)
        self.assertIsNone(scan.palette)
        scan.select("R")
        capture(scan, start["R"])
        self.assertFalse(scan.error)
        self.assertEqual(scan.scan, start)

    def test_duplicate_center_rejected(self):
        samples = {f: [COLORS[f][::-1]]*9 for f in ORDER}
        samples["L"] = samples["R"]
        with self.assertRaisesRegex(ValueError, "red and orange"):
            Palette(samples)

    @unittest.skipUnless(os.environ.get("DISPLAY") and importlib.util.find_spec("tkinter"),
                         "Tk display unavailable")
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_guided_window(self, camera):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera.return_value.read.return_value = (True, image("F"*9))
        reader = Mock(return_value=[])
        reader.detect.return_value = []
        window = Window(root, reader, 0, guided=True)
        camera.assert_not_called()
        window.toggle()
        reader.assert_not_called()
        window.accept()
        self.assertFalse(window.automatic)
        window.elapsed = lambda: 425
        self.assertEqual(window.scan.face, "U")
        for f in "UFRBLD":
            window.scan.recent.clear()
            for i in range(9):
                window.scan.observe(i*50, image(f*9))
            window.accept()
        self.assertEqual(window.status["text"], "Review colors")
        window.retake(SimpleNamespace(x=24, y=548))
        self.assertEqual(window.scan.face, "F")
        for i in range(9):
            window.scan.observe(i*50, image("F"*9))
        window.accept()
        window.accept()
        self.assertIsNone(window.scan)
        self.assertIsNotNone(window.palette)
        window.stop()
        self.assertIsNone(window.palette)
        self.assertIsNone(window.probe)
        camera.return_value.release.assert_called_once()


class GripTests(unittest.TestCase):
    def test_flickering_cell_does_not_erase_clean_votes_or_supply_them(self):
        tracker = SettledTracker()
        for i in range(6):
            tracker.step(i*50, measured_faces(sample(0, SOLVED)))
        after = moved(SOLVED, "U")
        for i in range(6, 13):
            faces = measured_faces(sample(0, after))
            if i%3:
                faces[0].stickers = faces[0].stickers[:-1] + "B"
            tracker.step(i*50, faces)
            self.assertEqual(tracker.moves, ["U"] if i == 12 else [])

    def test_sticker_pattern_can_restore_grip_but_not_confirm_turn_alone(self):
        tracker = SettledTracker(grids(START))
        for i in range(16):
            state = START if i < 6 else moved(START, "R")
            faces = measured_faces(sample(0, state))
            for face in faces[1:]:
                face.stickers = face.stickers[:4]+"?"+face.stickers[5:]
            row = tracker.step(i*50, faces)
            if i == 5:
                self.assertTrue(row["pattern_grip"])
                self.assertTrue(tracker.locked)
            self.assertEqual(tracker.moves, [])
        for i in range(16, 22):
            tracker.step(i*50, measured_faces(sample(0, moved(START, "R"))))
        self.assertEqual(tracker.moves, ["R"])

    def test_requested_pair_is_adjacent_and_resolves_hidden_turn(self):
        from check_angles import show_pair
        from cubealong.geometry import NORMALS, dot
        tracker = SettledTracker()
        for i in range(5):
            tracker.step(i*40, measured_faces(sample(0, SOLVED)))
        after = moved(SOLVED, "F'")
        row = tracker.step(200, measured_faces(sample(0, after, one=True)))
        self.assertFalse(tracker.moves)
        anchor, other = row["reveal"]
        self.assertEqual(anchor, "F")
        self.assertEqual(dot(NORMALS[anchor], NORMALS[other]), 0)
        for i in range(6):
            tracker.step(600+i*40, show_pair(after, row["reveal"]))
        self.assertEqual(tracker.moves, ["F'"])

    def test_likely_turn_with_one_color_error_is_only_a_hint(self):
        probe = Probe()
        for i in range(6):
            probe.step(i*45, measured_faces(sample(0, SOLVED)))
        faces = measured_faces(sample(0, moved(SOLVED, "U")))
        faces[0].stickers = faces[0].stickers[:-1] + "B"
        for i in range(6, 20):
            row, _, hint = probe.step(i*45, faces)
        self.assertEqual(row["closest"], "U")
        self.assertIn("Possible white", hint)
        self.assertEqual(probe.moves, [])
        self.assertEqual(probe.state, SOLVED)
        for i in range(20, 25):
            probe.step(i*45, measured_faces(sample(0, moved(SOLVED, "U"))))
        self.assertEqual(probe.moves, ["U"])

    def test_partial_views_combine_but_never_double_count_a_sticker(self):
        tracker = SettledTracker()
        for i in range(5):
            tracker.step(i*40, measured_faces(sample(0, SOLVED)))

        def glimpse(exposed):
            visible = measured_faces(sample(0, moved(SOLVED, "U")))[:2]
            for j, face in enumerate(visible):
                # Only two cells of the changed row are visible at a time.
                row = face.stickers[:2]+"?" if j == exposed else "???"
                face.stickers = row + face.stickers[3:]
            return visible

        for i in range(5, 20):
            row = tracker.step(i*40, glimpse(0))
        self.assertEqual(row["possible"], ["U"])
        self.assertEqual(tracker.moves, [])
        for i in range(20, 30):
            tracker.step(i*40, glimpse(1))
        self.assertEqual(tracker.moves, ["U"])

    def test_single_center_keeps_multiple_explanations_and_never_commits(self):
        tracker = SettledTracker()
        for i in range(5):
            tracker.step(i*40, measured_faces(sample(0, SOLVED)))
        partial = measured_faces(sample(0, moved(SOLVED, "R"), one=True))
        for i in range(5, 25):
            reading = tracker.step(i*40, partial)
        self.assertIn("R", reading["possible"])
        self.assertGreater(len(reading["possible"]), 1)
        self.assertFalse(tracker.moves)

    def test_highlight_conflicting_cell_without_recoloring_it(self):
        from cubealong.faces import CENTERS
        from cubealong.probe import guidance, preview
        faces = measured_faces(sample(0, SOLVED))
        faces[1].stickers = "RRRRRRRBR"
        probe = Probe()
        row, _, _ = probe.step(0, faces)
        np.testing.assert_allclose(row["suspect"], [faces[1].project(CENTERS)[7]])
        self.assertIn("amber", guidance(row))
        preview(image("F"*9), faces, row["suspect"])
        self.assertEqual(faces[1].stickers[7], "B")
        self.assertFalse(probe.moves)

    def test_hidden_layer_with_two_centers_still_needs_clarification(self):
        tracker = SettledTracker()
        solved = measured_faces(sample(0, SOLVED))
        for i in range(6):
            tracker.step(i*45, solved)
        # A top-layer turn changes only the hidden top row on each visible
        # side. Twelve stickers and two good centers cannot resolve it.
        partial = measured_faces(sample(0, moved(SOLVED, "U")))[:2]
        for face in partial:
            face.stickers = "???" + face.stickers[3:]
        for i in range(6, 20):
            row = tracker.step(i*45, partial)
            self.assertTrue(row["ambiguous"])
            self.assertEqual(row["decision"], "uncertain")
        self.assertFalse(tracker.moves)
        reveal = measured_faces(sample(0, moved(SOLVED, "U")))
        for i in range(20, 30):
            tracker.step(i*45, reveal)
        self.assertEqual(tracker.moves, ["U"])

    def test_all_grips_and_outer_turns(self):
        for k, rot in enumerate(ROTATIONS):
            tracker = SettledTracker(grids(START))
            ms = 0
            for i, move in enumerate(TURNS):
                for state, grip in ((START, rot), (START, ROTATIONS[(k+i+3)%24]),
                                    (moved(START, move), rot), (START, rot)):
                    faces = view(state, grip)
                    for _ in range(4):
                        tracker.step(ms, faces)
                        ms += 45
                inverse = move if move.endswith("2") else move[0] if move.endswith("'") else move+"'"
                self.assertEqual(tracker.moves[2*i:], [move, inverse], (k, move))

    def test_missing_or_contradictory_centers_and_short_glimpse(self):
        tracker = SettledTracker()
        solved = measured_faces(sample(0, SOLVED))
        turn = measured_faces(sample(0, moved(SOLVED, "L")))
        for i in range(6):
            tracker.step(i*40, solved)
        self.assertTrue(tracker.locked)
        tracker.step(240, turn)
        tracker.step(280, turn)
        hidden = measured_faces(sample(0, moved(SOLVED, "L")))
        for face in hidden[1:]:
            face.stickers = face.stickers[:4]+"?"+face.stickers[5:]
        for i in range(8, 30):
            self.assertEqual(tracker.step(i*40, hidden)["decision"], "uncertain")
        self.assertEqual(tracker.step(1200, turn)["decision"], "provisional")
        for i in range(31, 45):
            tracker.step(i*40, solved)
        mixed = measured_faces(sample(0, SOLVED))
        mixed[1].stickers = "RRRRLRRRR"
        for i in range(45, 65):
            tracker.step(i*40, mixed)
        self.assertEqual(tracker.moves, [])

    def test_no_guess_after_two_changes_and_recover(self):
        tracker = SettledTracker()
        for i in range(6):
            tracker.step(i*40, measured_faces(sample(0, SOLVED)))
        wrong = measured_faces(sample(0, moved(moved(SOLVED, "R"), "U")))
        for i in range(6, 50):
            sample_row = tracker.step(i*40, wrong)
        self.assertEqual(sample_row["decision"], "rescan")
        self.assertFalse(tracker.moves)
        for i in range(50, 58):
            sample_row = tracker.step(i*40, measured_faces(sample(0, SOLVED)))
        self.assertEqual(sample_row["decision"], "ready")
        self.assertFalse(tracker.moves)
