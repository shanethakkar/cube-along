"""Live comparison with synthetic camera measurements and no camera or weights."""

import importlib.util
import json
import os
import unittest
from unittest.mock import Mock, patch

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import numpy as np

from cubealong.comparison_panel import comparison_basis, grip_label
from cubealong.geometry import NORMALS, SOLVED, moved
from cubealong.live import LiveRecovery, history_indices
from cubealong.model_view import PLAYER, PRESENTATION
from cubealong.probe import Window
from cubealong.tracking import initial_state
from test_intelligence import faces

FRAME = np.zeros((768, 432, 3), np.uint8)
RIGHT = np.eye(12)[0]


class LiveTests(unittest.TestCase):
    def test_player_and_camera_agree_on_physical_right(self):
        player = comparison_basis(PLAYER, False)
        camera = comparison_basis(PLAYER, True)
        np.testing.assert_allclose(player, PRESENTATION)
        for face, sign in (("R", 1), ("L", -1)):
            self.assertGreater(sign*(player @ NORMALS[face])[0], 0)
            self.assertLess(sign*(camera @ NORMALS[face])[0], 0)

    def test_irregular_crops_match_replay_and_reset_after_stall(self):
        models = Mock(return_value=(.9, RIGHT))
        live = LiveRecovery(models, rapid=False)
        times = np.array([0, 12, 44, 120, 150, 242, 302, 380])
        for ms in times:
            live.step(ms, FRAME, [])
        stamps, crops = models.call_args.args
        self.assertEqual(crops.shape, (6, 64, 64, 3))
        for k in (8, 10):
            latest = stamps[history_indices(stamps, k, latest=True)]
            np.testing.assert_array_equal(latest, times[history_indices(times, k)[-1:]])
        self.assertEqual(live.step(850, FRAME, [])["mode"], "partial")
        np.testing.assert_array_equal(models.call_args.args[0], [850])
        self.assertTrue(live.search.gate.armed)

    def test_observed_top_turn_overrides_wrong_right_turn_proposal(self):
        models = Mock(side_effect=[(a, RIGHT) for a in [.9, .9]+[0.]*7])
        live = LiveRecovery(models)
        live.step(0, FRAME, [])
        live.step(34, FRAME, [])
        np.testing.assert_array_equal(live.search.states[0], initial_state(["R"]))
        np.testing.assert_array_equal(live.search.anchor, initial_state([]))
        for i in range(2, 9):
            info = live.step(34*i, FRAME, faces(moved(SOLVED, "U'")))
        np.testing.assert_array_equal(live.search.anchor, initial_state(["U'"]))
        self.assertEqual(info["changes"], 1)
        self.assertEqual(info["status"], "consistent")
        json.dumps(info)

    def test_ambiguous_view_and_lost_grip_hold_last_supported_layout(self):
        live = LiveRecovery(lambda times, crops: (.9, RIGHT))
        live.step(0, FRAME, faces(SOLVED))
        for i in range(1, 8):
            info = live.step(i*40, FRAME, faces(moved(SOLVED, "R"), one=True))
            self.assertEqual(info["status"], "partial")
            self.assertFalse(info["updated"])
        self.assertEqual(live.step(700, FRAME, [])["status"], "lost")
        self.assertIn("Grip lost", grip_label(live.view, 700))
        np.testing.assert_array_equal(live.search.anchor, initial_state([]))


@unittest.skipUnless(os.environ.get("DISPLAY") and importlib.util.find_spec("tkinter"), "Needs Tk display")
class ComparisonTests(unittest.TestCase):
    @patch("cubealong.probe.cube_grids")
    @patch("cubealong.probe.cv2.VideoCapture")
    def test_same_input_independent_search_and_fresh_restart(self, camera, grids):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        camera.return_value.read.return_value = True, FRAME
        reader = Mock()
        reader.detect.return_value = []
        models = Mock(return_value=(0., RIGHT))
        win = Window(root, reader, 0, models=models)
        self.addCleanup(win.stop)
        camera.assert_not_called()
        win.elapsed = Mock(side_effect=range(0, 2000, 40))
        win.toggle()
        self.assertTrue(win.rotate)
        self.assertIsNone(win.recording)
        self.assertEqual(str(win.record["state"]), "disabled")
        models.assert_not_called()
        win.scan.palette = Mock(white=np.float32([245, 190, 160]))
        win.accept()
        live = win.comparison
        live.step = Mock(wraps=live.step)
        sample = dict(decision="rescan", faces=2, visible=13, view="Colors disagree")
        win.probe.step = Mock(return_value=(sample, "State unclear", "Restart"))
        reader.detect.return_value = [(1., f.corners) for f in faces(SOLVED)[:2]]
        win.recording = Mock()
        for _ in range(7):
            root.after_cancel(win.timer)
            grids.return_value = faces(moved(SOLVED, "U"))
            win.tick()
            ms, observed, image = win.probe.step.call_args.args
            t, frame, measured = live.step.call_args.args
            self.assertEqual(ms, t)
            self.assertIs(image, frame)
            self.assertIs(observed, measured)
        self.assertEqual(grids.call_count, 7)
        log = win.recording.write.call_args.args[2]["comparison"]
        self.assertEqual(json.loads(json.dumps(log))["changes"], 1)
        self.assertGreater(log["differences"], 0)
        display = log["display"]
        self.assertFalse(display["guesses"] or display["camera"] or display["held"])
        self.assertEqual(len(log["outlines"]), 2)
        self.assertTrue(log["cool"])
        self.assertGreater(log["processing_ms"], 0)
        self.assertIsNone(display["original_layer"])
        self.assertEqual(len(display["original"]), 54)
        self.assertEqual(len(display["experimental"]), 54)
        self.assertEqual(display["differences"], log["differences"])
        self.assertEqual(np.shape(display["rotation"]), (3, 3))
        self.assertFalse(log["tentative"])
        self.assertFalse(win.probe.moves)
        np.testing.assert_array_equal(live.search.anchor, initial_state(["U"]))
        self.assertTrue(all(win.panel.photos))
        disputed = dict(log, disputed=True, stale=True)
        win.panel.update(win.probe.tracker, live, ms, dict(sample, comparison=disputed), recording=True)
        self.assertEqual(win.panel.canvas.itemcget(win.panel.notes[1], "text"), "Layout lost")
        self.assertTrue(disputed["display"]["muted"])
        self.assertFalse(log["display"]["muted"])
        win.probe.tracker.locked = True
        win.probe.model.layer = ("U", .3)
        sample["decision"] = "uncertain"
        root.after_cancel(win.timer)
        win.tick()
        display = win.recording.write.call_args.args[2]["comparison"]["display"]
        self.assertEqual(display["original_layer"], dict(move="U", degrees=27))
        self.assertEqual(win.panel.keys[0][2], ("U", .3))
        self.assertIsNone(display["experimental_layer"])
        self.assertFalse(win.probe.moves)
        win.panel.buttons[1].invoke()
        win.panel.buttons[2].invoke()
        self.assertTrue(win.panel.camera and win.panel.guesses)
        root.after_cancel(win.timer)
        win.tick()
        self.assertIn("Guesses", win.panel.canvas.itemcget(win.panel.summary, "text"))
        display = win.recording.write.call_args.args[2]["comparison"]["display"]
        self.assertTrue(display["guesses"] and display["camera"])
        self.assertIsNone(display["original_layer"])
        win.recording = None
        win.stop()
        self.assertIsNone(win.comparison)
        self.assertFalse(win.panel.guesses)
        self.assertFalse(any(win.panel.photos))
        win.toggle()
        win.scan.palette = Mock()
        win.accept()
        self.assertFalse(win.comparison.frames)
        self.assertFalse(win.comparison.cool)
        self.assertEqual(win.comparison.changes, 0)
        self.assertIsNone(win.recording)
