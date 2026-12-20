from contextlib import chdir
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from cubealong.demo import BACKGROUND, generate, render
from cubealong.evaluate import evaluate, replay, score, summarize, validate
from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.tracker import Calibration, Event, Tracker
from cubealong.video import Frame, WIDTH, frames


class GeometryTests(unittest.TestCase):
    def test_player_right_moves_green_front_column_to_top(self):
        state = moved(SOLVED, "R")
        for z in (-1, 0, 1):
            self.assertEqual(state[1, 1.5, z], "F")
        self.assertEqual(state[1.5, 0, 0], "R")
        self.assertEqual(state[-1, 1.5, 0], "U")

    def test_all_moves_permute_stickers(self):
        for move in TURNS:
            with self.subTest(move=move):
                state = moved(SOLVED, move)
                self.assertEqual(state.keys(), SOLVED.keys())
                for _ in range(3):
                    state = moved(state, move)
                self.assertEqual(state, SOLVED)

    def test_camera_sees_player_right_on_image_left(self):
        camera = Calibration(0, 0)
        offsets = dict(camera.samples())
        self.assertLess(offsets[1, 0, -1.5], offsets[-1, 0, -1.5])
        self.assertNotIn((0, 0, 1.5), offsets)


class TrackerTests(unittest.TestCase):
    def test_mirrored_pixels_preserve_turn_direction(self):
        tracker = Tracker(Calibration(30, 28, mirrored=True))
        events = []
        for i, state in enumerate((SOLVED, moved(SOLVED, "R'"), SOLVED)):
            image = render(state, (30, 28))
            stride = WIDTH * 3
            flipped = b"".join(image[j:j+3] for row in range(0, len(image), stride)
                               for j in range(row+stride-3, row-1, -3))
            for t in range(0, 600, 100):
                events.extend(tracker.observe(Frame(600*i+t, flipped)))
        self.assertEqual(events, [Event(800, "turn", "R'"), Event(1400, "turn", "R")])

    def test_one_frame_occlusion_is_ambiguous_head_on(self):
        tracker = Tracker(Calibration(0, 0))
        image = render(SOLVED, (0, 0))
        events = []
        for i, rgb in enumerate([image]*4 + [BACKGROUND] + [image]*6):
            events.extend(tracker.observe(Frame(i*100, rgb)))
        self.assertEqual(events, [Event(700, "uncertain")])

    def test_held_partial_turn_does_not_count(self):
        tracker = Tracker(Calibration(30, 28))
        rest = render(SOLVED, (30, 28))
        halfway = render(SOLVED, (30, 28), "R", 0.5)
        events = []
        for i, rgb in enumerate([rest]*4 + [halfway]*6 + [rest]*4):
            events.extend(tracker.observe(Frame(i*100, rgb)))
        self.assertFalse(any(e.kind == "turn" for e in events))
        self.assertEqual(tracker.state, SOLVED)


class ScoringTests(unittest.TestCase):
    def test_duplicate_early_late_and_wrong_predictions(self):
        labels = [{"ms": 100, "move": "R"}, {"ms": 900, "move": "F"}]
        predictions = [Event(t, "turn", m) for t, m in
                       [(99, "R"), (150, "R'"), (200, "R"), (201, "R"), (1401, "F")]]
        results = score(labels, predictions)
        self.assertEqual(results["delays_ms"], [100])
        self.assertEqual(results["missed"], labels[1:])
        self.assertEqual(len(results["extra"]), 4)

    def test_empty_denominators(self):
        totals = summarize([score([], [])])
        self.assertIsNone(totals["precision"])
        self.assertIsNone(totals["recall"])
        self.assertEqual(summarize([score([], [Event(200, "turn", "R")])])["extra"], 1)

    def test_invalid_inputs(self):
        session = {"video": "x", "angle": "front", "calibration": {"yaw": 0, "elevation": 0}}
        for turns in (None, [{"ms": -1, "move": "R"}], [{"ms": 1, "move": "X"}],
                      [{"ms": 100, "move": "U"}]*2):
            with self.assertRaises(ValueError):
                validate(dict(session, turns=turns))


class ReplayTests(unittest.TestCase):
    def test_variable_rate_and_early_close(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "variable rate.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=80x128:rate=10:duration=1",
                            "-vf", "select='eq(n,0)+eq(n,2)+eq(n,7)'", "-fps_mode",
                            "vfr", "-c:v", "ffv1", str(path)], check=True)
            self.assertEqual([f.ms for f in frames(path)], [0, 200, 700])
            self.assertEqual(replay(path)[0]["max_gap_ms"], 500)
            stream = frames(path)
            next(stream)
            stream.close()

    def test_bad_video_fails(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.mkv"
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "decoding failed"):
                replay(path)

    def test_end_to_end_and_label_isolation(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            manifest = generate()
            report = evaluate(manifest)
            self.assertEqual(report["total"]["matched"], 11)
            self.assertEqual(report["total"]["extra"], 0)
            self.assertEqual(report["angles"]["front"]["missed"], 1)
            for session in report["sessions"]:
                events = session["events"]
                self.assertEqual(session["frames"], 60)
                self.assertEqual([e["move"] for e in events[:4]], ["R", "R'", "y", "y'"])
                self.assertEqual(events[4]["kind"], "uncertain")
                if session["angle"] == "front":
                    self.assertEqual(session["status"], "uncertain")
                else:
                    self.assertEqual([e["kind"] for e in events[5:]], ["recovered", "turn"])
                    self.assertEqual(events[-1]["move"], "B")
            sessions = json.loads(manifest.read_text())
            sessions[0]["turns"] = [{"ms": 1400, "move": "U", "prompt": "D"}]
            manifest.write_text(json.dumps(sessions[:1]))
            changed = evaluate(manifest)["sessions"][0]
            self.assertEqual(changed["events"], report["sessions"][0]["events"])
            self.assertEqual(len(changed["score"]["matched"]), 0)
            sessions[0]["turns"][0]["ms"] = 7000
            manifest.write_text(json.dumps(sessions[:1]))
            with self.assertRaisesRegex(ValueError, "past"):
                evaluate(manifest)
