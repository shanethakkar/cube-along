"""Camera-only inputs stay separate from automatic training targets."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import numpy as np

from check_public_windows import trials
from cubealong.geometry import SOLVED
from cubealong.settled import observation
from cubealong.teacher import DEV, TEST, TRAIN, clock_costs, offsets, outline, register, states_after
from cubealong.tracking import initial_state
from test_intelligence import faces
from test_tracking import sample


class TeacherTests(unittest.TestCase):
    def test_fixed_split_and_wrong_turn(self):
        self.assertEqual(len(set(TRAIN+DEV+TEST)), 19)
        states = states_after(initial_state([]), ["R", "U'", "U"])
        np.testing.assert_array_equal(states[-1], initial_state(["R"]))
        self.assertFalse(np.array_equal(states[2], initial_state(["R", "U"])))
        with self.assertRaises(ValueError):
            states_after(states[0], [""])

    def test_timing_with_truncated_end_and_without_evidence(self):
        times = np.arange(0, 12500, 20)
        events = np.arange(0, 15800, 500)
        states = np.searchsorted(events+1200, times, side="right")
        errors = (states[:, None] != np.arange(len(events)+1))*4
        clock = offsets(times, events, errors)
        self.assertTrue(clock["trusted"])
        self.assertEqual(clock["offset"], 1200)
        self.assertFalse(offsets(times, events, errors*0)["trusted"])
        errors[300:] = np.roll(errors[300:], 20, axis=0)
        self.assertFalse(offsets(times, events, errors)["trusted"])

    def test_masks_unknown_and_disputed_pixels_and_rejects_ambiguous_view(self):
        pair = faces(SOLVED)[:2]
        pair[0].stickers = "R?"+pair[0].stickers[2:]
        _, pose, fits = observation(pair)
        state = initial_state([])
        labels = outline((pose, fits), state)
        self.assertEqual(labels[0]["labels"][:2], "??")
        self.assertEqual(clock_costs([(pose, fits)], state[None])[0, 0], 1)
        self.assertFalse(outline(observation(pair[:1])[1:], state))
        row = sample(0, SOLVED)
        for f in row["faces"]:
            f["projected"] = True
        self.assertEqual(register([row]), [None])

    def test_short_windows_exclude_turns_outside_video_and_crowded_edges(self):
        times = np.arange(0, 2000, 33)
        events = np.array([-200, 400, 500, 1500, 2250])
        self.assertEqual([i for i, _, _ in trials(times, events, 1)], [3])
        self.assertIn(1, [i for i, _, _ in trials(times, events, 2)])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install training dependencies")
class ActivityTests(unittest.TestCase):
    def test_recent_labels_and_causal_padding(self):
        from cubealong.activity import targets, windows
        self.assertEqual(targets(np.array([98, 100, 233, 234]), [100]).tolist(),
                         [False, True, True, False])
        self.assertEqual(windows(3, 3).tolist(), [[0, 0, 0], [0, 0, 1], [0, 1, 2]])

    def test_center_needs_repetition_and_quiet_frames(self):
        from cubealong.activity import centers
        pair = faces(SOLVED)[:2]
        pair[1].votes = np.zeros((9, 6))
        pair[1].stickers = "RRRR?RRRR"
        prob = np.zeros((192, 108, 7), np.float32)
        prob[:, :, 1] = 1.
        current, history = centers(pair, prob, (768, 432), 0., [])
        self.assertIs(current, pair)
        self.assertTrue(history)
        self.assertEqual(centers(pair, prob, (768, 432), .8, history)[1], [])
        recovered, _ = centers(pair, prob, (768, 432), .05, history)
        self.assertEqual(recovered[1].stickers, "R"*9)
        self.assertEqual(pair[1].stickers[4], "?")
        pair[0].projected = True
        self.assertIs(centers(pair, prob, (768, 432), 0., history)[0], pair)

    def test_training_isolated_from_scoring_and_other_sessions(self):
        import torch
        from cubealong.activity import Activity, samples, score
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key in DEV:
                d = root/key
                d.mkdir()
                (d/"report.json").write_text(json.dumps(dict(capture=key, role="evaluation", sha256=key)))
                np.savez(d/"sequence.npz", sha256=key, images=np.zeros((2, 64, 64, 3), np.uint8),
                         times=[0, 33], events=[30])
            _, indices, labels, _ = samples(root, DEV, 3, "cpu")
            self.assertEqual(indices[2].tolist(), [2, 2, 2])
            self.assertEqual(labels.tolist(), [False, True]*3)
            torch.save(dict(history=3, model=Activity(3).state_dict(), videos=DEV), root/"test.pt")
            with self.assertRaisesRegex(ValueError, "overlap"):
                score(root, DEV, root/"test.pt", "cpu")
