"""Synthetic and split checks for offline prediction and provisional recovery."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import numpy as np

from cubealong.corner_marks import MARKS, rigid_faces
from cubealong.geometry import SOLVED, moved
from cubealong.recovery import QUARTERS, Recovery, readings
from cubealong.teacher import DEV, FRESH, TEST, TRAIN, states_after
from cubealong.tracking import ACTIONS, initial_state
from test_intelligence import faces


class CornerTests(unittest.TestCase):
    def test_rigid_labels_and_split(self):
        self.assertEqual(len(set(TRAIN+DEV+TEST+FRESH)), 22)
        self.assertEqual(set(key for key, _, _ in MARKS), set(TRAIN))
        for key, index, marks in MARKS:
            with self.subTest(key=key, index=index):
                quads, pose = rigid_faces(marks, (768, 432))
                self.assertLessEqual(pose.error, 6.5)
                self.assertEqual(len(quads), 3 if len(marks) == 14 else 2)
                np.testing.assert_allclose(quads[0, :2], quads[1, 1::-1], atol=1e-5)
                self.assertAlmostEqual(np.linalg.det(pose.rotation), 1.)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Recovery(initial_state([]))
        self.right = initial_state(["R"])
        self.top = initial_state(["U'"])
        self.proposal = np.zeros(12)
        self.proposal[0] = 1.

    def test_ambiguous_and_carried_grids_never_verify(self):
        hidden = faces(moved(SOLVED, "R"), one=True)
        ambiguous = readings(hidden)
        self.assertEqual(len(ambiguous), 4)
        hidden[0].projected = True
        self.assertFalse(len(readings(hidden)))
        for i in range(10):
            self.assertIsNone(self.tracker.step(33*i, ambiguous, self.proposal if not i else None))
        np.testing.assert_array_equal(self.tracker.anchor, initial_state([]))

    def test_wrong_layer_prior_loses_to_camera(self):
        self.assertIsNone(self.tracker.step(0, [], self.proposal))
        np.testing.assert_array_equal(self.tracker.states[0], self.right)
        view = readings(faces(moved(SOLVED, "U'")))
        changes = [self.tracker.step(ms, view) for ms in (33, 66, 99, 132)]
        changes = [s for s in changes if s is not None]
        self.assertEqual(len(changes), 1)
        np.testing.assert_array_equal(changes[0], self.top)

    def test_missed_trigger_and_two_quick_turns(self):
        for i in range(5):
            self.tracker.step(i*34, self.right[None])
        np.testing.assert_array_equal(self.tracker.anchor, self.right)
        self.tracker.step(300, [], self.proposal)
        self.tracker.step(450, [], self.proposal)
        end = initial_state(["R", "F", "L'"])
        for i in range(6):
            self.tracker.step(500+i*34, end[None])
        np.testing.assert_array_equal(self.tracker.anchor, end)

    def test_revise_a_provisional_update_at_camera_cadence(self):
        for i in range(3):
            first = self.tracker.step(34*i, self.right[None], self.proposal if i == 0 else None)
        np.testing.assert_array_equal(first, self.right)
        revised = []
        for i in range(3, 10):
            update = self.tracker.step(i*34, self.top[None])
            if update is not None:
                self.assertTrue(self.tracker.revised)
                revised.append(update)
        self.assertEqual(len(revised), 1)
        np.testing.assert_array_equal(revised[0], self.top)
        np.testing.assert_array_equal(first, self.right)

    def test_time_order_and_beam_bound(self):
        with self.assertRaises(ValueError):
            Recovery(self.right, width=1)
        tracker = Recovery(self.right, width=12)
        for i in range(6):
            self.assertIsNone(tracker.step(i*50, [], self.proposal))
            self.assertEqual(len({s.tobytes() for s in tracker.states}), 12)
        with self.assertRaises(ValueError):
            tracker.step(250, [])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install training dependencies")
class TurnTests(unittest.TestCase):
    def test_labels_preserve_face_and_direction(self):
        from cubealong.turns import identities
        names = [ACTIONS[i] for i in QUARTERS]
        self.assertEqual(names, [face+suffix for face in "RLUDFB" for suffix in ("", "'")])
        start = initial_state(["B", "D"])
        np.testing.assert_array_equal(identities(states_after(start, names)), np.arange(12))
        with self.assertRaises(ValueError):
            identities(states_after(start, ["R2"]))

    def test_timing_does_not_match_the_same_turn_twice(self):
        from cubealong.turns import match_events, triggers
        times = np.arange(9)*33
        prob = np.array([0, .6, .7, .8, .2, .6, .8, .9, .9])
        self.assertEqual(list(triggers(times, prob)), [2, 6])
        self.assertEqual(list(match_events(times, [2, 6], [125])), [(2, 0)])
        self.assertEqual(list(match_events(times, [2, 6], [215])), [(6, 0)])

    def test_solved_review_shows_front_and_opposite_faces(self):
        from review_continuous import pictures
        from cubealong.geometry import COLORS
        front, back = pictures(initial_state([]).tobytes())
        for image, left, right in [(front, "F", "R"), (back, "B", "L")]:
            for x, face in ((.32, left), (.70, right)):
                pixel = image.getpixel((int(image.width*x), int(image.height*.57)))
                np.testing.assert_allclose(pixel, COLORS[face], rtol=.12)

    def test_scoring_distinguishes_clock_margin_from_exact_time(self):
        from check_continuous import assess
        states = states_after(initial_state([]), ["R", "U"])
        times = np.arange(0, 1000, 50)
        events = np.array([200, 350])
        layouts = states[np.searchsorted(events, times, side="right")]
        updates = [(3, states[1], False), (14, states[2], True)]
        result = assess(times, layouts, updates, events, states)
        self.assertEqual(result["endpoints"], 1)
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["at_time"], 1)
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["revisions"], 1)

    def test_predict_without_labels_and_block_train_overlap(self):
        import torch
        from cubealong.activity import Activity
        from cubealong.turns import TurnNet, predictions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(dict(model=TurnNet().state_dict(), videos=["train"], counts=[1]*12), root/"turn")
            torch.save(dict(model=Activity(8).state_dict(), videos=["other"], history=8), root/"gate")
            for name in ("valid", "train", "other"):
                (root/name).mkdir()
                np.savez(root/name/"sequence.npz", sha256=name, images=np.zeros((3, 64, 64, 3), np.uint8))
                output = predictions(root, [name], root/"turn", root/"gate", "cpu")
                if name == "valid":
                    _, _, probs, motion, _ = next(output)
                    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
                    self.assertEqual(motion.shape, (3,))
                else:
                    with self.assertRaises(ValueError):
                        next(output)
