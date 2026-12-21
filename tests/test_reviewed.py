"""Reproduce partial sticker reads and independent interval scoring without a webcam."""

import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "cv2", "PIL")):
    raise unittest.SkipTest("Install tracking dependencies")

import cv2
import numpy as np

from check_reviewed import replay, score
from cubealong.geometry import SOLVED, moved
from cubealong.surface import practice_grids, read
from test_intelligence import faces
from test_tracking import sample


class ReviewTests(unittest.TestCase):
    def test_overlapping_windows_cannot_credit_the_same_move_twice(self):
        window = dict(start_ms=0, end_ms=1200, action="R", settled_ms=500)
        with self.assertRaises(ValueError):
            score([(500, "R")], [window, window], 1200)

    def test_score_counts_extra_wrong_late_hidden_and_unreviewed_separately(self):
        windows = [dict(start_ms=1000*i, end_ms=1000*i+1000, action=move, settled_ms=1000*i+200)
                   for i, move in enumerate(["hold", "regrip", "F", "R", "L", "D2", "unclear"])]
        found = [(800, "L"), (1000, "B"), (2900, "F"), (3500, "R'"), (5200, "D"),
                 (5400, "D"), (6400, "R"), (7100, "L")]
        counts, delays = score(found, windows, 8000)
        self.assertEqual((counts["turns"], counts["exact"], counts["incorrect"], counts["missed"]),
                         (4, 1, 2, 1))
        self.assertEqual((counts["false_on_hold"], counts["false_on_regrip"]), (1, 1))
        self.assertEqual((counts["exact_by_500ms"], counts["unscored_moves"]), (0, 2))
        self.assertEqual(delays, [700])

    def test_continuous_replay_never_reads_suggested_red(self):
        rows = [dict(sample(i, SOLVED if i < 8 else moved(SOLVED, "F")), ms=i*40, flow=None,
                     requested="R", estimates=["R"], phase=i) for i in range(19)]
        for method in ("state", "settled", "temporal"):
            commits, last = replay(rows, None, method)
            self.assertEqual([m for _, m in commits], ["F"])
            self.assertEqual(last, 720)
            blank = [dict(r, faces=[]) for r in rows]
            self.assertEqual(replay(blank, None, method)[0], [])

    def test_partial_edge_recovered_without_using_a_projected_neighbor(self):
        box, predicted = faces(SOLVED)[:2]
        predicted.projected = True
        box.stickers = "???FFFFFF"
        hsv = np.zeros((9, 25, 3), np.uint8)
        hsv[3:] = (68, 220, 180)
        hsv[:3, :13] = (112, 215, 171)
        patches = [cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]
        result, = read([box], [box], patches, practice=True)
        self.assertEqual(result.stickers, "BBBFFFFFF")
        self.assertEqual(box.stickers, "???FFFFFF")
        self.assertFalse(practice_grids(np.zeros((768, 432, 3), np.uint8), [predicted], [box]))

    def test_ambiguous_orange_and_shaded_finger(self):
        box = faces(SOLVED)[0]
        box.stickers = "???UUUUUU"
        hsv = np.full((9, 25, 3), (110, 33, 131), np.uint8)
        hsv[:3] = (5, 215, 182)
        hsv[3] = (155, 61, 151)
        patches = [cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]
        result, = read([box], [box], patches, practice=True)
        self.assertEqual(result.stickers, "????UUUUU")
        box.stickers = "???RRRRRR"
        hsv[3:] = (176, 230, 167)
        result, = read([box], [box], [cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)], practice=True)
        self.assertEqual(result.stickers, "LLLRRRRRR")
