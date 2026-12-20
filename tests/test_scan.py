"""Physical reachability and player-oriented face grids, independent of vision."""

import random
import unittest

from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.scan import TOP, face_points, piece_points, read_scan


def grids(state):
    return {face: "".join(state[p] for p in face_points(face)) for face in TOP}


class ScanTests(unittest.TestCase):
    def test_right_turn_orientation(self):
        # With white up, green front, red right, the right column of green
        # travels to the right column of white. Blue's left column turns white.
        scan = dict(U="UUFUUFUUF", R="RRRRRRRRR", F="FFDFFDFFD",
                    D="DDBDDBDDB", L="LLLLLLLLL", B="UBBUBBUBB")
        self.assertEqual(read_scan(scan), moved(SOLVED, "R"))

    def test_scrambled_states(self):
        state = SOLVED
        rng = random.Random(17)
        for _ in range(200):
            state = moved(state, rng.choice(TURNS))
            self.assertEqual(read_scan(grids(state)), state)

    def test_impossible_orientation(self):
        for piece, error in [("UF", "edge flip"), ("URF", "corner twist")]:
            state = SOLVED.copy()
            state.update(zip(piece_points(piece), piece[1:]+piece[:1]))
            with self.assertRaisesRegex(ValueError, error):
                read_scan(grids(state))

    def test_swap_and_reflection(self):
        state = SOLVED.copy()
        state.update(zip(piece_points("UF"), "UR"))
        state.update(zip(piece_points("UR"), "UF"))
        with self.assertRaisesRegex(ValueError, "swap"):
            read_scan(grids(state))
        state = SOLVED.copy()
        state.update(zip(piece_points("URF"), "UFR"))
        with self.assertRaisesRegex(ValueError, "Impossible piece"):
            read_scan(grids(state))

    def test_rescan_missing_bad_center_and_color_count(self):
        for face in ["?????????", "FFFFRFFFF", "FFF", None]:
            with self.assertRaisesRegex(ValueError, "Rescan F"):
                read_scan(dict(grids(SOLVED), F=face))
        with self.assertRaisesRegex(ValueError, "nine stickers"):
            read_scan(dict(grids(SOLVED), F="FFUFFFFFF"))
        with self.assertRaisesRegex(ValueError, "six faces"):
            read_scan({})
