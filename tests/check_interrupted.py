"""Try every ordered pair on different faces with a brief loss of all visible centers."""

import argparse
from collections import Counter
from itertools import product

from check_angles import grids, project
from cubealong.estimation import StateTracker, sticker_map
from cubealong.faces import Face
from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.temporal import TemporalTracker


def trial(start, first, second, *, hidden=False, estimate=False):
    tracker = (StateTracker if estimate else TemporalTracker)(grids(start))
    middle = moved(start, first)
    end = moved(middle, second)
    layout = project(30, 30, focal=614.4)
    for i, state in enumerate([start]*6 + [middle]*4 + [end]*8):
        cells = grids(state)
        if 6 <= i < 10:
            cells = {f: row[:4]+"?"+row[5:] for f, row in cells.items()}
            if hidden:
                cells = {}
        tracker.step(i*40, [Face(.95, xy, cells[f]) for f, xy in layout if f in cells])
        if i < 10 and (tracker.moves or sticker_map(tracker.state) != start):
            return "early"
    if estimate and not tracker.moves and sticker_map(tracker.state) != start:
        return "state only" if sticker_map(tracker.state) == end else "wrong state"
    if tracker.moves == [first, second]:
        return "exact"
    return "other estimate" if tracker.moves else "withheld"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    scrambled = moved(moved(moved(SOLVED, "U"), "R"), "F'")
    for hidden in (False, True):
        counts = Counter(trial(start, first, second, hidden=hidden, estimate=args.estimate)
                         for start, first, second in product((SOLVED, scrambled), TURNS, TURNS)
                         if first[0] != second[0])
        print("Intermediate hidden" if hidden else "Centers missing", dict(counts))
