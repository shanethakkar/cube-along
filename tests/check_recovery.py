"""Inject independent 333 ms gaps every five seconds in the frame-indexed clip."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

from cubealong.geometry import moved
from cubealong.tracking import load_grids, measured_faces, starting_cube, Tracker

CLIP = Path("local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a")


def probe(tracker, rows):
    # At 120 fps with stride four, drop ten observations and allow two
    # seconds after the cover lifts to return to a ready decision.
    for i, row in enumerate(rows):
        sample = tracker.step(row["frame"], [] if i < 10 else measured_faces(row))
        if sample["decision"] == "rescan":
            return "rescan", None
        if sample["decision"] == "ready":
            if i < 10:
                raise AssertionError("Reported ready under cover")
            return row["frame"], tracker.confirmations.events
    return "paused", None


def check(path):
    header, rows = load_grids(path)
    if header["stride"] != 4 or header["fps"] != 120:
        raise ValueError("Use the frame-indexed clip with stride four")
    scramble = json.loads((CLIP/"scramble.json").read_text())["scramble"]["moves"]
    tracker = Tracker(120, scramble)
    attempts = {}
    for i, row in enumerate(rows):
        if i and i % 150 == 0 and i+70 <= len(rows):
            attempts[row["frame"]] = probe(deepcopy(tracker), rows[i:i+70])
        tracker.step(row["frame"], measured_faces(row))

    reference = json.loads((CLIP/"clip_ble_ground_truth.json").read_text())
    if header["sha256"] != reference["clip"]["sha256"]:
        raise ValueError("Wrong recording")
    counts = Counter()
    for start, (frame, events) in attempts.items():
        if events is None:
            outcome = frame
        else:
            actual = predicted = starting_cube(scramble)
            for event in events:
                predicted = moved(predicted, event["move"])
            near_turn = False
            for event in reference["moves"]:
                if event["frame"] <= frame:
                    actual = moved(actual, event["move"])
                if -8 <= frame - event["frame"] <= 18:
                    near_turn = True
            # Onsets are estimates, and a turning layer may still be in flight.
            outcome = "near turn" if near_turn else ("correct" if actual == predicted else "wrong")
        print(start, frame, outcome)
        counts[outcome] += 1
    print(dict(counts))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
