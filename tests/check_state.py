"""Score final 54-sticker layouts separately from exact move histories."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from check_settled import trials
from cubealong.estimation import StateTracker, sticker_map
from cubealong.geometry import moved
from cubealong.motion import Flow
from cubealong.scan import read_scan
from cubealong.temporal import TemporalTracker
from cubealong.tracking import measured_faces


def check(path, length, tracker_type):
    counts = Counter()
    delays = []
    for _, scan, rows, events in trials(path, length):
        tracker = tracker_type(scan)
        observations = []
        for row in rows:
            flow = Flow(**row["flow"]) if row.get("flow") else None
            sample = tracker.step(row["frame"]*1000/120, measured_faces(row), flow)
            observations.append((row["frame"], tracker.locked, sticker_map(tracker.state)))
            if sample["decision"] == "rescan":
                break

        # Only the scorer sees the sensor labels. A correct endpoint need
        # not have the same history (e.g. two quarter turns vs a half turn).
        expected = read_scan(scan)
        for event in events:
            expected = moved(expected, event["move"])
        counts["windows"] += 1
        if not any(locked and frame < events[0]["frame"] for frame, locked, _ in observations):
            counts["no initial grip"] += 1
            continue
        if sample["decision"] == "rescan":
            counts["rescan"] += 1
            continue
        if tracker.moves == [e["move"] for e in events] and not sample.get("history_gap"):
            counts["exact moves"] += 1
        if sticker_map(tracker.state) == expected:
            counts["exact state"] += 1
            # Time until the state matches and stays matched through the
            # end of the window. Includes time spent performing the turn.
            onset = events[-1]["frame"]
            match = observations[-1][0]
            for frame, _, layout in reversed(observations):
                if frame < onset or layout != expected:
                    break
                match = frame
            delays.append(round((match-onset)*1000/120))
        elif sticker_map(getattr(tracker, "estimate", tracker.state)) == expected:
            counts["preview only"] += 1
        else:
            counts["unresolved or wrong"] += 1
    print(length, tracker_type.__name__, dict(counts), "median ms", median(delays) if delays else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path)
    args = parser.parse_args()
    for length in (1, 2, 3):
        for tracker_type in (TemporalTracker, StateTracker):
            check(args.grids, length, tracker_type)
