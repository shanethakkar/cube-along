"""Replay recorded temporal observations from a known, solved start without a camera."""

import argparse
import json
from pathlib import Path

from cubealong.motion import Flow
from cubealong.temporal import TemporalTracker
from cubealong.tracking import measured_faces


def replay(lines):
    tracker = TemporalTracker()
    for line in lines:
        row = json.loads(line)
        if "faces" not in row or "flow" not in row:
            raise ValueError("This recording lacks live measurements. Record with --temporal.")
        flow = Flow(**row["flow"]) if row["flow"] else None
        count = len(tracker.moves)
        tracker.step(row["ms"], measured_faces(row), flow)
        if len(tracker.moves) > count:
            yield row["ms"], tracker.moves[count:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder containing frames.jsonl")
    args = parser.parse_args()
    with (args.recording/"frames.jsonl").open() as stream:
        for ms, moves in replay(stream):
            print(f"{ms/1000:8.3f} s    {' '.join(moves)}")
