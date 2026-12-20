"""Replay recorded temporal observations from a known, solved start without a camera."""

import argparse
import json
from pathlib import Path

from cubealong.estimation import StateTracker, sticker_map
from cubealong.motion import Flow
from cubealong.scan import TOP, face_points
from cubealong.temporal import TemporalTracker
from cubealong.tracking import measured_faces


def replay(lines, *, estimate=False):
    tracker = StateTracker() if estimate else TemporalTracker()
    preview = None
    for line in lines:
        row = json.loads(line)
        if "faces" not in row or "flow" not in row:
            raise ValueError("This recording lacks live measurements. Record with --temporal.")
        flow = Flow(**row["flow"]) if row["flow"] else None
        count = len(tracker.moves)
        sample = tracker.step(row["ms"], measured_faces(row), flow)
        if len(tracker.moves) > count:
            yield row["ms"], tracker.moves[count:]
        if estimate:
            layout = sticker_map(tracker.estimate)
            likely = sample["layout"] == "likely"
            if sample.get("recovered_layout") or (likely and layout != preview):
                label = "likely" if likely else "recovered"
                yield row["ms"], [label] + ["".join(layout[p] for p in face_points(f)) for f in TOP]
            preview = layout if likely else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder containing frames.jsonl")
    parser.add_argument("--estimate", action="store_true", help="Also show layout estimates in URFDLB order")
    args = parser.parse_args()
    with (args.recording/"frames.jsonl").open() as stream:
        for ms, moves in replay(stream, estimate=args.estimate):
            print(f"{ms/1000:8.3f} s    {' '.join(moves)}")
