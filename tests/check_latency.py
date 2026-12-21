"""Compare manually marked physical events with recorded or replayed previews."""

import argparse
import json
from pathlib import Path

import numpy as np

from cubealong.tracking import initial_state
from cubealong.vision import FACES


def layout(moves):
    return "".join(FACES[i] for i in initial_state(moves))


def recorded(rows, side):
    for row in rows:
        info = row.get("comparison", {})
        display = info.get("display", {})
        visible = not display.get("guesses") and not (side == "experimental" and display.get("muted"))
        # Before both angles were logged the original panel drew no twist.
        layer = display.get(side+"_layer", info.get("layer") if side == "experimental" else None)
        yield (row["ms"], display.get(side) if visible else None,
               layer["move"] if visible and layer and display else None)


def score(trace, mark):
    """Label windows are half-open. Never use the lesson prompt as ground truth."""
    start, end = mark["start_ms"], mark["end_ms"]
    if end <= start:
        raise ValueError("Expected end_ms after start_ms")
    target = layout(mark["layout"])
    move = mark.get("move")
    frames = [(ms-start, state, twist) for ms, state, twist in trace if start <= ms < end]
    correct = [(i, elapsed) for i, (elapsed, state, twist) in enumerate(frames)
               if state == target and not twist]
    response = [(i, elapsed) for i, (elapsed, state, twist) in enumerate(frames)
                if (move and twist == move) or (state == target and not twist)]
    return dict(start_ms=start, move=move, frames=len(frames),
                first_ms=response[0][1] if response else None,
                first_frame=response[0][0]+1 if response else None,
                layout_ms=correct[0][1] if correct else None,
                wrong_twist_frames=sum(bool(twist and twist != move) for _, _, twist in frames),
                other_layout_frames=sum(state is not None and state != target for _, state, _ in frames),
                unavailable_frames=sum(state is None for _, state, _ in frames))


def report(trace, marks):
    results = [score(trace, m) for m in json.loads(marks.read_text())]
    for result in results:
        print(json.dumps(result))
    turns = [r for r in results if r["move"]]
    print("Turns", len(turns), "Response within three frames",
          sum(r["first_frame"] is not None and r["first_frame"] <= 3 for r in turns),
          "Missed layouts", sum(r["layout_ms"] is None for r in turns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("marks", type=Path)
    args = parser.parse_args()
    for side in ("original", "experimental"):
        print(side)
        with args.frames.open() as stream:
            report(list(recorded(map(json.loads, stream), side)), args.marks)
