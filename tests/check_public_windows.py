"""Evaluate short camera sequences from known starts, with alignment uncertainty margins."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cubealong.estimation import StateTracker, sticker_map
from cubealong.motion import Flow
from cubealong.scan import TOP, face_points
from cubealong.teacher import TEST
from cubealong.tracking import load_grids, measured_faces


def trials(times, events, length):
    for i in range(len(events)-length+1):
        start = max(times[0], events[i]-600, events[i-1]+130 if i else times[0])
        end = i+length
        stop = min(times[-1], events[end-1]+600, events[end]-130 if end < len(events) else times[-1])
        if events[i]-start < 200 or stop-events[end-1] < 250:
            continue
        yield i, np.searchsorted(times, start), np.searchsorted(times, stop, side="right")


def evaluate(root, grids, length):
    counts = Counter()
    for key in TEST:
        header, rows = load_grids(grids/(key+".jsonl"))
        with np.load(root/key/"sequence.npz") as data:
            times, events, states = data["times"], data["events"], data["states"]
            if (header["sha256"] != str(data["sha256"]) or len(times) != len(rows)
                    or not np.allclose(times, [r["frame"]*1000/header["fps"] for r in rows])):
                raise ValueError("Incompatible replay")
        for i, start, stop in trials(times, events, length):
            initial = sticker_map(states[i])
            scan = {face: "".join(initial[p] for p in face_points(face)) for face in TOP}
            tracker = StateTracker(scan)
            acquired = False
            for ms, row in zip(times[start:stop], rows[start:stop]):
                flow = Flow(**row["flow"]) if row.get("flow") else None
                decision = tracker.step(ms, measured_faces(row), flow)["decision"]
                acquired |= tracker.locked and ms < events[i]
                if decision == "rescan":
                    break
            counts["windows"] += 1
            if not acquired:
                counts["no_grip"] += 1
            elif decision == "rescan":
                counts["rescan"] += 1
            elif np.array_equal(tracker.state, states[i+length]):
                counts["correct"] += 1
            elif tracker.moves or tracker.gap_index is not None:
                counts["wrong_update"] += 1
            else:
                counts["no_update"] += 1
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("grids", type=Path)
    args = parser.parse_args()
    for length in (1, 2, 3):
        print(length, evaluate(args.teacher, args.grids, length), flush=True)
