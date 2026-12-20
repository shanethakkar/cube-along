"""Short camera replay trials with independent known starts and frame-indexed labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

from cubealong.geometry import moved
from cubealong.occlusion import mask_whites
from cubealong.scan import TOP, face_points
from cubealong.settled import SettledTracker
from cubealong.temporal import TemporalTracker
from cubealong.tracking import load_grids, measured_faces, starting_cube

CLIP = Path("local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a")


def trials(path, length=1):
    header, rows = load_grids(path)
    log = json.loads((CLIP/"clip_ble_ground_truth.json").read_text())
    if header["sha256"] != log["clip"]["sha256"] or header["fps"] != 120 or header["stride"] != 4:
        raise ValueError("Use the frame-indexed sample at stride four")
    state = starting_cube(json.loads((CLIP/"scramble.json").read_text())["scramble"]["moves"])
    events = log["moves"]
    frames = [0] + [e["frame"] for e in events] + [header["frames"]]
    for i in range(len(events)-length+1):
        # Leave 150 ms for the previous turn to finish and 67 ms before
        # the next onset. No pause requirement inside a two-turn trial.
        start = frames[i] + 18
        stop = frames[i+length+1] - 8
        scan = {face: "".join(state[p] for p in face_points(face)) for face in TOP}
        state = moved(state, events[i]["move"])
        if frames[i+1] - start < 20 or stop - frames[i+length] < 38:
            continue
        yield i, scan, rows[(start+3)//4:(stop+3)//4], events[i:i+length]


def replay(scan, rows, *, motion=True, temporal=False):
    tracker = TemporalTracker(scan) if temporal else SettledTracker(scan)
    for row in rows:
        frame = row["frame"]
        faces = measured_faces(row)
        if "covered" in row:
            faces = mask_whites(faces, row["covered"])
        if motion and row.get("flow"):
            from cubealong.motion import Flow
            sample = tracker.step(frame*1000/120, faces, Flow(**row["flow"]))
        else:
            sample = tracker.step(frame*1000/120, faces)
        yield frame, tracker.locked, tracker.moves.copy(), sample


def check(path, length=1, *, motion=True, temporal=False):
    totals = Counter()
    offsets = []
    for i, scan, rows, events in trials(path, length):
        expected = [e["move"] for e in events]
        acquired = early = False
        decisions = []
        for frame, locked, moves, _ in replay(scan, rows, motion=motion, temporal=temporal):
            decisions.extend([frame]*(len(moves)-len(decisions)))
            if frame < events[0]["frame"]:
                acquired = locked
            if len(moves) > sum(frame >= e["frame"] for e in events):
                early = True
        if early or moves != expected[:len(moves)]:
            result = "wrong, early or extra"
        elif not acquired:
            result = "no initial grip"
        elif len(moves) < length:
            result = "partial" if moves else "miss"
        else:
            result = "correct"
            offsets.extend(round((frame-e["frame"])*1000/120) for frame, e in zip(decisions, events))
        totals[result] += 1
        print(i+1, expected, moves, result)
    if offsets:
        from statistics import median
        print("Exact windows only, ms from labeled onset to confirmation, median/max",
              median(offsets), max(offsets))
    print(dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--pairs", action="store_true")
    parser.add_argument("--no-motion", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    check(args.path, 2 if args.pairs else 1, motion=not args.no_motion, temporal=args.temporal)
