"""Stress the slow probe on an uninterrupted, unprompted solve from one known start."""

import argparse
import hashlib
import json
from pathlib import Path

from cubealong.batch import normalized, recording_start, reference_moves
from cubealong.estimation import StateTracker, sticker_map
from cubealong.geometry import moved
from cubealong.motion import Flow
from cubealong.occlusion import mask_whites
from cubealong.scan import TOP, face_points
from cubealong.settled import SettledTracker
from cubealong.temporal import TemporalTracker
from cubealong.tracking import common_length, load_grids, measured_faces, starting_cube


def score_updates(start, expected, updates):
    """Check changed layouts in order. Session timestamps lack a shared video origin."""
    reference = []
    state = start
    for move in expected:
        state = moved(state, move)
        reference.append(state)
    through = exact = 0
    first_error = None
    for frame, layout, issued in updates:
        # Match the earliest later instance of this entire cube. A history
        # gap makes no move claim. Otherwise only combine same-face turns.
        stop = next((k+1 for k in range(through, len(reference)) if reference[k] == layout), None)
        if stop is None or (issued and normalized(issued) != normalized(expected[through:stop])):
            first_error = frame
            break
        through = stop
        exact += 1
    return dict(updates=len(updates), matched_updates=exact, through_turn=through,
                first_unmatched_frame=first_error)


def check(clip, path, *, temporal=False, estimate=False, paths=True, quiet=False):
    header, rows = load_grids(path)
    with (clip/"video.mp4").open("rb") as stream:
        if header["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError("Grids belong to a different recording")
    scramble, scan = recording_start(json.loads((clip/"scramble.json").read_text()))
    state = starting_cube(scramble, scan)
    tracker_type = StateTracker if estimate else TemporalTracker if temporal else SettledTracker
    initial = {f: "".join(state[p] for p in face_points(f)) for f in TOP}
    tracker = tracker_type(initial, paths=paths) if estimate else tracker_type(initial)
    recovered_paths = 0
    locked = stop = None
    recoveries = []
    updates = []
    prefix = []
    reported = 0
    for row in rows:
        flow = Flow(**row["flow"]) if row.get("flow") else None
        faces = measured_faces(row)
        if "covered" in row:
            faces = mask_whites(faces, row["covered"])
        sample = tracker.step(row["frame"]*1000/header["fps"], faces, flow)
        recovered_paths += int(sample.get("path_recovered", False))
        if locked is None and tracker.locked:
            locked = row["frame"]
        if sample.get("recovered_layout"):
            recoveries.append(row["frame"])
        if len(tracker.moves) > reported or sample.get("recovered_layout"):
            issued = tracker.moves[reported:]
            updates.append((row["frame"], sticker_map(tracker.state), issued))
            if not recoveries:
                prefix.extend(issued)
            reported = len(tracker.moves)
        if sample["decision"] == "rescan":
            stop = row["frame"]
            break

    reference = clip/"clip_ble_ground_truth.json"
    if not reference.exists():
        reference = clip/"cube_session.json"
    result = dict(source=header, scramble=scramble, scan=scan)
    logged = reference_moves(result, json.loads(reference.read_text()))
    expected = [move["move"] for move in logged]
    report = dict(grip_frame=locked, rescan_frame=stop, logged=len(expected),
                  exact_prefix=common_length(prefix, expected),
                  estimated=tracker.moves, layout_recoveries=recoveries)
    report.update(score_updates(state, expected, updates))
    report["recovered_paths"] = recovered_paths
    if not quiet:
        print(clip.name[:8], json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("grids", type=Path)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    check(args.clip, args.grids, temporal=args.temporal, estimate=args.estimate)
