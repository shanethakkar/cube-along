"""One-turn replay trials with independent known starts and real camera grids."""

from collections import Counter
import json
from pathlib import Path
import sys

from cubealong.geometry import moved
from cubealong.scan import TOP, face_points
from cubealong.settled import SettledTracker
from cubealong.tracking import load_grids, measured_faces, starting_cube

CLIP = Path("local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a")


def check(path):
    header, rows = load_grids(path)
    log = json.loads((CLIP/"clip_ble_ground_truth.json").read_text())
    if header["sha256"] != log["clip"]["sha256"] or header["fps"] != 120 or header["stride"] != 4:
        raise ValueError("Use the frame-indexed sample at stride four")
    state = starting_cube(json.loads((CLIP/"scramble.json").read_text())["scramble"]["moves"])
    events = log["moves"]
    frames = [0] + [e["frame"] for e in events] + [header["frames"]]
    totals = Counter()
    for i, event in enumerate(events):
        # Reset each trial to the true state before this action. Leave 150 ms
        # for the previous turn to finish and 67 ms before the next onset.
        start = frames[i] + 18
        stop = frames[i+2] - 8
        scan = {face: "".join(state[p] for p in face_points(face)) for face in TOP}
        state = moved(state, event["move"])
        if event["frame"] - start < 20 or stop - event["frame"] < 38:
            totals["too fast for pause test"] += 1
            continue
        tracker = SettledTracker(scan)
        acquired = early = False
        for row in rows[(start+3)//4:(stop+3)//4]:
            frame = row["frame"]
            tracker.step(frame*1000/120, measured_faces(row))
            if frame < event["frame"]:
                acquired = tracker.locked
                early = bool(tracker.moves)
        if early or (tracker.moves and tracker.moves != [event["move"]]):
            result = "wrong or extra"
        elif not acquired:
            result = "no initial grip"
        elif not tracker.moves:
            result = "miss"
        else:
            result = "correct"
        totals[result] += 1
        print(i, event["move"], tracker.moves, result)
    print(dict(totals))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
