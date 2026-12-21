"""Replay unscripted sessions continuously, then score manually reviewed intervals."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np

from cubealong.baseline import percentile
from cubealong.estimation import StateTracker
from cubealong.faces import Face
from cubealong.geometry import TURNS
from cubealong.motion import Flow, Motion
from cubealong.settled import SettledTracker
from cubealong.surface import practice_grids
from cubealong.temporal import TemporalTracker
from cubealong.tracking import measured_faces

TRACKERS = {"settled": SettledTracker, "temporal": TemporalTracker, "state": StateTracker,
            "matched": StateTracker, "practice": partial(StateTracker, practice=True)}


def replay(rows, video, source, cool=False):
    """Replay continuously, recomputing motion on the primary practice grid."""
    tracker = TRACKERS[source]()
    motion = Motion() if source == "practice" else None
    cap = None
    commits = []
    try:
        if source in ("practice", "matched"):
            cap = cv2.VideoCapture(str(video))
            index = -1
        last = -1
        for row in rows:
            ms = row["ms"]
            if ms < last:
                raise ValueError("Out-of-order observations")
            last = ms
            faces = measured_faces(row)
            if cap is not None:
                target = row.get("video_frame", row["frame"])
                if target < 0 or target < index:
                    raise ValueError("Video alignment moved backwards")
                while index < target:
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError("Missing video frame")
                    index += 1
                boxes = faces
                if source == "practice" and "outlines" in row:
                    boxes = [Face(score, np.float32(points), "?"*9) for score, points in row["outlines"]]
                faces = practice_grids(image, boxes, faces, cool=cool)
            # The logged primary grid may differ from the one selected
            # after re-reading the video. Track that same grid as in practice.
            if motion:
                flow = motion.step(ms, image, faces)
            else:
                flow = Flow(**row["flow"]) if row["flow"] else None
            count = len(tracker.moves)
            tracker.step(ms, faces, flow)
            commits.extend((ms, move) for move in tracker.moves[count:])
    finally:
        if cap is not None:
            cap.release()
    return commits, last


def score(commits, windows, last):
    """Windows are disjoint and half open. Exclude unlabeled time from accuracy."""
    counts = Counter(hold=0, regrip=0, turns=0, exact=0, incorrect=0, missed=0,
                     false_on_hold=0, false_on_regrip=0, unclear=0, exact_by_500ms=0)
    delays = []
    end = 0
    for window in windows:
        start, stop, action = window["start_ms"], window["end_ms"], window["action"]
        if not end <= start < stop <= last+1:
            raise ValueError("Overlapping or out-of-range windows")
        end = stop
        if action == "unclear":
            counts["unclear"] += 1
            continue
        found = [(t, m) for t, m in commits if start <= t < stop]
        counts["scored_moves"] += len(found)
        if action in ("hold", "regrip"):
            counts[action] += 1
            counts["false_on_"+action] += len(found)
            continue
        if action not in TURNS or not start <= window["settled_ms"] < stop:
            raise ValueError("Expected an observed turn and its settle time")
        counts["turns"] += 1
        if not found:
            counts["missed"] += 1
        elif len(found) != 1 or found[0][1] != action:
            counts["incorrect"] += 1
        else:
            counts["exact"] += 1
            delay = found[0][0] - window["settled_ms"]
            delays.append(delay)
            counts["exact_by_500ms"] += delay <= 500
    counts["unscored_moves"] += len(commits)-counts["scored_moves"]
    return counts, delays


def evaluate(manifest, source, split):
    total, delays = Counter(), []
    for session in json.loads(manifest.read_text()):
        if session["split"] != split:
            continue
        root = manifest.parent
        with (root/session["log"]).open() as stream:
            commits, last = replay(map(json.loads, stream), root/session["video"], source,
                                   session.get("cool", False))
        counts, latency = score(commits, session["windows"], last)
        total.update(counts)
        delays.extend(latency)
        total["sessions"] += 1
    if not total["sessions"]:
        raise ValueError("No sessions in selected split")
    return dict(total, source=source, split=split, p90_ms=percentile(delays, 90))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--source", choices=TRACKERS, default="practice")
    parser.add_argument("--split", choices=("development", "reserved"), default="development")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(evaluate(args.manifest, args.source, args.split), indent=2))
