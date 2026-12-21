"""Score reviewed beginner trials. Recognition never receives the cue or the label."""

import argparse
from collections import Counter
from functools import partial
import json

import numpy as np

from .estimation import StateTracker
from .faces import CENTERS
from .motion import Flow
from .practice import ROOT
from .review_practice import label
from .settled import SettledTracker
from .tracking import measured_faces


def events(rows, source):
    """Run continuously across clip boundaries and extract new confirmed turns."""
    tracker = {"live": None, "state": partial(StateTracker, practice=True),
               "settled": SettledTracker}[source]
    if tracker:
        tracker = tracker()
    previous = []
    commits = {}
    for row in rows:
        if tracker:
            flow = Flow(**row["flow"]) if row["flow"] else None
            tracker.step(row["ms"], measured_faces(row), flow)
            moves = tracker.moves
        else:
            moves = row["estimates"]
        if moves[:len(previous)] != previous:
            raise ValueError("Confirmed history was rewritten")
        if len(moves) > len(previous):
            commits[row["frame"]] = moves[len(previous):]
            previous = moves.copy()
    return commits


def percentile(values, p):
    return round(float(np.percentile(values, p)), 2) if values else None


class Scores:
    def __init__(self):
        self.counts = Counter(dict(turns=0, exact=0, missed=0, incorrect=0,
                                   wrong_turn_trials=0, wrong_turn_exact=0, requested_instead=0,
                                   hold=0, false_on_hold=0, regrip=0, false_on_regrip=0,
                                   unclear=0, unreviewed=0))
        self.latency = []
        self.jitter = []
        self.grid_jitter = []
        self.stale = 0
        self.intervals = []
        self.processing = []
        self.fresh = 0
        self.frames = 0

    def session(self, rows, cues, labels, source="live"):
        commits = events(rows, source)
        groups = [[] for _ in cues]
        last_seen = rows[0]["ms"]
        for row in rows:
            groups[row["phase"]].append(row)
            stats = row.get("practice", {})
            if stats:
                self.processing.append(stats["processing_ms"])
                self.fresh += stats["fresh"]
                if stats["fresh"]:
                    last_seen = row["ms"]
                self.stale += row["ms"]-last_seen > 300
                self.frames += 1
        self.intervals.extend(b["ms"]-a["ms"] for a, b in zip(rows, rows[1:]))
        for i, group in enumerate(groups):
            if str(i) not in labels:
                self.counts["unreviewed"] += 1
                continue
            times = {r["frame"]: r["ms"] for r in group}
            actual = label(group=list(times.items()), **labels[str(i)])
            found = [(r["frame"], move) for r in group for move in commits.get(r["frame"], ())]
            action = actual["action"]
            if action == "unclear":
                self.counts["unclear"] += 1
                continue
            if action in ("hold", "regrip"):
                self.counts[action] += 1
                self.counts["false_on_"+action] += len(found)
                if action == "hold":
                    self.hold(group)
                continue
            self.counts["turns"] += 1
            exact = len(found) == 1 and found[0][1] == action and found[0][0] >= actual["onset"]
            self.counts["exact" if exact else "incorrect" if found else "missed"] += 1
            if exact:
                self.latency.append(times[found[0][0]]-times[actual["settled"]])
            requested = cues[i]["requested"]
            if requested and requested != action:
                self.counts["wrong_turn_trials"] += 1
                self.counts["wrong_turn_exact"] += exact
                self.counts["requested_instead"] += any(move == requested for _, move in found)

    def hold(self, group):
        previous = None
        grids = {}
        for row in group:
            stats = row.get("practice", {})
            rotation = np.asarray(stats["rotation"]) if stats.get("fresh") else None
            if previous is not None and rotation is not None:
                cosine = (np.trace(previous @ rotation.T)-1)/2
                self.jitter.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            previous = rotation
            # Compare dots on matching centers after removing translation.
            # A 90° change of grid indexing should not count as motion.
            current = {}
            for face in measured_faces(row) if "faces" in row else ():
                center = face.stickers[4]
                if face.projected or center == "?":
                    continue
                points = face.project(CENTERS)
                current[center] = points - points.mean(axis=0)
                if center in grids:
                    distances = np.linalg.norm(current[center][:, None] - grids[center], axis=2)
                    self.grid_jitter.append(float(distances.min(axis=1).mean()))
            grids = current

    def report(self):
        turns = self.counts["turns"]
        return dict(self.counts,
                    exact_pct=round(100*self.counts["exact"]/turns, 1) if turns else None,
                    commit_minus_settled_ms_p50=percentile(self.latency, 50),
                    commit_minus_settled_ms_p95=percentile(self.latency, 95),
                    live_fps=round(1000*len(self.intervals)/sum(self.intervals), 1) if sum(self.intervals) else None,
                    live_frame_gap_ms_p95=percentile(self.intervals, 95),
                    live_processing_ms_p95=percentile(self.processing, 95),
                    live_fresh_pose_pct=round(100*self.fresh/self.frames, 1) if self.frames else None,
                    live_stale_over_300ms_pct=round(100*self.stale/self.frames, 1) if self.frames else None,
                    live_hold_grid_pairs=len(self.grid_jitter),
                    live_hold_grid_px_p95=percentile(self.grid_jitter, 95),
                    live_hold_pairs=len(self.jitter),
                    live_hold_degrees_per_frame_p95=percentile(self.jitter, 95))


def evaluate(root, split="development", source="live"):
    scores = Scores()
    folders = sorted(path.parent for path in (root/split).glob("*/complete.json"))
    for folder in folders:
        with (folder/"frames.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        cues = json.loads((folder/"cues.json").read_text())
        path = folder/"labels.json"
        scores.session(rows, cues, json.loads(path.read_text()) if path.exists() else {}, source)
    return dict(split=split, source=source, sessions=len(folders), **scores.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    parser.add_argument("--source", choices=("live", "state", "settled"), default="live")
    args = parser.parse_args()
    print(json.dumps(evaluate(ROOT, args.split, args.source), indent=2))
