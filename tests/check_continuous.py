"""Compare provisional layouts and supported changes on uninterrupted replays."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cubealong.estimation import StateTracker, sticker_map
from cubealong.motion import Flow
from cubealong.scan import TOP, face_points
from cubealong.recovery import Recovery, readings
from cubealong.teacher import DEV, FRESH, TEST
from cubealong.tracking import load_grids, measured_faces
from cubealong.turns import predictions, triggers


def baseline(times, rows, start):
    initial = sticker_map(start)
    scan = {face: "".join(initial[p] for p in face_points(face)) for face in TOP}
    tracker = StateTracker(scan)
    layouts = np.zeros((len(times), 54), np.uint8)
    updates = []
    previous = start
    for i, (ms, row) in enumerate(zip(times, rows, strict=True)):
        flow = Flow(**row["flow"]) if row.get("flow") else None
        result = tracker.step(ms, measured_faces(row), flow)
        if result["decision"] == "rescan":
            break
        layouts[i] = tracker.estimate
        if not np.array_equal(tracker.state, previous):
            previous = tracker.state.copy()
            updates.append((i, previous, False))
    return layouts, updates


def replay(times, observations, start, motion, prob):
    tracker = Recovery(start)
    fired = set(triggers(times, motion))
    # Lower activity can open a branch with a strong preference for no change.
    weak = {i for i in range(1, len(motion)) if motion[i-1] < .15 <= motion[i]}
    layouts, updates = [], []
    for i, (ms, views) in enumerate(zip(times, observations, strict=True)):
        extra = i in weak and ms-tracker.last_branch >= 180 and i not in fired
        update = tracker.step(ms, views, prob[i] if i in fired or extra else None, extra)
        layouts.append(tracker.states[0].copy())
        if update is not None:
            updates.append((i, update, tracker.revised))
    return np.stack(layouts), updates


def assess(times, layouts, updates, events, states):
    # Allow clock uncertainty and exclude crowded boundaries.
    counts = Counter()
    previous_exact = None
    for i, event in enumerate(events):
        end = np.searchsorted(times, event+200)
        if event < times[0] or end >= len(times) or (i+1 < len(events) and events[i+1] < times[end]+80):
            continue
        counts["endpoints"] += 1
        if not layouts[end].any():
            counts["after_rescan"] += 1
        exact = np.array_equal(layouts[end], states[i+1])
        counts["exact"] += int(exact)
        if exact and previous_exact is False:
            counts["returns"] += 1
        previous_exact = exact
    for i, update, revised in updates:
        if revised:
            counts["revisions"] += 1
        lo, hi = np.searchsorted(events, [times[i]-80, times[i]+80])
        counts["updates"] += 1
        current = np.searchsorted(events, times[i], side="right")
        counts["at_time"] += int(np.array_equal(states[current], update))
        counts["matched"] += int(np.any(np.all(states[lo:hi+1] == update, axis=1)))
    return counts


def compare(root, grids, keys, model, activity, device):
    totals = {mode: Counter() for mode in ("baseline", "timing", "direction", "identity")}
    for key, digest, prob, motion, _ in predictions(root, keys, model, activity, device):
        header, rows = load_grids(grids/(key+".jsonl"))
        times = np.array([r["frame"]*1000/header["fps"] for r in rows])
        with np.load(root/key/"sequence.npz") as data:
            if (digest != header["sha256"] or len(rows) != len(prob) or
                    not np.allclose(times, data["times"])):
                raise ValueError("Mismatched measurements")
            start = data["states"][0]
        observations = [readings(measured_faces(r)) for r in rows]
        direction = np.tile(prob.reshape(-1, 6, 2).mean(1), (1, 6))
        for mode, scores in (("baseline", None), ("timing", np.full_like(prob, 1/12)),
                             ("direction", direction), ("identity", prob)):
            if scores is None:
                layouts, updates = baseline(times, rows, start)
            else:
                layouts, updates = replay(times, observations, start, motion, scores)
            with np.load(root/key/"sequence.npz") as data:
                result = assess(times, layouts, updates, data["events"], data["states"])
            totals[mode].update(result)
            print(key, mode, dict(result), flush=True)
    for mode, counts in totals.items():
        print("total", mode, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("grids", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("activity", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split", choices=("dev", "test", "fresh"), default="dev")
    args = parser.parse_args()
    keys = dict(dev=DEV, test=TEST, fresh=FRESH)[args.split]
    compare(args.root, args.grids, keys, args.model, args.activity, args.device)
