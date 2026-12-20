"""Compare provisional layouts and supported changes on uninterrupted replays."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cubealong.estimation import StateTracker, sticker_map
from cubealong.live import AdaptiveCrop
from cubealong.motion import Flow
from cubealong.preview import PreviewTracker
from cubealong.scan import TOP, face_points
from cubealong.recovery import Recovery, evidence
from cubealong.teacher import BURSTS, DEV, FRESH, TEST
from cubealong.tracking import load_grids, measured_faces
from cubealong.turns import predictions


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


def replay(times, observations, start, motion, prob, *, partial=False, rapid=False, width=None):
    tracker = Recovery(start, partial=partial, rapid=rapid, width=width)
    layouts, updates = [], []
    stream = zip(times, observations, motion, prob, strict=True)
    for i, (ms, (views, patterns), activity, scores) in enumerate(stream):
        update = tracker.camera(ms, views, patterns, activity, scores)
        layouts.append(tracker.states[0].copy())
        if update is not None:
            updates.append((i, update, tracker.revised))
    return np.stack(layouts), updates


def assess(times, layouts, updates, events, states, observations=None):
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
        if i and events[i-1] >= times[0] and event-events[i-1] < 280:
            counts["rapid"] += 1
            counts["rapid_exact"] += int(exact)
        if observations is not None:
            views, patterns = observations[end]
            if len(views) != 1 and (len(views) or patterns):
                counts["partial"] += 1
                counts["partial_exact"] += int(exact)
        if exact and previous_exact is False:
            counts["returns"] += 1
        previous_exact = exact
    for i, update, revised in updates:
        if revised:
            counts["revisions"] += 1
        lo = np.searchsorted(events, times[i]-80)
        hi = np.searchsorted(events, times[i]+80, side="right")
        counts["updates"] += 1
        current = np.searchsorted(events, times[i], side="right")
        counts["at_time"] += int(np.array_equal(states[current], update))
        counts["matched"] += int(np.any(np.all(states[lo:hi+1] == update, axis=1)))
    return counts


def previews(times, rows, start, motion, prob):
    """Score the displayed endpoints separately from the full search and accepted changes."""
    crop = AdaptiveCrop()
    tracker = PreviewTracker(start)
    last = {"supported": start, "preview": start}
    outputs = {k: ([], []) for k in last}
    for i, (ms, row, activity, scores) in enumerate(zip(times, rows, motion, prob, strict=True)):
        faces = measured_faces(row)
        if crop.update_size(faces) != 384:
            raise ValueError("Cached model inputs differ from the live crop. Replay the source video.")
        tracker.observe(ms, faces, activity, scores)
        for key, layout in (("supported", tracker.search.anchor), ("preview", tracker.preview.state)):
            states, updates = outputs[key]
            states.append(layout)
            if not np.array_equal(last[key], layout):
                updates.append((i, layout, False))
                last[key] = layout
    return {k: (np.stack(v), updates) for k, (v, updates) in outputs.items()}


def compare(root, grids, keys, model, activity, device, batch=False, preview=False):
    modes = (("identity", "wide", "partial", "rapid", "combined") if batch else
             ("baseline", "timing", "direction", "identity"))
    if preview:
        modes = ("supported", "preview")
    totals = {mode: Counter() for mode in modes}
    for key, digest, prob, motion, _ in predictions(root, keys, model, activity, device):
        header, rows = load_grids(grids/(key+".jsonl"))
        times = np.array([r["frame"]*1000/header["fps"] for r in rows])
        with np.load(root/key/"sequence.npz") as data:
            if (digest != header["sha256"] or len(rows) != len(prob) or
                    not np.allclose(times, data["times"])):
                raise ValueError("Mismatched measurements")
            start = data["states"][0]
        if preview:
            displays = previews(times, rows, start, motion, prob)
            observations = None
        else:
            observations = [evidence(measured_faces(r)) for r in rows]
        direction = np.tile(prob.reshape(-1, 6, 2).mean(1), (1, 6))
        for mode in modes:
            if preview:
                layouts, updates = displays[mode]
            elif mode == "baseline":
                layouts, updates = baseline(times, rows, start)
            else:
                scores = {"timing": np.full_like(prob, 1/12), "direction": direction}.get(mode, prob)
                layouts, updates = replay(times, observations, start, motion, scores,
                                          partial=mode in ("partial", "combined"),
                                          rapid=mode in ("rapid", "combined"),
                                          width=1024 if mode == "wide" else None)
            with np.load(root/key/"sequence.npz") as data:
                result = assess(times, layouts, updates, data["events"], data["states"], observations)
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview", action="store_true", help="Compare accepted and previewed layouts")
    group.add_argument("--batch", action="store_true", help="Compare partial and rapid modes separately and together")
    parser.add_argument("--split", choices=("dev", "test", "fresh", "bursts"), default="dev")
    args = parser.parse_args()
    keys = dict(dev=DEV, test=TEST, fresh=FRESH, bursts=BURSTS)[args.split]
    compare(args.root, args.grids, keys, args.model, args.activity, args.device, args.batch, args.preview)
