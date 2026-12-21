"""Replay local camera frames and saved grids from a solved start, without a sensor log."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from check_continuous import replay
from check_tracking import align, video
from check_latency import report
from cubealong.faces import Detector
from cubealong.vision import FACES
from cubealong.live import LiveModels, LiveRecovery, history_indices as indices
from cubealong.recovery import evidence
from cubealong.teacher import thumbnail
from cubealong.tracking import initial_state, measured_faces
from cubealong.turns import infer, load_pair


def samples(folder):
    capture = cv2.VideoCapture(str(folder/"camera.mp4"))
    images, times, observations = [], [], []
    center = None
    try:
        with (folder/"frames.jsonl").open() as stream:
            for row, image in align(map(json.loads, stream), video(capture)):
                if "faces" not in row or (times and row["ms"] <= times[-1]):
                    raise ValueError("Expected measured grids and increasing times")
                faces = measured_faces(row)
                thumb, center = thumbnail(image, faces, center)
                images.append(thumb)
                times.append(row["ms"])
                observations.append(evidence(faces))
    finally:
        capture.release()
    return np.asarray(times), np.stack(images), observations


def live(folder, model, activity, device, *, redetect=False, marks=None):
    """Feed the streaming path the recorded crop and measurements, ignoring prompts."""
    tracker = LiveRecovery(LiveModels(model, activity, device))
    capture = cv2.VideoCapture(str(folder/"camera.mp4"))
    counts = Counter()
    detector = Detector(cuda=device == "cuda") if redetect else None
    lost = disputed = jumps = 0
    previous = None
    sources = Counter()
    trace = []
    try:
        with (folder/"frames.jsonl").open() as stream:
            for row, image in align(map(json.loads, stream), video(capture)):
                ms = row["ms"]
                before = tracker.preview.changes
                comparison = row.get("comparison", {})
                tracker.cool = comparison.get("cool", False)
                boxes = comparison.get("outlines")
                if boxes is None and detector is not None:
                    boxes = detector(image)
                info = tracker.step(ms, image, measured_faces(row), detections=boxes or ())
                sources[info["grip_source"]] += 1
                rotation = tracker.view.rotation
                if previous is not None and rotation is not None:
                    jumps += int((previous*rotation).sum() < 1+np.sqrt(2))
                previous = rotation
                if marks:
                    visible = rotation is not None and not info["disputed"]
                    state = "".join(FACES[x] for x in tracker.preview.state) if visible else None
                    twist = tracker.layer[0] if visible and tracker.layer else None
                    trace.append((ms, state, twist))
                counts[info["status"]] += 1
                lost += int(info["grip_age_ms"] is None or info["grip_age_ms"] > 300)
                disputed += int(info["disputed"])
                if tracker.preview.changes != before:
                    print(f"{ms/1000:8.3f} s", info["reason"],
                          "tentative" if info["tentative"] else "matches anchor")
    finally:
        capture.release()
    print("Frames", counts.total(), "Grip lost", lost, "Layout disputed", disputed)
    print("Grip sources", dict(sources), "Jumps over 45 degrees", jumps)
    if marks:
        report(trace, marks)
    print("Views", dict(counts), "Display changes", tracker.preview.changes, "Supported updates", tracker.changes)


def check(folder, model, activity, device):
    times, frames, observations = samples(folder)
    net, gate, _, _ = load_pair(model, activity, device)
    prob, motion = infer(net, gate, frames, device, lambda h: indices(times, h))
    start = initial_state([])
    print("Frames", len(times), "grip options", dict(Counter(len(v) for v, _ in observations)))
    for name, partial, rapid in (("previous", False, False), ("partial", True, False), ("combined", True, True)):
        _, updates = replay(times, observations, start, motion, prob, partial=partial, rapid=rapid)
        print(name, "provisional updates", len(updates))
        for i, layout, revised in updates:
            print(f"{times[i]/1000:8.3f} s", "revision" if revised else "estimate",
                  "solved" if np.array_equal(layout, start) else "changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("activity", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--live", action="store_true", help="Replay the current comparison preview")
    parser.add_argument("--redetect", action="store_true", help="Recover missing outlines from older video")
    parser.add_argument("--marks", type=Path, help="Score manually marked event windows after replay")
    args = parser.parse_args()
    if args.live:
        live(args.folder, args.model, args.activity, args.device, redetect=args.redetect, marks=args.marks)
    elif args.redetect or args.marks:
        parser.error("--redetect and --marks require --live")
    else:
        check(args.folder, args.model, args.activity, args.device)
