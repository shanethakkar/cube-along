"""Replay local camera frames and saved grids from a solved start, without a sensor log."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from check_continuous import replay
from check_tracking import align, video
from cubealong.recovery import evidence
from cubealong.teacher import thumbnail
from cubealong.tracking import initial_state, measured_faces
from cubealong.turns import infer, load_pair


def indices(times, history):
    """Sample at the training cadence, padding only with the earliest available image."""
    offsets = np.arange(history-1, -1, -1)*(1000/30)
    return np.maximum(0, np.searchsorted(times, times[:, None]-offsets, side="right")-1)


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
    check(**vars(parser.parse_args()))
