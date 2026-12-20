"""Compare color readers on identical detected grids using a local Qbr checkout."""

import argparse
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import cv2
import numpy as np

from check_grids import classify
from check_recording import CASES, VIDEO
from cubealong.faces import Detector, SQUARE, read_face, read_grids
from cubealong.pose import fit_pose
from cubealong.review import letterbox

NAMES = dict(R="red", L="orange", D="yellow", F="green", B="blue", U="white")


def samples():
    detector = Detector()
    video = cv2.VideoCapture(str(VIDEO))
    try:
        for index, _, points in CASES:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = video.read()
            if not ok:
                raise ValueError("Run scripts/fetch-samples.sh first")
            frame = letterbox(image)
            pose = fit_pose(read_grids(frame, detector(frame)), frame.shape)
            yield frame, pose.faces if pose else [], points
    finally:
        video.release()


def palette(records, held_out):
    # No held-out stickers participate in the palette used to read that frame.
    colors = {}
    for label, name in NAMES.items():
        patches = [image[y-5:y+5, x-5:x+5].mean(axis=(0, 1))
                   for i, (image, _, points) in enumerate(records) if i != held_out
                   for x, y, expected in points if expected == label]
        colors[name] = np.median(patches, axis=0)
    return colors


def qbr_read(reader, frame, face):
    transform = cv2.getPerspectiveTransform(face.corners, SQUARE*24)
    patch = cv2.warpPerspective(frame, transform, (72, 72))
    labels = []
    for y in (6, 30, 54):
        for x in (6, 30, 54):
            color = reader.get_dominant_color(patch[y:y+12, x:x+12])
            labels.append(reader.convert_bgr_to_notation(color))
    return replace(face, stickers="".join(labels))


def compare(records, reader_class):
    for mode in ("cubealong", "qbr-default", "qbr-calibrated"):
        counts = Counter()
        durations = []
        for i, (frame, faces, points) in enumerate(records):
            reader = reader_class()
            if mode == "qbr-calibrated":
                reader.set_cube_color_pallete(palette(records, i))
            start = perf_counter()
            if mode == "cubealong":
                found = [read_face(frame, f.corners) for f in faces]
            else:
                found = [qbr_read(reader, frame, f) for f in faces]
            durations.append(1000*(perf_counter()-start))
            for x, y, label in points:
                predicted = classify(found, x, y)
                if not label:
                    counts["hand rejected" if predicted == "?" else "hand labeled"] += 1
                elif predicted == "?":
                    counts["unreadable"] += 1
                else:
                    counts["correct" if predicted == label else "wrong"] += 1
        print(mode, dict(counts), round(float(np.median(durations)), 3), "ms/frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qbr", type=Path, help="Trusted checkout of kkoomen/qbr")
    args = parser.parse_args()
    # Qbr reads a user palette at import time. Isolate its config for this test.
    with tempfile.TemporaryDirectory() as home:
        os.environ["HOME"] = home
        Path(home, ".config").mkdir()
        sys.path.insert(0, str(args.qbr.resolve()/"src"))
        from colordetection import ColorDetection
        compare(list(samples()), ColorDetection)
