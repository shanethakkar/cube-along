"""Measure grid coverage on videos without a known scramble or turn labels."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from cubealong.faces import Detector, read_grids
from cubealong.framing import detail_view
from cubealong.probe import center_view
from cubealong.review import letterbox
from cubealong.settled import observation


def frames(path):
    # Container frame counts may be missing or approximate. Count decoded
    # frames once and sample by index to handle variable-rate phone video.
    video = cv2.VideoCapture(str(path.resolve()))
    try:
        count = 0
        while video.grab():
            count += 1
    finally:
        video.release()
    if count < 50:
        raise ValueError("Expected a local video with at least 50 frames")
    indexes = set(np.linspace(.1*count, .9*count, 40, dtype=int))
    video = cv2.VideoCapture(str(path.resolve()))
    try:
        for index in range(max(indexes)+1):
            if not video.grab():
                raise ValueError(f"Missing frame {index}")
            if index in indexes:
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index}")
                yield index, frame
    finally:
        video.release()


def coverage(image, detector):
    detections = detector(image)
    faces = read_grids(image, detections)
    sample, _, fits = observation(faces)
    return dict(samples=1, detected=int(bool(detections)), fitted=int(sample["faces"] > 0),
                two_centers=int(len(fits) == 1 and sample["visible"] >= 10))


def rank(metrics):
    return metrics["two_centers"], metrics["fitted"], metrics["detected"]


def check(path, detector):
    totals = {key: Counter() for key in ("center", "full", "search")}
    for _, frame in frames(path):
        center = coverage(center_view(frame), detector)
        totals["center"].update(center)
        full = coverage(letterbox(frame), detector)
        totals["full"].update(full)
        best = max((center, full), key=rank)
        if not best["two_centers"]:
            detail = detail_view(frame)
            if detail is not None:
                extra = coverage(detail, detector)
                best = max((best, extra), key=rank)
        totals["search"].update(best)
    for mode, counts in totals.items():
        print(path.name, mode, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    detector = Detector(cuda=args.cuda)
    for path in args.videos:
        check(path, detector)
