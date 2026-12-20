"""Time a continuous sample stream including decode, grid detection and tracking."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .faces import GridReader
from .batch import recording_start
from .review import letterbox
from .tracking import Tracker


def benchmark(video, scramble, cuda=False, stride=4, samples=120, scan=None):
    if min(samples, stride) < 1 or not video.is_file():
        raise ValueError("Expected a local video and positive sample count and stride")
    reader = GridReader(cuda=cuda)
    cap = cv2.VideoCapture(str(video.resolve()))
    times = []
    try:
        tracker = Tracker(cap.get(cv2.CAP_PROP_FPS), scramble, scan)
        warmup = 10
        for i in range(samples + warmup):
            start = perf_counter()
            for _ in range(stride if i else 1):
                if not cap.grab():
                    raise ValueError("Video too short for this benchmark")
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Could not decode video")
            image = letterbox(frame)
            decoded = perf_counter()
            faces = reader(image)
            detected = perf_counter()
            tracker.step(i*stride, faces)
            end = perf_counter()
            if i >= warmup:
                times.append([decoded-start, detected-decoded, end-detected, end-start])
    finally:
        cap.release()
    data = np.array(times)
    stages = ("decode_resize", "grids", "tracking", "total")
    return dict(provider=reader.detect.net.get_providers()[0], samples=samples, stride=stride,
                samples_per_second=round(1/data[:, -1].mean(), 2),
                median_ms=dict(zip(stages, np.round(1000*np.median(data, axis=0), 2))),
                p95_total_ms=round(float(np.percentile(data[:, -1], 95))*1000, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("start_file", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()
    moves, scan = recording_start(json.loads(args.start_file.read_text()))
    print(json.dumps(benchmark(args.video, moves, args.cuda, args.stride, args.samples, scan), indent=2))
