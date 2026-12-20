"""Check synthetic transfer on unseen seeds, labeled pixels and arbitrary local clips."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from check_grids import classify
from check_recording import CASES, VIDEO
from check_views import frames
from cubealong.faces import Detector, read_grids
from cubealong.perception import LearnedReader, sample_colors, supplement
from cubealong.probe import center_view
from cubealong.review import letterbox
from cubealong.settled import observation
from cubealong.synthetic import SIZE, render
from cubealong.vision import FACES


def matches(faces, predictions):
    """Match once per target, allowing cyclic shifts but no mirror flips."""
    remaining = list(faces)
    matched = 0
    for _, prediction in predictions:
        if not remaining:
            break
        errors = [min(np.sqrt(np.mean(np.sum((prediction-np.roll(face, k, 0))**2, axis=1)))
                      for k in range(4))/np.sqrt(cv2.contourArea(face)) for face in remaining]
        if min(errors) <= .10:
            remaining.pop(int(np.argmin(errors)))
            matched += 1
    return matched


def simulated(reader, count):
    if any(seeds and seeds.start < count for seeds in [reader.training, *reader.ancestors]):
        raise ValueError("Validation seeds overlap training")
    totals = Counter()
    for seed in range(count):
        scene = render(seed)
        grids, prob = reader.predict(scene.image, SIZE)
        actual = scene.labels[::2, ::2]
        predicted = prob.argmax(2)
        predicted[prob.max(2) < .6] = 0
        totals.update(images=1, faces=len(scene.faces), proposals=len(grids),
                      matched=matches(scene.faces, grids),
                      visible=int(np.count_nonzero(actual)),
                      predicted=int(np.count_nonzero(predicted)),
                      correct=int(np.count_nonzero((actual == predicted) & (actual != 0))))
    print("Simulation", dict(totals), flush=True)


def mark(counts, expected, predicted):
    if expected:
        counts["correct" if predicted == expected else "unknown" if predicted == "?" else "wrong"] += 1
    else:
        counts["hand_rejected" if predicted == "?" else "hand_read"] += 1


def compare(reader, samples, name):
    counts = {tag: Counter() for tag in ("baseline", "corners", "supplement", "pixels")}
    for image, baseline, points in samples:
        learned, prob = reader.predict(image)
        original = read_grids(image, baseline)
        for tag, faces in (("baseline", original), ("corners", read_grids(image, learned)),
                           ("supplement", supplement(original, prob, image.shape))):
            sample, pose, fits = observation(faces)
            result = counts[tag]
            result.update(frames=1, fitted=int(pose is not None),
                          direct=int(len(fits) == 1 and sample["visible"] >= 10))
            for x, y, expected in points:
                mark(result, expected, classify(pose.faces if pose else [], x, y))
        for x, y, expected in points:
            scores = sample_colors(prob, image.shape, [[[x, y]]])[0, 0]
            color = FACES[scores.argmax()] if scores.max() >= .6 else ""
            mark(counts["pixels"], expected, color or "?")
    for tag, totals in counts.items():
        if totals:
            print(name, tag, dict(totals), flush=True)


def annotated(detector):
    video = cv2.VideoCapture(str(VIDEO))
    try:
        for index, _, points in CASES:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, raw = video.read()
            if not ok:
                raise ValueError("Fetch the evaluation clip with scripts/fetch-samples.sh")
            image = letterbox(raw)
            yield image, detector(image), points
    finally:
        video.release()


def videos(detector, paths, marks):
    for path in paths:
        for index, frame in frames(path):
            image = center_view(frame)
            yield image, detector(image), marks.get((path.resolve(), index), [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("videos", type=Path, nargs="*")
    parser.add_argument("--marks", type=Path, help="Optional JSON list of [video, frame, [[x,y,label],...]]")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for PyTorch")
    parser.add_argument("--seeds", type=int, default=512)
    args = parser.parse_args()
    reader = LearnedReader(args.checkpoint, "cuda" if args.cuda else "cpu")
    simulated(reader, args.seeds)
    baseline = Detector()
    compare(reader, annotated(baseline), "Labeled video")
    if args.videos:
        labels = json.loads(args.marks.read_text()) if args.marks else []
        marks = {(Path(p).resolve(), i): points for p, i, points in labels}
        compare(reader, videos(baseline, args.videos, marks), "Local clips")
