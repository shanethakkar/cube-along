"""Compare grip continuity and turn decisions on the same recorded observations."""

import argparse
from collections import Counter
from itertools import chain, zip_longest
import json
from pathlib import Path

import cv2
import numpy as np

from cubealong.estimation import StateTracker
from cubealong.model_view import CubeView
from cubealong.motion import Flow
from cubealong.tracking import measured_faces
from cubealong.visibility import screen


def align(rows, frames):
    """Match by index, falling back to nearest time for older captures."""
    rows, frames = iter(rows), iter(frames)
    first = next(rows, None)
    if first is None:
        raise ValueError("Empty log")
    rows = chain((first,), rows)
    if first.get("sync") == "index":
        for i, (row, frame) in enumerate(zip_longest(rows, frames)):
            if row is None or frame is None or row["frame"] != i:
                raise ValueError(f"Video and log disagree at frame {i}")
            yield row, frame[1]
        return
    near = next(frames, None)
    if near is None:
        raise ValueError("Empty video")
    following = next(frames, None)
    for row in rows:
        ms = row["ms"]
        while following and abs(following[0]-ms) < abs(near[0]-ms):
            near, following = following, next(frames, None)
        if abs(near[0]-ms) > 100:
            raise ValueError(f"No matching frame near {ms} ms")
        yield row, near[1]


def video(capture):
    while True:
        ok, image = capture.read()
        if not ok:
            return
        yield capture.get(cv2.CAP_PROP_POS_MSEC), image


def measure(samples, learned=None):
    if learned is not None:
        from cubealong.perception import supplement
    tracker, model = StateTracker(), CubeView()
    counts = Counter()
    moves = []
    steps = []
    for row, image in samples:
        if "faces" not in row or "flow" not in row:
            raise ValueError("Recording must include measured faces and motion")
        ms = row["ms"]
        faces = measured_faces(row)
        if image is not None:
            faces = screen(image, faces)
            if learned is not None and any("?" in f.stickers and not f.projected for f in faces):
                _, prob = learned.predict(image)
                filled = supplement(faces, prob, image.shape)
                counts["added_labels"] += sum(a.stickers.count("?")-b.stickers.count("?")
                                              for a, b in zip(faces, filled))
                faces = filled
        flow = Flow(**row["flow"]) if row["flow"] else None
        start = len(tracker.moves)
        result = tracker.step(ms, faces, flow)
        counts["frames"] += 1
        counts["ambiguous_grip"] += int(result.get("ambiguous_grip", False))
        counts["two_or_more_faces"] += int(result["faces"] >= 2)
        counts[result["grip"]] += 1
        counts["recovered"] += int(result.get("recovered_layout", False))
        moves.extend((ms, move) for move in tracker.moves[start:])
        if tracker.locked and result["decision"] != "rescan":
            previous = model.rotation
            continued = tracker.orientation.rotation if result["grip"] == "continued" else None
            model.follow(ms, *tracker.observation, tracker.moves, continued=continued)
            if model.seen == ms:
                counts["display_updates"] += 1
                if previous is not None:
                    cosine = ((previous*model.rotation).sum()-1)/2
                    steps.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return dict(counts=counts, moves=moves, jumps_over_90=sum(float(a) > 90 for a in steps),
                p95_display_degrees=round(float(np.percentile(steps, 95)), 2) if steps else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--rescreen", action="store_true",
                        help="Estimate occlusion from the video for legacy measurements")
    parser.add_argument("--learned", type=Path, help="Also try filling missing colors from the video")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for PyTorch")
    args = parser.parse_args()
    learned = None
    if args.learned:
        from cubealong.perception import LearnedReader
        learned = LearnedReader(args.learned, "cuda" if args.cuda else "cpu")
    with (args.recording/"frames.jsonl").open() as stream:
        rows = map(json.loads, stream)
        if args.rescreen or learned is not None:
            capture = cv2.VideoCapture(str(args.recording/"camera.mp4"))
            try:
                report = measure(align(rows, video(capture)), learned)
            finally:
                capture.release()
        else:
            report = measure((row, None) for row in rows)
    print(json.dumps(report))
