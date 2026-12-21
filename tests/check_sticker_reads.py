"""Compare readers at fixed locations in sensor-aligned Cubed Data V1 frames."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from cubealong.pose import SLOTS
from cubealong.review import letterbox
from cubealong.settled import observation
from cubealong.surface import practice_grids
from cubealong.teacher import DEV, TEST, TRAIN
from cubealong.tracking import load_grids, measured_faces
from cubealong.vision import FACES


def compare(clip, grids, sequence):
    header, rows = load_grids(grids)
    with np.load(sequence) as data:
        times, events = data["times"], data["events"]
        states, layout = data["states"], data["layout"]
        with clip.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (header["sha256"] != digest or str(data["sha256"]) != digest or len(times) != len(rows)
                or not np.allclose(times, [r["frame"]*1000/header["fps"] for r in rows])):
            raise ValueError("Sensor sequence, grid times and video must match")
    counts = Counter()
    video = cv2.VideoCapture(str(clip))
    try:
        frame = -1
        for i, row in enumerate(rows):
            while frame < row["frame"]:
                if not video.grab():
                    raise ValueError("Missing video frame")
                frame += 1
            if np.min(abs(times[i]-events)) < 160:
                continue
            faces = [f for f in measured_faces(row) if not f.projected]
            _, pose, fits = observation(faces)
            if len(fits) != 1:
                continue
            ok, image = video.retrieve()
            if not ok:
                raise ValueError("Frame could not be decoded")
            candidate = practice_grids(letterbox(image), pose.faces, faces)
            # Fix grip and sticker locations before consulting sensor states.
            target = states[layout[i]][SLOTS[fits[0], np.array(pose.cells)]]
            for name, readings in (("original", pose.faces), ("practice", candidate)):
                for face, labels in zip(readings, target, strict=True):
                    for color, actual in zip(face.stickers, labels, strict=True):
                        result = "blank" if color == "?" else "correct" if color == FACES[actual] else "wrong"
                        counts[name+"_"+result] += 1
    finally:
        video.release()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("grids", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local-data/cubed-v1/captures"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    total = Counter()
    for key in {"train": TRAIN, "dev": DEV, "test": TEST}[args.split]:
        clip, = args.root.glob(key+"*/video.mp4")
        total.update(compare(clip, args.grids/(key+".jsonl"), args.teacher/key/"sequence.npz"))
    print(json.dumps(total, indent=2))
