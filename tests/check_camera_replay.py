"""Replay a calibrated webcam reader without opening a camera. Uses public clips."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from check_settled import CLIP, check
from compare_qbr import NAMES, palette, samples
from cubealong.calibration import Palette
from cubealong.faces import Detector, read_grids
from cubealong.review import letterbox


def extract(cache, *, cuda=False):
    path = CLIP/"video.mp4"
    video = cv2.VideoCapture(str(path))
    detector = Detector(cuda=cuda)
    with path.open("rb") as stream:
        header = dict(sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                      fps=video.get(cv2.CAP_PROP_FPS), stride=4,
                      frames=int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
    try:
        with cache.open("x") as stream:
            print(json.dumps(header), file=stream)
            for i in range(header["frames"]):
                if not video.grab():
                    raise ValueError(f"Missing frame {i}")
                if i%4:
                    continue
                ok, raw = video.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i}")
                corners = [(score, points.tolist()) for score, points in detector(letterbox(raw))]
                print(json.dumps([i, corners]), file=stream)
    finally:
        video.release()


def measure(cache, output):
    # The recording has no scan. Use the color examples from a different
    # clip. No turn information enters the detector or the color reader.
    colors = palette(list(samples()), None)
    calibrated = Palette({f: [colors[name]]*9 for f, name in NAMES.items()})
    video = cv2.VideoCapture(str(CLIP/"video.mp4"))
    try:
        with cache.open() as stream, output.open("x") as dest:
            header = json.loads(next(stream))
            print(json.dumps(header), file=dest)
            for i in range(header["frames"]):
                if not video.grab():
                    raise ValueError(f"Missing frame {i}")
                if i%4:
                    continue
                index, detected = json.loads(next(stream))
                ok, raw = video.retrieve()
                if index != i or not ok:
                    raise ValueError(f"Cannot match frame {i}")
                faces = read_grids(letterbox(raw), detected, palette=calibrated)
                rows = [dict(corners=f.corners.tolist(), stickers=f.stickers, confidence=f.confidence)
                        for f in faces]
                print(json.dumps(dict(frame=i, faces=rows)), file=dest)
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not args.cache.exists():
        extract(args.cache, cuda=args.cuda)
    measure(args.cache, args.output)
    check(args.output)
