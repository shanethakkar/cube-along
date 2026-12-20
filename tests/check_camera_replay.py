"""Replay a calibrated webcam reader without opening a camera. Uses public clips."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import cv2

from check_settled import CLIP, check
from compare_qbr import NAMES, palette, samples
from cubealong.bridge import GridMemory
from cubealong.calibration import Palette
from cubealong.continuity import CubeMemory
from cubealong.faces import Detector, Lighting, read_grids, resample
from cubealong.motion import Motion
from cubealong.refine import cube_grids
from cubealong.review import letterbox


def extract(cache, clip, *, cuda=False):
    path = clip/"video.mp4"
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


def measure(cache, output, clip, *, preset=False, bridge=False, estimate=False):
    # The recording has no scan. Use the color examples from a different
    # clip. No turn information enters the detector or the color reader.
    lighting = Lighting() if preset else None
    calibrated = None
    if not preset:
        colors = palette(list(samples()), None)
        calibrated = Palette({f: [colors[name]]*9 for f, name in NAMES.items()})
    motion = Motion()
    memory = CubeMemory() if estimate else GridMemory() if bridge else None
    path = clip/"video.mp4"
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    video = cv2.VideoCapture(str(path))
    try:
        with cache.open() as stream, output.open("x") as dest:
            header = json.loads(next(stream))
            if header["sha256"] != digest or header["stride"] != 4:
                raise ValueError("Use a stride-four cache from the same video")
            if memory:
                header["bridge"] = True
            if estimate:
                header["estimate"] = True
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
                image = letterbox(raw)
                ms = 1000*i/header["fps"]
                if estimate:
                    faces = cube_grids(ms, image, detected, calibrated, memory)
                else:
                    faces = read_grids(image, detected, lighting, palette=calibrated)
                    if lighting and lighting.finish_frame():
                        faces = resample(image, faces)
                    if memory:
                        faces = memory.step(ms, image, faces, calibrated)
                flow = motion.step(ms, image, faces)
                rows = []
                for f in faces:
                    row = dict(corners=f.corners.tolist(), stickers=f.stickers, confidence=f.confidence)
                    if f.projected:
                        row["projected"] = True
                    if f.votes is not None:
                        row["votes"] = f.votes.round(4).tolist()
                    if f.visibility is not None:
                        row["visibility"] = f.visibility.tolist()
                    rows.append(row)
                print(json.dumps(dict(frame=i, faces=rows, flow=asdict(flow) if flow else None)), file=dest)
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", type=Path, default=CLIP)
    parser.add_argument("--preset", action="store_true", help="Use automatic lighting profiles")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--bridge", action="store_true", help="Remeasure temporarily missing adjacent sides")
    parser.add_argument("--estimate", action="store_true", help="Use the live estimator's geometry and visibility checks")
    args = parser.parse_args()
    if (args.bridge or args.estimate) and args.preset:
        parser.error("--bridge and --estimate require calibrated colors")
    if not args.cache.exists():
        extract(args.cache, args.clip, cuda=args.cuda)
    measure(args.cache, args.output, args.clip, preset=args.preset, bridge=args.bridge, estimate=args.estimate)
    if not args.estimate and args.clip.resolve() == CLIP.resolve():
        check(args.output, temporal=args.bridge)
