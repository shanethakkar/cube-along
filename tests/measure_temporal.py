"""Compare optional pretrained observations on identical camera crops, locally."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from cubealong.faces import SQUARE
from cubealong.motion import Flow, PROBES, sliding_band
from cubealong.occlusion import Fingers
from cubealong.review import letterbox
from cubealong.tracking import load_grids, measured_faces


class DenseMotion:
    """Estimate relative strip movement on the same probes used for sparse flow."""

    def __init__(self, size):
        import torch
        from torchvision.models import optical_flow as of
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if size == "small":
            model = of.raft_small(weights=of.Raft_Small_Weights.C_T_V2)
        else:
            model = of.raft_large(weights=of.Raft_Large_Weights.C_T_SKHT_V2)
        self.net = model.to(self.device).eval()
        self.previous = None

    def step(self, ms, image, faces):
        old = self.previous
        self.previous = (ms, image, faces[0]) if faces else None
        if old is None or not 0 < ms-old[0] <= 150:
            return None
        _, previous, face = old
        # Use one square region for both frames. Never fit the second
        # crop to the new position, which would remove real motion.
        center = face.corners.mean(axis=0)
        side = max(64., np.max(np.abs(face.corners-center))*2.8)
        zoom = 192/side
        matrix = np.column_stack((np.eye(2)*zoom, 96-center*zoom))
        pair = np.stack([cv2.warpAffine(im, matrix, (192, 192)) for im in (previous, image)])
        rgb = self.torch.from_numpy(pair[:, :, :, ::-1].copy()).permute(0, 3, 1, 2)
        rgb = rgb.to(self.device).float()/127.5-1
        with self.torch.inference_mode():
            flow = self.net(rgb[:1], rgb[1:])[-1][0].permute(1, 2, 0).cpu().numpy()
        points = face.project(PROBES).reshape(-1, 2)
        coords = np.float32((points-center)*zoom+96)
        delta = cv2.remap(flow, coords[None], None, cv2.INTER_LINEAR)[0]/zoom
        transform = cv2.getPerspectiveTransform(face.corners, SQUARE)
        shifted = cv2.perspectiveTransform((points+delta)[None], transform).reshape(PROBES.shape)
        cells = np.median(shifted-PROBES, axis=1)
        speed = np.linalg.norm(cells, axis=1)
        return Flow(bool(np.median(speed) > .10 or (speed > .12).sum() >= 2), sliding_band(cells))


def measure(video, grids, output, model):
    header, rows = load_grids(grids)
    with video.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != header["sha256"]:
            raise ValueError("Video and measurements must match")
    hands = model == "fingers"
    tracker = Fingers("checkpoints/hand_landmarker.task") if hands else DenseMotion(model)
    capture = cv2.VideoCapture(str(video))
    elapsed = []
    try:
        with output.open("x") as stream:
            print(json.dumps(dict(header, experiment=model)), file=stream)
            for row in rows:
                for _ in range(header["stride"] if row["frame"] else 1):
                    if not capture.grab():
                        raise ValueError("Missing video frame")
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError("Cannot decode video")
                image = letterbox(frame)
                faces = measured_faces(row)
                ms = row.get("ms", row["frame"]*1000/header["fps"])
                start = perf_counter()
                result = tracker.step(ms, image, faces)
                elapsed.append(1000*(perf_counter()-start))
                if hands:
                    row["covered"] = result
                else:
                    row["flow"] = asdict(result) if result else None
                print(json.dumps(row), file=stream)
    finally:
        capture.release()
        if hands:
            tracker.close()
    print(model, len(elapsed), "frames, median/p95 ms", np.percentile(elapsed, [50, 95]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("grids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["fingers", "small", "large"], required=True)
    measure(**vars(parser.parse_args()))
