"""Can past and current pixels flag a turn onset? Offline training experiment only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from check_settled import CLIP
from cubealong.demo import HEIGHT, WIDTH, render
from cubealong.geometry import SOLVED, TURNS, moved
from cubealong.review import letterbox
from cubealong.tracking import load_grids


def features(pair):
    """Coarse local color changes and motion, independent of the requested move."""
    a, b = pair
    change = cv2.absdiff(a, b).max(axis=2)
    flow = cv2.calcOpticalFlowFarneback(*(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in pair),
                                       None, .5, 2, 13, 2, 5, 1.1, 0)
    relative = flow - np.median(flow.reshape(-1, 2), axis=0)
    result = []
    for field in (change, np.linalg.norm(flow, axis=2), np.linalg.norm(relative, axis=2)):
        tiles = cv2.resize(np.float32(field), (4, 4), interpolation=cv2.INTER_AREA)
        result.extend(np.sort(tiles.ravel()))
    return result


def synthetic(seed, count):
    rng = np.random.default_rng(seed)
    data = []
    state = SOLVED
    for i in range(count):
        move = str(rng.choice(TURNS))
        state = moved(state, move)
        turn = i % 2
        action = move if turn else rng.choice([None, "y", "y'"])
        yaw, pitch = rng.uniform(-45, 45), rng.uniform(8, 43)
        tint = rng.uniform(.55, 1.1, size=3)
        pair = []
        for j in range(2):
            angles = (yaw+j*rng.normal(0, 2), pitch+j*rng.normal(0, 2))
            rgb = render(state, angles, action, j*rng.uniform(.14, .65))
            bgr = np.frombuffer(rgb, np.uint8).reshape(HEIGHT, WIDTH, 3)[:, 40:280, ::-1]
            image = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
            pair.append(np.uint8(np.clip(image*tint+rng.normal(0, 2, image.shape), 0, 255)))
        data.append((features(pair), turn))
    return data


def recorded(grids):
    header, rows = load_grids(grids)
    log = json.loads((CLIP/"clip_ble_ground_truth.json").read_text())
    path = CLIP/"video.mp4"
    with path.open("rb") as stream:
        if (header["sha256"] != log["clip"]["sha256"] or header["stride"] != 4
                or hashlib.file_digest(stream, "sha256").hexdigest() != header["sha256"]):
            raise ValueError("Expected the stride-four frame-labeled sample")
    events = np.array([row["frame"] for row in log["moves"]])
    cap = cv2.VideoCapture(str(path))
    previous = None
    train, test = [], []
    try:
        for row in rows:
            frame = row["frame"]
            for _ in range(4 if frame else 1):
                if not cap.grab():
                    raise ValueError("Incomplete recording")
            ok, raw = cap.retrieve()
            if not ok:
                raise ValueError("Frame decode failed")
            current = letterbox(raw)
            if previous is not None and row["faces"]:
                corners = np.vstack([f["corners"] for f in row["faces"]])
                center = tuple(corners.mean(axis=0))
                size = int(1.25*np.ptp(corners, axis=0).max())
                pair = [cv2.resize(cv2.getRectSubPix(im, (size, size), center), (64, 64),
                                   interpolation=cv2.INTER_AREA) for im in (previous, current)]
                # The label is a short activity window, not the move identity.
                target = int(np.any((frame >= events) & (frame-events < 16)))
                split = header["frames"]*2/3
                if abs(frame-split) > 60:
                    (train if frame < split else test).append((features(pair), target))
            previous = current
    finally:
        cap.release()
    return train, test


def score(train, test):
    x, y = zip(*train)
    inputs, labels = zip(*test)
    # Regularized logistic regression. Fit normalization only on the training block.
    x = np.array(x)
    center, scale = x.mean(axis=0), np.maximum(.001, x.std(axis=0))
    x = (x-center)/scale
    weights, bias = np.zeros(len(center)), 0.
    for _ in range(400):
        prob = 1/(1+np.exp(-np.clip(x @ weights+bias, -50, 50)))
        weights -= .08*(x.T @ (prob-y)/len(y)+.01*weights)
        bias -= .08*np.mean(prob-y)
    predicted = ((inputs-center)/scale @ weights+bias) >= 0
    hits = int(np.sum(predicted & (np.array(labels) == 1)))
    return dict(test=len(test), positives=sum(labels), hits=int(hits),
                precision=round(hits/max(1, int(predicted.sum())), 3),
                recall=round(hits/max(1, sum(labels)), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path)
    args = parser.parse_args()
    real, test = recorded(args.grids)
    simulated = synthetic(71, 400)
    for name, train in (("synthetic", simulated), ("real", real), ("both", simulated+real)):
        print(name, len(train), score(train, test))
