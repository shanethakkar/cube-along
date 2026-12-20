"""Check the perspective grid against the existing manual pixel annotations."""

import cv2
import numpy as np

from check_recording import CASES, VIDEO
from cubealong.faces import Detector, SQUARE, read_grids
from cubealong.pose import fit_pose
from cubealong.review import letterbox


def classify(faces, x, y):
    for face in faces:
        matrix = cv2.getPerspectiveTransform(face.corners, SQUARE)
        u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), matrix)[0, 0]
        if 0 <= u < 3 and 0 <= v < 3:
            return face.stickers[int(v)*3+int(u)]
    return "?"


def main():
    model = Detector()
    video = cv2.VideoCapture(str(VIDEO))
    counts = []
    for index, _, points in CASES:
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = video.read()
        if not ok:
            raise ValueError("Run bash scripts/fetch-samples.sh first")
        frame = letterbox(image)
        faces = read_grids(frame, model(frame))
        pose = fit_pose(faces, frame.shape)
        kept = pose.faces if pose else []
        found = [classify(kept, x, y) for x, y, _ in points]
        counts.append([sum(a == b for a, (_, _, b) in zip(found, points) if b),
                       found[:-1].count("?"), int(found[-1] == "?")])
        print(index, len(kept), "faces", "".join(found), "at marked points")
    video.release()
    correct, unknown, rejected = np.sum(counts, axis=0)
    print(f"Colors correct {correct}/30, unknown {unknown}/30, hands rejected {rejected}/6")


if __name__ == "__main__":
    main()
