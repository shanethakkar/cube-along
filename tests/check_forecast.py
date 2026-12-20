"""Hide a detected neighbor in recorded webcam frames and check its predicted position."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from check_tracking import align, video
from cubealong.calibration import Palette
from cubealong.continuity import CubeMemory
from cubealong.geometry import COLORS
from cubealong.tracking import measured_faces


class WithoutFlow(CubeMemory):
    def follow(self, ms, gray, camera):
        return False  # Simulate losing the seams as well as the second detection.


def compare(samples):
    # The live calibration is ephemeral. Use the same fixed colors for both runs.
    palette = Palette({f: [rgb[::-1]]*9 for f, rgb in COLORS.items()})
    memories = [WithoutFlow(predict=predict) for predict in (False, True)]
    counts = Counter()
    for row, image in samples:
        faces = [f for f in measured_faces(row) if not f.projected]
        test = (memories[1].previous is not None and len(faces) == 2
                and all(f.stickers[4] != "?" for f in faces))
        if test:
            counts["withheld"] += 1
        for label, memory in zip(("baseline", "forecast"), memories):
            out = memory.step(row["ms"], image, faces[:1] if test else faces, palette)
            if not test:
                continue
            for face in out:
                if not face.projected:
                    continue
                target = faces[1]
                distance = min(np.linalg.norm(face.corners-np.roll(target.corners, k, 0), axis=1).max()
                               for k in range(4))
                same = (face.stickers[4] == target.stickers[4]
                        and distance <= .2*np.sqrt(cv2.contourArea(target.corners)))
                counts[label+("_agree" if same else "_disagree")] += 1
            # Keep the next trial independent of both estimates.
            memory.last_direct = memory.anchor = memory.previous = None
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    with (args.recording/"frames.jsonl").open() as stream:
        capture = cv2.VideoCapture(str(args.recording/"camera.mp4"))
        try:
            print(json.dumps(compare(align(map(json.loads, stream), video(capture)))))
        finally:
            capture.release()
