"""Independent spot checks of manually located stickers, hands and intact planes.

Cubed Data V1 © 2026 Manas (https://github.com/KingBobJoeIV).
https://huggingface.co/datasets/cubed-core/cubed-data-v1
These annotations of resized frames are available under CC BY-SA 4.0
https://creativecommons.org/licenses/by-sa/4.0/
"""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from check_perception import compare, matches
from cubealong.faces import Detector
from cubealong.perception import LearnedReader
from cubealong.review import letterbox

# Frames at 25%, 50%, 75%. Coordinates relative to y=240 of the portrait view.
# Mark five stickers, one hand and an optional intact face before seeing predictions.
MARKS = {
    "813f": [
        ("LDULL", [232, 326, 223, 197, 275, 204, 231, 252, 279, 264, 158, 259],
         [146, 155, 306, 181, 302, 367, 132, 354]),
        ("DRFUB", [200, 209, 210, 253, 247, 259, 296, 260, 284, 214, 138, 268],
         [108, 179, 245, 185, 330, 230, 164, 230]),
        ("RDDRB", [261, 202, 276, 237, 251, 279, 307, 272, 237, 321, 177, 285], []),
    ],
    "872d": [
        ("FURBD", [131, 121, 171, 173, 131, 169, 94, 244, 248, 203, 118, 269], []),
        ("BDUFR", [166, 159, 207, 164, 277, 181, 245, 224, 286, 224, 138, 244],
         [101, 128, 227, 131, 313, 196, 164, 204]),
        ("RDFLL", [178, 182, 232, 203, 150, 197, 254, 271, 215, 319, 170, 280],
         [152, 158, 271, 192, 328, 260, 174, 224]),
    ],
    "8a74": [
        ("UFBLD", [231, 146, 179, 201, 157, 157, 200, 182, 248, 182, 122, 292],
         [140, 125, 231, 132, 335, 231, 259, 253]),
        ("LDRFU", [136, 227, 228, 196, 204, 245, 297, 297, 305, 263, 178, 307], []),
        ("BDDRL", [284, 216, 235, 207, 292, 251, 287, 292, 159, 359, 106, 205], []),
    ],
    "9a74": [
        ("LUFBD", [199, 110, 277, 59, 241, 179, 289, 147, 332, 204, 132, 254],
         [157, 95, 282, 24, 391, 175, 291, 286]),
        ("BRRBD", [210, 103, 253, 83, 303, 68, 263, 154, 204, 163, 169, 200], []),
        ("LFFBD", [214, 172, 268, 164, 319, 167, 183, 122, 229, 105, 143, 183],
         [100, 77, 241, 86, 355, 136, 161, 136]),
    ],
}


def frames(root):
    for key, marks in MARKS.items():
        clip, = root.glob(key+"*")
        video = cv2.VideoCapture(str(clip/"video.mp4"))
        try:
            for j, (labels, xy, corners) in enumerate(marks, 1):
                video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)*j/4))
                ok, frame = video.read()
                if not ok:
                    raise ValueError("Cannot read marked frame")
                pts = [(x, y+240, name) for x, y, name in zip(xy[::2], xy[1::2], [*labels, ""], strict=True)]
                quad = np.float32(corners).reshape(-1, 4, 2)+[0, 240]
                yield letterbox(frame), pts, quad.astype(np.float32)
        finally:
            video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local-data/cubed-v1/captures"))
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    digests = set()
    for key in MARKS:
        clip, = args.root.glob(key+"*")
        with (clip/"video.mp4").open("rb") as stream:
            digests.add(hashlib.file_digest(stream, "sha256").hexdigest())
    detector = Detector()
    examples = [(image, detector(image), pts, quad) for image, pts, quad in frames(args.root)]
    print("Marked planes", sum(len(q) for _, _, _, q in examples))
    print("Baseline matches", sum(matches(q, grids) for _, grids, _, q in examples))
    for path in args.models:
        reader = LearnedReader(path, "cuda" if args.cuda else "cpu")
        if reader.videos.intersection(digests):
            raise ValueError("Evaluation overlaps training")
        print(path.name, "learned matches", sum(matches(q, reader.predict(im)[0]) for im, _, _, q in examples))
        compare(reader, [(im, grids, pts) for im, grids, pts, _ in examples], path.name)
