"""Build independent geometry targets from manually marked public frames.

Cubed Data V1 © 2026 Manas (https://github.com/KingBobJoeIV).
https://huggingface.co/datasets/cubed-core/cubed-data-v1
These annotations of resized frames are available under CC BY-SA 4.0
https://creativecommons.org/licenses/by-sa/4.0/
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .faces import Face
from .pose import POINTS, camera_matrix, fit_pose
from .review import letterbox
from .teacher import TRAIN

# Video prefix, zero-based frame, vertices in 432 x 768 portrait pixels.
# ABCD and BAEF share an edge. G completes either ADGE or CBFG.
MARKS = [
    ("0565", 3800, [169, 514, 327, 470, 320, 622, 181, 664, 110, 445, 240, 415]),
    ("4477", 2280, [230, 487, 324, 438, 277, 574, 201, 629, 108, 409, 214, 380, 88, 542]),
    ("4477", 4468, [166, 433, 312, 449, 288, 593, 136, 588, 143, 401, 259, 415, 123, 542]),
    ("4990", 2480, [149, 372, 289, 427, 230, 571, 87, 529, 121, 349, 244, 387, 73, 489]),
    ("4990", 3648, [173, 410, 300, 460, 236, 592, 101, 557, 137, 369, 246, 413, 60, 502]),
    ("4a46", 3236, [56, 521, 190, 494, 259, 648, 109, 651, 135, 442, 247, 415, 298, 539]),
    ("4c13", 1192, [227, 441, 393, 521, 290, 656, 136, 596, 201, 368, 338, 441, 125, 524]),
    ("4e8d", 2672, [127, 422, 275, 498, 224, 663, 82, 569, 213, 402, 337, 456, 287, 593]),
    ("513b", 1416, [240, 505, 352, 354, 399, 476, 315, 603, 126, 447, 223, 331, 209, 547]),
    ("581d", 1740, [227, 437, 360, 409, 341, 547, 209, 591, 120, 377, 260, 357]),
    ("581d", 2732, [190, 548, 358, 488, 347, 633, 202, 703, 127, 452, 264, 411, 146, 587]),
    ("5dca", 1000, [116, 391, 287, 447, 211, 537, 56, 501, 130, 292, 278, 346, 84, 410]),
    ("5dca", 2412, [142, 409, 305, 436, 270, 593, 107, 563, 117, 352, 244, 379, 80, 486]),
    ("5dca", 3224, [162, 479, 316, 489, 273, 643, 126, 651, 119, 418, 242, 435, 88, 565]),
    ("64b5", 1292, [170, 378, 305, 501, 203, 644, 95, 505, 253, 378, 370, 475, 279, 584]),
    ("64b5", 2384, [181, 444, 331, 439, 322, 601, 170, 619, 125, 411, 247, 408, 119, 555]),
    ("64b5", 3848, [192, 476, 350, 481, 306, 632, 154, 631, 153, 400, 281, 408, 124, 541]),
    ("650b", 736, [157, 387, 348, 403, 336, 559, 175, 527, 219, 315, 371, 325]),
    ("650b", 1400, [161, 413, 319, 426, 330, 574, 183, 554, 222, 354, 354, 355, 363, 494]),
    ("9d59", 1784, [126, 463, 278, 393, 305, 512, 177, 596, 78, 412, 197, 353, 125, 533]),
    ("9d59", 3000, [140, 494, 302, 468, 299, 586, 136, 619, 109, 397, 242, 386, 107, 519]),
]


def rigid_faces(vertices, shape):
    pts = np.float32(vertices).reshape(-1, 2)
    sides = [[0, 1, 2, 3], [1, 0, 4, 5]]
    if len(pts) == 7:
        left = [0, 3, 6, 4]
        sides.append(left if cv2.contourArea(pts[left], oriented=True) > 0 else [2, 1, 5, 6])
    faces = [Face(1, quad, "?"*9) for quad in pts[sides]]
    poses = [fit_pose(faces, shape, f) for f in (480, 600, 750, 900, 1200, 1600)]
    valid = [p for p in poses if p and len(p.faces) == len(faces) and p.error <= 6.5]
    if not valid:
        raise ValueError("Inconsistent cube geometry")
    pose = min(valid, key=lambda p: p.error)
    cells = np.asarray(POINTS)[np.stack(pose.cells)]
    center = cells[:, 4:5]
    outer = center + 1.5*(cells[:, [0, 2, 8, 6]]-center)
    uv = (outer @ pose.rotation.T + pose.translation) @ camera_matrix(shape, pose.focal).T
    return uv[:, :, :2]/uv[:, :, 2:], pose


def build(root, dest):
    dest.mkdir(parents=True)
    rows = []
    for key, index, marks in MARKS:
        if key not in TRAIN:
            raise ValueError("Expected training video")
        clip, = root.glob(key+"*")
        path = clip/"video.mp4"
        rights = json.loads((clip/"rights_record.json").read_text())
        info, = [a for a in rights["artifacts"] if a["path"] == f"captures/{clip.name}/video.mp4"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if info["public_license"] != "CC-BY-SA-4.0" or digest != info["sha256"]:
            raise ValueError("Unexpected license or video")
        video = cv2.VideoCapture(str(path))
        try:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if not ok or int(video.get(cv2.CAP_PROP_POS_FRAMES)) != index+1:
                raise ValueError("Cannot locate marked frame")
        finally:
            video.release()
        image = letterbox(frame)
        quads, pose = rigid_faces(marks, image.shape)
        name = f"{key}-{index}.png"
        if not cv2.imwrite(str(dest/name), image):
            raise OSError(name)
        rows.append(dict(image=name, source=digest, frame=index, rms=pose.error,
                         rotation=pose.rotation.tolist(), translation=pose.translation.tolist(),
                         focal=pose.focal, faces=[dict(quad=q.tolist(), labels="?"*9) for q in quads]))
    (dest/"train.json").write_text(json.dumps(rows))
    print(len(rows), "frames", sum(len(row["faces"]) for row in rows), "faces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local-data/cubed-v1/captures"))
    args = parser.parse_args()
    build(args.root, args.dest)
