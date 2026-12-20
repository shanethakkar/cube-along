"""Optional manual spot check of Cubed Data V1 recording 079b18ce.

Coordinates were marked on six unprocessed frames, before viewing the corresponding
detector output. Recording © 2026 Manas (https://github.com/KingBobJoeIV),
https://huggingface.co/datasets/cubed-core/cubed-data-v1, CC BY-SA 4.0.
The added annotations are available under https://creativecommons.org/licenses/by-sa/4.0/.
"""

from pathlib import Path
from statistics import mean

import cv2

from cubealong.review import letterbox
from cubealong.vision import FACES, observe

VIDEO = Path("local-data/cubed-v1/captures/079b18ce0cf14f89bb68fc725e6873db/video.mp4")
# Coordinates in the 432 x 768 review frame. Inclusive left/top, exclusive right/bottom.
# Approximate box around the visible cube, five clearly visible stickers and one hand.
CASES = [
    (383, (149, 377, 391, 629),
     [(180, 465, "D"), (233, 470, "R"), (291, 469, "F"), (186, 528, "B"), (246, 519, "L"), (310, 550, "")]),
    (1151, (116, 414, 380, 676),
     [(151, 549, "L"), (177, 605, "R"), (252, 505, "F"), (313, 475, "B"), (309, 443, "U"), (303, 534, "")]),
    (1918, (165, 426, 432, 687),
     [(234, 491, "L"), (278, 498, "B"), (327, 475, "D"), (287, 559, "R"), (183, 494, "D"), (319, 613, "")]),
    (2686, (129, 418, 338, 598),
     [(183, 445, "R"), (227, 444, "F"), (177, 490, "B"), (214, 559, "B"), (309, 451, "F"), (235, 521, "")]),
    (3453, (158, 420, 391, 646),
     [(211, 466, "U"), (269, 496, "B"), (185, 542, "F"), (271, 598, "D"), (351, 551, "L"), (128, 528, "")]),
    (4221, (148, 454, 361, 683),
     [(188, 532, "F"), (255, 520, "R"), (180, 642, "D"), (255, 640, "B"), (338, 572, "R"), (309, 611, "")]),
]


def overlap(predicted, target):
    if predicted is None:
        return 0
    x, y, w, h = predicted
    l, t, r, b = target
    area = max(0, min(x+w, r) - max(x, l)) * max(0, min(y+h, b) - max(y, t))
    return area / (w*h + (r-l)*(b-t) - area)


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise SystemExit("Download the evaluation clip first using scripts/fetch-samples.sh")
    ious, colors, hands = [], [], []
    for index, box, points in CASES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Failed to read frame {index}")
        result = observe(letterbox(image))
        ious.append(overlap(result.box, box))
        print(f"frame {index}    box IoU {ious[-1]:.3f}")
        for x, y, expected in points:
            label = FACES[result.labels[y, x]]
            if expected:
                colors.append(label == expected)
            else:
                hands.append(label == "")
            if label != expected:
                print(f"  ({x}, {y}) expected {expected!r}, got {label!r}")
    cap.release()
    print(f"Mean IoU {mean(ious):.3f}  correct colors {sum(colors)}/{len(colors)}  "
          f"hands rejected {sum(hands)}/{len(hands)}")


if __name__ == "__main__":
    main()
