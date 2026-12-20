"""Check calibration against the same annotated points as the Qbr comparison."""

from collections import Counter

from check_grids import classify
from compare_qbr import NAMES, palette, samples
from cubealong.calibration import Palette
from cubealong.faces import read_face


def check(records, calibrate):
    counts = Counter()
    for i, (image, faces, points) in enumerate(records):
        colors = None
        if calibrate:
            # Proxy only. The footage has no guided six-face scan, so use
            # marked examples from the other five frames as center samples.
            bgr = palette(records, i)
            colors = Palette({f: [bgr[name]]*9 for f, name in NAMES.items()})
        grids = [read_face(image, face.corners, palette=colors) for face in faces]
        grids = [g for g in grids if g is not None]
        for x, y, label in points:
            observed = classify(grids, x, y)
            if not label:
                counts["hand rejected" if observed == "?" else "hand labeled"] += 1
            elif observed == "?":
                counts["unknown"] += 1
            else:
                counts["correct" if observed == label else "wrong"] += 1
    return dict(counts)


if __name__ == "__main__":
    data = list(samples())
    print("Standard", check(data, False))
    print("Calibrated", check(data, True))
