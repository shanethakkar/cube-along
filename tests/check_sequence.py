"""Controlled 20-turn test with three grips and a mid-turn reversal."""

import argparse
from pathlib import Path

from check_angles import project
from test_layers import frame
from cubealong.calibration import ORDER, Palette
from cubealong.continuity import CubeMemory
from cubealong.estimation import sticker_map
from cubealong.faces import Detector
from cubealong.geometry import COLORS, SOLVED, moved
from cubealong.perception import LearnedReader, supplement
from cubealong.probe import Probe
from cubealong.refine import cube_grids
from cubealong.tracking import common_length


MOVES = "R R' U R U' R' F U F' L D L' B D' B' R F R' U L".split()


def sequence():
    """The scorer alone sees the scripted turns and the state after each hold."""
    state = SOLVED
    yaw, tilt = 32, 23

    def sample(move="U", angle=0, repeats=1, endpoint=False):
        image = frame(state, move, angle, yaw, tilt)
        # The control gets exact grid geometry only while the layers are flush.
        known = [] if angle else [(.99, xy) for _, xy in project(yaw, tilt, 614.4)]
        return image, repeats, known, state if endpoint else None

    yield sample(repeats=12)
    for i, move in enumerate(MOVES):
        if i in (6, 13):
            for _ in range(9):
                yaw += -8 if i == 6 else 8
                tilt += 1 if i == 6 else 0
                yield sample()
            yield sample(repeats=8)
        if i == 9:
            for angle in (14, 28, 42, 28, 14):
                yield sample("R", angle)
            yield sample(repeats=8)
        for angle in (15, 30, 45, 60, 75):
            yield sample(move, angle)
        state = moved(state, move)
        yield sample(repeats=12, endpoint=True)


def check(reader, detector):
    palette = Palette({f: [COLORS[f][::-1]]*9 for f in ORDER})
    runs = {key: (Probe(estimate=True), CubeMemory(), []) for key in
            ("known grids", "baseline", "corners", "supplement")}
    ms = 0
    for image, repeats, known, expected in sequence():
        baseline = detector(image)
        learned, prob = reader.predict(image)
        sources = {"known grids": known, "baseline": baseline,
                   "corners": learned, "supplement": baseline}
        for name, (probe, memory, holds) in runs.items():
            for j in range(repeats):
                time = ms+40*j
                faces = cube_grids(time, image, sources[name], palette, memory)
                if name == "supplement":
                    faces = supplement(faces, prob, image.shape)
                sample, _, _ = probe.step(time, faces, image)
            if expected is not None:
                holds.append(probe.locked and sample["decision"] != "rescan"
                             and sticker_map(probe.tracker.state) == expected)
        ms += repeats*40
    for name, (probe, _, holds) in runs.items():
        print(name, dict(matching_holds=sum(holds), exact_prefix=common_length(probe.moves, MOVES),
                         moves=probe.moves, rescan=probe.first_pause is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for PyTorch")
    args = parser.parse_args()
    check(LearnedReader(args.checkpoint, "cuda" if args.cuda else "cpu"), Detector())
