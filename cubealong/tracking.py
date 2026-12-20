"""Camera-only orientation tracking and bounded search over legal turns.

The search sees an initial configuration and time-ordered face observations.
Its best path is provisional and may change when more stickers become visible.
"""

import json
from dataclasses import dataclass

import numpy as np

from .faces import Face
from .geometry import SOLVED, TURNS, moved
from .pose import CENTER, INDEX, POINTS, ROTATIONS, SLOTS, fit_pose
from .vision import FACES

# ROTATIONS maps local geometry to puzzle coordinates. Invert the sticker
# permutation to express a partial color reading in puzzle coordinates.
CANONICAL = SLOTS.argsort(axis=1)
ACTIONS = ("", *TURNS)
HALF_TURNS = [i for i, move in enumerate(ACTIONS) if move.endswith("2")]
PERMUTATIONS = np.array([[state[p] for p in POINTS] for state in
                         [INDEX] + [moved(INDEX, move) for move in TURNS]])


def initial_state(scramble):
    state = SOLVED
    for move in scramble:
        if move not in TURNS:
            raise ValueError(f"Unsupported move {move!r}")
        state = moved(state, move)
    return np.array([FACES.index(state[p]) for p in POINTS], np.uint8)


@dataclass
class Reading:
    rotation: np.ndarray
    colors: np.ndarray


class Grip:
    """Resolve the camera's local axes using center colors and rotation continuity."""

    def __init__(self):
        self.rotation = None
        self.last_seen = None

    def follow(self, pose, ms, estimate):
        if pose is None:
            return None
        colors = pose.colors[CANONICAL]
        rotations = pose.rotation @ ROTATIONS.transpose(0, 2, 1)
        centers = colors[:, CENTER]
        bad = (centers != 0) & (centers != np.arange(1, 7))
        # Orange and red can cross the hue boundary under shadows. A single
        # uncertain warm center should not flip a tracked grip by 180 degrees.
        warm = bad & (centers <= 2) & (np.arange(1, 7) <= 2)
        errors = (bad & ~warm).sum(axis=1)
        if self.rotation is None or ms - self.last_seen > 250:
            # Avoid inventing a grip after a gap. Require a unique registration.
            mismatch = ((colors != 0) & (colors != estimate)).sum(axis=1)
            cost = bad.sum(axis=1)*4 + mismatch
            if np.count_nonzero(cost == cost.min()) != 1:
                return None
        else:
            trace = (self.rotation*rotations).sum(axis=(1, 2))
            degrees = np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))
            # A moving top layer can look like the whole grip rotating. Check
            # whether each pose is compatible with the last state or one turn.
            visible = np.flatnonzero(pose.colors)
            observations = pose.colors[visible]
            candidates = estimate[PERMUTATIONS][:, SLOTS[:, visible]]
            mismatch = (candidates != observations).sum(axis=2).min(axis=0)
            cost = errors*4 + warm.sum(axis=1) + np.minimum(degrees/24, 4) + .8*mismatch
        k = int(cost.argmin())
        colors[k, CENTER[warm[k]]] = 0
        if errors[k] or np.count_nonzero(colors[k]) < 3:
            return None
        self.rotation = rotations[k]
        self.last_seen = ms
        return Reading(self.rotation, colors[k])


class MoveBeam:
    """Keep distinct possible configurations, each with its lowest-cost history."""

    def __init__(self, start, width=500):
        self.width = width
        self.states = start[None, :]
        self.costs = np.zeros(1)
        self.paths = [()]

    def update(self, index, colors):
        visible = np.flatnonzero(colors)
        if len(visible) < 3:
            return
        predicted = self.states[:, PERMUTATIONS[:, visible]]
        mismatch = (predicted != colors[visible]).sum(axis=2)
        # Bound the influence of any one blurred frame. Charge for adding a
        # turn, and more if the turn doesn't explain any additional pixels.
        scores = .99*self.costs[:, None] + np.minimum(mismatch, 4)
        scores[:, 1:] += 5 * (1 + np.maximum(0, 1 + mismatch[:, 1:] - mismatch[:, :1]))
        # A half turn costs more than a quarter but less than two separate
        # turns. This discourages invented 180-degree jumps under occlusion.
        scores[:, HALF_TURNS] += 3
        paths, states, costs = [], [], []
        seen = set()
        for flat in np.argsort(scores.ravel()):
            parent, action = divmod(int(flat), len(ACTIONS))
            candidate = self.states[parent, PERMUTATIONS[action]]
            key = candidate.tobytes()
            if key in seen:
                continue
            seen.add(key)
            states.append(candidate)
            costs.append(scores[parent, action])
            path = self.paths[parent]
            paths.append(path + ((index, ACTIONS[action]),) if action else path)
            if len(paths) == self.width:
                break
        self.paths = paths
        self.states = np.array(states)
        self.costs = np.array(costs) - costs[0]


def load_grids(path):
    with path.open() as stream:
        header = json.loads(next(stream, "{}"))
        rows = [json.loads(line) for line in stream]
    if (not rows or header["stride"] < 1 or header["fps"] <= 0 or
            [r["frame"] for r in rows] != list(range(0, header["frames"], header["stride"]))):
        raise ValueError("Incomplete or out-of-order grid measurements")
    return header, rows


def decode(header, rows, scramble):
    beam = MoveBeam(initial_state(scramble))
    grip = Grip()
    timeline = []
    revisions = 0
    for row in rows:
        index = row["frame"]
        faces = [Face(f["confidence"], np.float32(f["corners"]), f["stickers"])
                 for f in row["faces"]]
        pose = fit_pose(faces, (768, 432))
        reading = grip.follow(pose, index*1000/header["fps"], beam.states[0])
        sample = {"frame": index, "faces": len(pose.faces) if pose else 0, "status": "lost"}
        if reading is not None:
            before = beam.paths[0]
            beam.update(index, reading.colors)
            after = beam.paths[0]
            if after != before:
                revisions += int(after[:len(before)] != before)
                sample["leader"] = after
            disagreements = np.count_nonzero((reading.colors != 0) & (reading.colors != beam.states[0]))
            status = "uncertain" if disagreements or len(pose.faces) < 2 else "tracked"
            sample.update(status=status, rotation=reading.rotation.tolist(),
                          translation=pose.translation.tolist(), rms_px=pose.error,
                          visible=int(np.count_nonzero(reading.colors)), conflicts=int(disagreements))
        timeline.append(sample)
    return {"source": header, "scramble": scramble, "timeline": timeline,
            "revisions": revisions, "turns": [{"frame": i, "move": m} for i, m in beam.paths[0]]}
