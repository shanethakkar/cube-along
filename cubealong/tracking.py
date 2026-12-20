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
from .scan import read_scan
from .vision import FACES

# ROTATIONS maps local geometry to puzzle coordinates. Invert the sticker
# permutation to express a partial color reading in puzzle coordinates.
CANONICAL = SLOTS.argsort(axis=1)
ACTIONS = ("", *TURNS)
HALF_TURNS = [i for i, move in enumerate(ACTIONS) if move.endswith("2")]
PERMUTATIONS = np.array([[state[p] for p in POINTS] for state in
                         [INDEX] + [moved(INDEX, move) for move in TURNS]])


def starting_cube(scramble, scan=None):
    if scan is not None:
        if scramble is not None:
            raise ValueError("Choose either a scramble or a scan")
        return read_scan(scan)
    if not isinstance(scramble, (list, tuple)):
        raise ValueError("Expected a list of scramble moves")
    state = SOLVED
    for move in scramble:
        if move not in TURNS:
            raise ValueError(f"Unsupported move {move!r}")
        state = moved(state, move)
    return state


def initial_state(scramble, scan=None):
    state = starting_cube(scramble, scan)
    return np.array([FACES.index(state[p]) for p in POINTS], np.uint8)


@dataclass
class Reading:
    rotation: np.ndarray
    colors: np.ndarray
    jump: bool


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
        degrees = None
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
        jump = degrees is not None and ms - self.last_seen <= 50 and degrees[k] > 60
        self.rotation = rotations[k]
        self.last_seen = ms
        return Reading(self.rotation, colors[k], bool(jump))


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


def common_length(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def net_turns(path):
    """Combine adjacent same-face steps within one unresolved interval only."""
    suffix = (None, "", "2", "'")
    reduced = []
    for frame, move in path:
        angle = suffix.index(move[1:])
        if reduced and reduced[-1][1][0] == move[0]:
            frame, previous = reduced.pop()
            angle = (angle + suffix.index(previous[1:])) % 4
        if angle:
            reduced.append((frame, move[0] + suffix[angle]))
    return reduced


class Confirmations:
    """Emit a stable prefix online. Keep evidence time separate from decision time."""

    def __init__(self, fps):
        self.fps = fps
        self.events = []
        self.committed = ()
        self.previous = ()
        self.since = []
        self.support = []
        self.rescan = False
        self.hold_until = 0
        self.last_clear = None
        self.last_consistent = None
        self.clear_frames = 0

    def update(self, beam, sample):
        ms = sample["frame"]*1000/self.fps
        path = beam.paths[0]
        # Timing estimates can change without changing the sequence of moves.
        moves = tuple(m for _, m in path)
        shared = common_length(moves, self.previous)
        self.since[shared:] = [ms] * (len(path) - shared)
        self.support[shared:] = [0] * (len(path) - shared)
        self.previous = moves
        if self.last_clear is None:
            self.last_clear = ms
        if moves[:len(self.committed)] != self.committed:
            self.rescan = True
        # An unresolved proposal can be old while new evidence is arriving.
        # Allow bounded recovery only if a clear view already preceded this
        # sample. A first glimpse after a long cover cannot grant itself time.
        if len(path) > len(self.committed):
            oldest_frame = path[len(self.committed)][0]
            age = (sample["frame"] - oldest_frame)*1000/self.fps
            recent = self.last_consistent is not None and ms - self.last_consistent <= 500
            if ms - self.last_clear > 2500 or age > 3000 or (age > 1500 and not recent):
                self.rescan = True
        if self.rescan:
            return "rescan"
        # Require more than one face worth of measured colors. Sparse views
        # sometimes favor a false turn even across repeated samples.
        reliable = sample["status"] == "tracked" and sample["visible"] > 9
        if reliable:
            self.last_consistent = ms
        if sample.get("grip_jump") and sample["conflicts"] >= 5:
            self.hold_until = ms + 250
        if sample["status"] == "lost" or ms < self.hold_until:
            self.clear_frames = 0
        elif reliable:
            self.clear_frames += 1
            self.last_clear = ms
        # One turn costs at least five points. Withhold any suffix that a
        # competing explanation inside that margin would change.
        agree = len(path)
        for cost, other in zip(beam.costs[1:], beam.paths[1:]):
            if cost >= 5:
                break
            agree = min(agree, common_length(moves, tuple(m for _, m in other)))
        for k in range(len(self.committed), len(path)):
            if k >= agree or not self.clear_frames:
                self.support[k] = 0
            elif reliable:
                self.support[k] += 1
        if not reliable or self.clear_frames < 2 or agree < len(self.committed):
            return "uncertain"
        first = len(self.committed)
        for k in range(first, agree):
            if self.support[k] < 2 or ms - self.since[k] < 65:
                break
            self.committed = moves[:k+1]
        # Never report a step and its undo as two observed actions when only
        # their net effect was established together.
        for frame, move in net_turns(path[first:len(self.committed)]):
            self.events.append(dict(frame=frame, move=move, confirmed_at=sample["frame"]))
        if len(path) > len(self.committed):
            return "provisional"
        return "uncertain" if len(beam.costs) > 1 and beam.costs[1] < 5 else "ready"


class Tracker:
    """One forward step per sample, with no future observations or lesson input."""

    def __init__(self, fps, scramble, scan=None, *, require_multiface=False):
        self.fps = fps
        self.require_multiface = require_multiface
        self.beam = MoveBeam(initial_state(scramble, scan))
        self.grip = Grip()
        self.confirmations = Confirmations(fps)
        self.revisions = 0

    def step(self, index, faces):
        ms = index*1000/self.fps
        beam = self.beam
        pose = fit_pose(faces, (768, 432))
        if self.require_multiface and len(faces) > 1 and (pose is None or len(pose.faces) < 2):
            # A center crop of a landscape webcam can have a longer focal
            # length in pixels than the portrait recordings.
            alternate = fit_pose(faces, (768, 432), focal=960)
            if alternate is not None and len(alternate.faces) >= 2:
                pose = alternate
        sample = {"frame": index, "faces": len(pose.faces) if pose else 0, "status": "lost"}
        if self.require_multiface and pose is not None and (
                len(pose.faces) < 2 or np.count_nonzero(pose.colors) < 10):
            # Sparse observations can accumulate into a spurious turn before
            # the confirmation gate sees a clear view. Keep the last grip.
            sample.update(status="uncertain", visible=int(np.count_nonzero(pose.colors)), conflicts=0)
            reading = None
        else:
            reading = self.grip.follow(pose, ms, beam.states[0])
        if reading is not None:
            before = beam.paths[0]
            beam.update(index, reading.colors)
            after = beam.paths[0]
            if after != before:
                self.revisions += int(after[:len(before)] != before)
                sample["leader"] = after
            disagreements = np.count_nonzero((reading.colors != 0) & (reading.colors != beam.states[0]))
            status = "uncertain" if disagreements or len(pose.faces) < 2 else "tracked"
            sample.update(status=status, grip_jump=reading.jump, rotation=reading.rotation.tolist(),
                          translation=pose.translation.tolist(), rms_px=pose.error,
                          visible=int(np.count_nonzero(reading.colors)), conflicts=int(disagreements))
        sample["decision"] = self.confirmations.update(beam, sample)
        sample["pending"] = [move for _, move in beam.paths[0][len(self.confirmations.committed):]]
        sample["confirmed_count"] = len(self.confirmations.events)
        return sample


def measured_faces(row):
    return [Face(f["confidence"], np.float32(f["corners"]), f["stickers"])
            for f in row["faces"]]


def decode(header, rows, scramble, scan=None):
    tracker = Tracker(header["fps"], scramble, scan)
    timeline = [tracker.step(row["frame"], measured_faces(row)) for row in rows]
    return {"source": header, "scramble": scramble, "scan": scan, "timeline": timeline,
            "confirmed": tracker.confirmations.events, "revisions": tracker.revisions,
            "turns": [{"frame": i, "move": m} for i, m in tracker.beam.paths[0]]}
