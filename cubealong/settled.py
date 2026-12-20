"""Check one slow turn between stable views. No access to lesson prompts."""

import numpy as np

from .pose import CENTER, fit_pose
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS, initial_state


def observation(faces):
    """Register stickers by the fixed centers, independently of the expected state."""
    pose = fit_pose(faces, (768, 432))
    if len(faces) > 1 and (pose is None or len(pose.faces) < 2):
        alternate = fit_pose(faces, (768, 432), focal=960)
        if alternate is not None and len(alternate.faces) >= 2:
            pose = alternate
    sample = dict(faces=len(pose.faces) if pose else 0, visible=0, conflicts=0,
                  decision="uncertain", pending=[], status="lost")
    if pose is None:
        return sample, None
    sample["visible"] = int(np.count_nonzero(pose.colors))
    if len(pose.faces) < 2 or sample["visible"] < 10:
        sample["status"] = "uncertain"
        return sample, None
    # One center leaves four possible rotations. A second adjacent center
    # uniquely registers the view. Never infer a missing center from a move.
    centers = pose.colors[CANONICAL[:, CENTER]]
    fits = np.all((centers == 0) | (centers == np.arange(1, 7)), axis=1)
    if np.count_nonzero(fits) != 1:
        return sample, None
    return sample, pose.colors[CANONICAL[fits.argmax()]]


class SettledTracker:
    """Register a held start, then compare each new view to 19 legal outcomes."""

    def __init__(self, scan=None):
        self.state = initial_state([] if scan is None else None, scan)
        self.locked = False
        self.moves = []
        self.pending = None
        self.previous = None
        self.conflict_since = None

    def step(self, ms, faces):
        sample, colors = observation(faces)
        if self.previous is None or ms - self.previous > 250:
            self.pending = None
            self.conflict_since = None
        if colors is None:
            return sample
        self.previous = ms
        costs = np.count_nonzero((colors != 0) & (self.state[PERMUTATIONS] != colors), axis=1)
        best, other = np.argsort(costs)[:2]
        if costs[0] == 0:
            best = 0
        sample.update(status="uncertain", conflicts=int(costs[best] if self.locked else costs[0]))
        # At startup the cube must match the scan. Do not explain an invalid
        # starting grip by assuming the player already turned a face.
        if costs[best] or (best and not self.locked):
            self.pending = None
            if self.conflict_since is None:
                self.conflict_since = ms
            if ms - self.conflict_since >= 1500:
                sample["decision"] = "rescan"
            return sample
        self.conflict_since = None
        if (best and (costs[other] < 2 or costs[0] < 3)) or (self.locked and not best and not costs[1:].min()):
            self.pending = None
            sample["ambiguous"] = True
            return sample
        sample["status"] = "tracked"
        if self.pending != best:
            self.pending = best
            self.since = ms
            self.count = 0
        self.count += 1
        if self.count < 3 or ms - self.since < 100:
            if best:
                sample.update(decision="provisional", pending=[ACTIONS[best]])
            return sample
        if best:
            self.moves.append(ACTIONS[best])
            self.state = self.state[PERMUTATIONS[best]]
            self.pending = None
        self.locked = True
        sample["decision"] = "ready"
        return sample
