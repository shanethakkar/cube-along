"""Recover a short move order only when the camera witnessed the intermediate states."""

from collections import deque
from functools import lru_cache
from itertools import product

import numpy as np

from .tracking import ACTIONS, CANONICAL, PERMUTATIONS


@lru_cache(maxsize=2)
def routes(length):
    """Keep both orders of opposite turns even when their endpoints coincide."""
    paths = np.array([p for p in product(range(1, len(ACTIONS)), repeat=length)
                      if all(ACTIONS[i][0] != ACTIONS[j][0] for i, j in zip(p, p[1:]))])
    slots = PERMUTATIONS[paths[:, 0]]
    for action in paths.T[1:]:
        slots = np.take_along_axis(slots, PERMUTATIONS[action], axis=1)
    return paths, slots


class PathEvidence:
    def __init__(self):
        self.frames = deque(maxlen=60)
        self.now = None

    def observe(self, ms, pose, fits, state):
        self.now = ms
        while self.frames and ms-self.frames[0][0] > 1200:
            self.frames.popleft()
        if state is None:
            self.frames.clear()
            return
        if len(fits) != 1 or any(f.projected for f in pose.faces):
            return
        colors = pose.colors[CANONICAL[fits[0]]]
        if np.count_nonzero(colors) < 8:
            return
        changed = np.count_nonzero((colors != 0) & (colors != state))
        if changed == 0 and np.count_nonzero(colors) >= 12:
            self.frames.clear()
        elif changed >= 2 and (not self.frames or ms > self.frames[-1][0]):
            self.frames.append((ms, colors))

    def conflicts(self, start, proposal):
        """A last turn can hide a skipped turn. Wait for a second clean view."""
        recent = [colors for stamp, colors in self.frames if self.now-stamp <= 420]
        if len(recent) < 3:
            return False
        rows = np.stack(recent)
        errors = np.count_nonzero((rows != 0) & (rows != proposal), axis=1)
        if np.all(errors[-2:] == 0):
            return False
        # Require three direct views contradicting the proposed single.
        # The same two-step alternative must explain all their stickers.
        rivals = rows[errors >= 2][-3:]
        if len(rivals) < 3:
            return False
        shared = np.all(rivals != 0, axis=0)
        union = rivals.max(axis=0)
        if (shared.sum() < 10 or np.count_nonzero(shared & (union != proposal)) < 2
                or np.any((rivals != 0) & (rivals != union))):
            return False
        seen = union != 0
        if np.any(np.all(start[PERMUTATIONS[:, seen]] == union[seen], axis=1)):
            return False
        _, slots = routes(2)
        return bool(np.any(np.all(start[slots[:, seen]] == union[seen], axis=1)))

    def explain(self, start, end):
        """Condition on an independently confirmed endpoint. Never change that state."""
        if len(self.frames) < 4 or np.any(np.all(start[PERMUTATIONS] == end, axis=1)):
            return []
        for length in (2, 3):
            paths, slots = routes(length)
            matching = paths[np.all(start[slots] == end, axis=1)]
            if len(matching):
                valid = [p for p in matching if self.witnessed(start, p)]
                return [ACTIONS[i] for i in valid[0]] if len(valid) == 1 else []
        return []

    def witnessed(self, start, path):
        states = [start]
        for action in path:
            states.append(states[-1][PERMUTATIONS[action]])
        # Two independent readings for each step, in order. A sticker
        # distinguishing its neighbors must be visible in both readings.
        step = 1
        previous = None
        for ms, colors in self.frames:
            state = states[step]
            seen = colors != 0
            if np.any(colors[seen] != state[seen]):
                previous = None
                continue
            if previous is not None and 15 <= ms-previous[0] <= 160:
                common = seen & previous[1]
                if (common.sum() >= 8
                        and np.count_nonzero(common & (state != states[step-1])) >= 2
                        and (step == len(path) or np.count_nonzero(common & (state != states[step+1])) >= 2)):
                    if step == len(path):
                        return True
                    step += 1
                    previous = None
                    continue
            previous = ms, seen
        return False
