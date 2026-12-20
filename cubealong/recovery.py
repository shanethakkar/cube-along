"""Experimental camera-only layout estimates. Never issue a move or advance a lesson."""

from collections import deque

import numpy as np

from .estimation import neighborhoods
from .settled import observation
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS

QUARTERS = np.array([i for i, name in enumerate(ACTIONS) if name and not name.endswith("2")])


def readings(faces):
    """A single measured plane may rank layouts over all rolls, never verify one."""
    _, pose, fits = observation([face for face in faces if not face.projected])
    if not len(fits):
        return np.empty((0, 54), np.uint8)
    return pose.colors[CANONICAL[fits]]


def disagreement(states, views):
    if not len(views):
        return np.zeros(len(states))
    return np.minimum.reduce([np.count_nonzero(states[:, v != 0] != v[v != 0], axis=1)
                              for v in views])


class Recovery:
    """Carry alternate legal layouts past ambiguous turns, even after a provisional update."""

    def __init__(self, start, width=512):
        if width < 2:
            raise ValueError("Keep at least one alternative")
        self.states = start[None].copy()
        self.costs = np.zeros(1)
        self.width = width
        self.anchor = start.copy()
        self.previous = None
        self.revised = False
        self.direct = deque()
        self.branches = 0
        self.last_branch = -np.inf
        self.misses = 0
        self.last = None

    def branch(self, ms, prob, views, weak):
        # Leave staying put and all 18 legal turns available even if the
        # classifier is certain. Temper very sharp predictions.
        penalty = np.full(len(ACTIONS), 3.)
        penalty[0] = 0. if weak or prob is None else 1.5
        if prob is not None:
            penalty[QUARTERS] = np.minimum(4., -.20*np.log(np.maximum(prob, 1e-8)))
        if weak:
            penalty[1:] += 1.4
        states = self.states[:, PERMUTATIONS].reshape(-1, 54)
        costs = (self.costs[:, None]+penalty).ravel()
        costs += np.minimum(disagreement(states, views), 5)*(.65 if len(views) == 1 else .2)
        # Keep the cheapest route to each state. No path is a confirmed history.
        keep, seen = [], set()
        for index in np.argsort(costs, kind="stable"):
            key = states[index].tobytes()
            if key not in seen:
                keep.append(index)
                seen.add(key)
                if len(keep) == self.width:
                    break
        self.states, self.costs = states[keep], costs[keep]-costs[keep[0]]
        self.last_branch = ms
        self.branches += 1
        self.direct.clear()
        self.misses = 0

    def step(self, ms, views, prob=None, weak=False):
        if self.last is not None and ms <= self.last:
            raise ValueError("Expected strictly increasing camera times")
        self.last = ms
        self.revised = False
        direct = len(views) == 1 and np.count_nonzero(views[0]) >= 10
        errors = disagreement(self.states, views)
        conflict = len(views) and np.count_nonzero(views[0]) >= 6 and errors[0] >= 2
        self.misses = self.misses+1 if conflict else 0
        # Give an already retained explanation time to overtake a recent
        # provisional update before opening a new turn for the discrepancy.
        revisit = (direct and not self.branches and self.previous is not None and
                   ms-self.previous[0] <= 250 and np.any(errors == 0))
        if prob is not None or (self.misses >= 2 and ms-self.last_branch >= 160 and not revisit):
            self.branch(ms, prob, views, weak)
        elif len(views):
            scores = .995*self.costs+np.minimum(errors, 4)*(.7 if direct else .12)
            order = np.argsort(scores, kind="stable")
            self.states, self.costs = self.states[order], scores[order]-scores[order[0]]
        if not direct:
            return None
        while self.direct and ms-self.direct[0][0] > 350:
            self.direct.popleft()
        self.direct.append((ms, views[0]))
        return self.verify(ms)

    def verify(self, ms):
        """Revisit the last endpoint when new evidence favors another retained layout."""
        if len(self.direct) < 3:
            return None
        best = self.states[0]
        rows = np.stack([v for _, v in self.direct])
        if np.any((rows[-1] != 0) & (rows[-1] != best)):
            return None
        compatible = ~np.any((rows != 0) & (rows != best), axis=1)
        if compatible.sum() < 3 or ms-self.direct[np.argmax(compatible)][0] < 65:
            return None
        seen = np.count_nonzero(rows[compatible], axis=0) >= 2
        if seen.sum() < 13 or np.count_nonzero(seen & (best != self.anchor)) < 3:
            return None
        origin, depth = self.anchor, self.branches
        if depth == 0:
            if self.previous is None or ms-self.previous[0] > 750:
                return None
            _, origin, depth = self.previous
        if depth <= 3:
            permutations, depths = neighborhoods()
            rivals = origin[permutations[depths <= depth]]
            same = np.all(rivals == best, axis=1)
            if not same.any() or np.any(np.all(rivals[~same][:, seen] == best[seen], axis=1)):
                return None
        elif seen.sum() < 17 or self.costs[1] < 6:
            # Beyond exhaustive reach this remains a provisional estimate.
            return None
        # A retained alternative can also come from before the last update.
        if np.any(np.all(self.states[1:, seen] == best[seen], axis=1) & (self.costs[1:] < 3)):
            return None
        self.revised = not self.branches
        self.previous = (ms, origin, depth)
        self.anchor = best.copy()
        self.branches = 0
        self.direct.clear()
        return self.anchor.copy()
