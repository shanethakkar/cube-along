"""Experimental camera-only layout estimates. Never issue a move or advance a lesson."""

from collections import deque

import numpy as np

from .estimation import neighborhoods
from .pose import CENTER, SLOTS
from .settled import FACE_CELLS, observation
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS
from .vision import FACES

QUARTERS = np.array([i for i, name in enumerate(ACTIONS) if name and not name.endswith("2")])

# Four rolls per center, preserving winding. Never reflect the camera grid.
ROLLS = np.stack([np.rot90(FACE_CELLS[f].reshape(3, 3), n).ravel()
                  for f in FACES[1:] for n in range(4)])


def measure(faces):
    """Keep display pose and registered readings from the same measured grids."""
    measured = [f for f in faces if not f.projected]
    _, pose, fits = observation(measured)
    views = pose.colors[CANONICAL[fits]] if len(fits) else np.empty((0, 54), np.uint8)
    patterns = []
    attached = ()
    if pose and (len(fits) or not np.any(pose.colors[CENTER])):
        attached = pose.faces
        if not len(fits):
            # Without a center, keep the relative geometry of attached planes.
            # All 24 proper rotations remain possible.
            visible = np.flatnonzero(pose.colors)
            if len(visible) >= 4:
                patterns.append((SLOTS[:, visible], pose.colors[visible]))
    for face in measured:
        if any(face is f for f in attached):
            continue
        # A plane may fail the joint fit during a turn. Compare just its
        # visible pattern, independently of the orientation of other planes.
        colors = np.array([FACES.index(c) if c != "?" else 0 for c in face.stickers], np.uint8)
        center = int(colors[4])
        colors[4] = 0
        visible = np.flatnonzero(colors)
        if len(visible) < (3 if center else 5):
            continue
        slots = ROLLS[4*(center-1):4*center] if center else ROLLS
        patterns.append((slots[:, visible], colors[visible]))
    return pose, fits, views, patterns


def evidence(faces):
    """Return registered readings and separate partial patterns for ranking only."""
    return measure(faces)[2:]


def readings(faces):
    return evidence(faces)[0]


def pattern_cost(states, patterns):
    """Cap each plane's vote. Hidden cells supply no evidence."""
    scores = np.zeros(len(states))
    for slots, colors in patterns:
        mismatch = np.count_nonzero(states[:, slots] != colors, axis=2).min(axis=1)
        scores += .38*np.minimum(mismatch, 4)
    return scores


class TurnGate:
    """Allow another possible turn in an uninterrupted burst of camera motion."""

    def __init__(self, rapid=False):
        self.rapid = rapid
        self.previous = None
        self.armed = True
        self.last = -np.inf

    def step(self, ms, activity, last_branch):
        if self.previous is None:
            self.previous = activity
            return False, False
        high = min(activity, self.previous) >= .5
        strong = self.armed and high
        weak = self.previous < .15 <= activity and ms-last_branch >= 180
        if self.rapid and high and ms-self.last >= 120 and ms-last_branch >= 90:
            weak = True
        if strong or weak:
            self.last = ms
        if strong:
            self.armed = False
        elif activity < .35:
            self.armed = True
        self.previous = activity
        return strong, weak and not strong


def disagreement(states, views):
    if not len(views):
        return np.zeros(len(states))
    return np.minimum.reduce([np.count_nonzero(states[:, v != 0] != v[v != 0], axis=1)
                              for v in views])


class Recovery:
    """Carry alternate legal layouts past ambiguous turns, even after a provisional update."""

    def __init__(self, start, width=None, *, partial=False, rapid=False):
        if width is None:
            width = 1024 if rapid or partial else 512
        self.partial = partial
        self.rapid = rapid
        self.gate = TurnGate(rapid)
        if width < 2:
            raise ValueError("Keep at least one alternative")
        self.states = start[None].copy()
        self.costs = np.zeros(1)
        self.width = width
        self.anchor = start.copy()
        self.previous = None
        self.revised = False
        self.direct = deque()
        self.ambiguous = deque()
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
            # Adjacent windows in a burst overlap. Keep a bad early layer
            # prediction from eliminating the actual second turn.
            weight = .10 if self.rapid else .20
            penalty[QUARTERS] = np.minimum(4., -weight*np.log(np.maximum(prob, 1e-8)))
        if weak:
            penalty[1:] += 1.0 if self.rapid else 1.4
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
        self.ambiguous.clear()
        self.misses = 0

    def camera(self, ms, views, patterns, activity, prob):
        strong, weak = self.gate.step(ms, activity, self.last_branch)
        return self.step(ms, views, prob if strong or weak else None, weak, patterns=patterns)

    def step(self, ms, views, prob=None, weak=False, *, patterns=()):
        if self.last is not None and ms <= self.last:
            raise ValueError("Expected strictly increasing camera times")
        self.last = ms
        self.revised = False
        direct = len(views) == 1 and np.count_nonzero(views[0]) >= (7 if self.partial else 10)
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
        if self.partial and (patterns or len(views) > 1):
            # Re-rank retained candidates. Detached patterns cannot verify a change.
            scores = self.costs + pattern_cost(self.states, patterns)
            if len(views) > 1:
                scores += .4*np.minimum(disagreement(self.states, views), 4)
            order = np.argsort(scores, kind="stable")
            self.states, self.costs = self.states[order], scores[order]-scores[order[0]]
        if self.partial:
            while self.ambiguous and ms-self.ambiguous[0][0] > 180:
                self.ambiguous.popleft()
            if len(views) > 1 and np.count_nonzero(views[0]) >= 8:
                self.ambiguous.append((ms, views))
        if not direct:
            return None
        while self.direct and ms-self.direct[0][0] > 350:
            self.direct.popleft()
        self.direct.append((ms, views[0]))
        return self.verify(ms)

    def corroboration(self, direct):
        """Repeat only stickers seen directly now. Use no predicted colors to pick a roll."""
        observed = direct != 0
        for stamp, views in self.ambiguous:
            shared = (views != 0) & observed
            errors = np.count_nonzero(shared & (views != direct), axis=1)
            # Other rolls must be contradicted, even if they have little overlap.
            if np.count_nonzero(errors < 2) != 1:
                continue
            index = errors.argmin()
            if errors[index] == 0 and shared[index].sum() >= 7:
                yield stamp, np.where(shared[index], direct, 0)

    def verify(self, ms):
        """Revisit the last endpoint when new evidence favors another retained layout."""
        if len(self.direct)+len(self.ambiguous) < 3:
            return None
        best = self.states[0]
        current = self.direct[-1][1]
        if np.any((current != 0) & (current != best)):
            return None
        compatible = [(t, v) for t, v in self.direct if not np.any((v != 0) & (v != best))]
        if self.ambiguous:
            compatible.extend(self.corroboration(current))
        if len(compatible) < 3 or ms-min(t for t, _ in compatible) < 65:
            return None
        seen = np.count_nonzero([v for _, v in compatible], axis=0) >= 2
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
        else:
            # A narrower view after a long gap needs extra repetition and
            # greater separation from the next retained alternative.
            strong = seen.sum() >= 17 and self.costs[1] >= 6
            narrow = (self.partial and len(compatible) >= 4 and seen.sum() >= 14
                      and self.costs[1] >= 10)
            if not (strong or narrow):
                return None
        # A retained alternative can also come from before the last update.
        if np.any(np.all(self.states[1:, seen] == best[seen], axis=1) & (self.costs[1:] < 3)):
            return None
        self.revised = not self.branches
        self.previous = (ms, origin, depth)
        self.anchor = best.copy()
        self.branches = 0
        self.direct.clear()
        self.ambiguous.clear()
        return self.anchor.copy()
