"""A second, causal check for quick turns with no long pause between them."""

from collections import deque

import numpy as np

from .settled import FACE_CELLS
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS, Tracker
from .vision import FACES

INVERSE = PERMUTATIONS.argsort(axis=1)


class SequenceEvidence:
    """Follow several possible paths while the primary tracker waits for a clear view."""

    def __init__(self, scan):
        # Use camera milliseconds as indices. Keep the search small enough
        # to run alongside the live detector on CPU.
        self.decoder = Tracker(1000, None if scan is not None else [], scan, width=80)
        self.steady = deque(maxlen=12)
        self.frames = deque()
        self.last_ms = None
        self.consumed = 0

    def follow(self, ms, faces, pose, fits, anchor):
        if self.last_ms is not None and ms <= self.last_ms:
            return
        self.last_ms = ms
        if self.decoder.confirmations.rescan:
            # Retire a diverged search. Rebuild it from the live tracker's
            # known state only after a sustained direct, matching view.
            if anchor is None or len(fits) != 1 or any(f.projected for f in pose.faces):
                self.steady.clear()
                return
            colors = pose.colors[CANONICAL[fits[0]]]
            if np.count_nonzero(colors) < 14 or np.any((colors != 0) & (colors != anchor)):
                self.steady.clear()
                return
            if self.steady and (ms-self.steady[-1][0] > 140 or anchor is not self.steady[-1][1]):
                self.steady.clear()
            self.steady.append((ms, anchor))
            if len(self.steady) < 4 or ms-self.steady[0][0] < 150:
                return
            scan = {f: "".join(FACES[c] for c in anchor[slots]) for f, slots in FACE_CELLS.items()}
            self.decoder = Tracker(1000, None, scan, width=80)
            self.frames.clear()
            self.steady.clear()
            self.consumed = 0
        sample = self.decoder.step(ms, [f for f in faces if not f.projected])
        while self.frames and ms-self.frames[0][0] > 3000:
            self.frames.popleft()
        reading = self.decoder.reading
        if reading is None or reading.jump or sample["faces"] < 2 or sample["visible"] < 8:
            return
        direct = (len(fits) == 1 and not any(f.projected for f in pose.faces)
                  and np.array_equal(pose.colors[CANONICAL[fits[0]]], reading.colors))
        self.frames.append((ms, reading.colors, direct))

    def conflicts(self, state, proposal):
        """A plausible single turn can be just the final step of a longer path."""
        beam = self.decoder.beam
        if not self.consumed or self.decoder.confirmations.rescan or np.array_equal(beam.states[0], proposal):
            return False
        prior = beam.states[0]
        for i, (stamp, move) in enumerate(reversed(beam.paths[0][-6:])):
            if self.last_ms-stamp > 3000:
                break
            prior = prior[INVERSE[ACTIONS.index(move)]]
            if np.array_equal(prior, state):
                return i > 0
        return False

    def resolve(self, ms, state, hidden, locked):
        beam = self.decoder.beam
        confirmations = self.decoder.confirmations
        events = confirmations.events
        if (confirmations.rescan or len(beam.paths[0]) != len(confirmations.committed)
                or len(events) <= self.consumed or not self.frames or self.frames[-1][0] != ms
                or not self.frames[-1][2] or (len(beam.costs) > 1 and beam.costs[1] < 5)):
            return None
        if np.array_equal(beam.states[0], state):
            self.consumed = len(events)
            return None
        # The ordinary tracker can already have recognized part of the
        # sequence. Only extend an identical layout, never rewrite history.
        end = beam.states[0]
        if np.any((self.frames[-1][1] != 0) & (self.frames[-1][1] != end)):
            return None
        path = []
        for event in reversed(events[self.consumed:]):
            if ms-event["frame"] > 3000 or len(path) >= 6:
                return None
            move = event["move"]
            action = ACTIONS.index(move)
            prior = end[INVERSE[action]]
            path.append((event["frame"], action, prior, end))
            if np.array_equal(prior, state):
                break
            end = prior
        else:
            return None
        path.reverse()
        # A recording may start mid-turn. Only allow a late lock on a
        # witnessed sequence, never from a lone turn or an inferred layout.
        if not locked and len(path) < 2:
            return None
        return self._verify(path, ms, state, hidden, locked)

    def _verify(self, path, ms, state, hidden, locked):
        """Require a repeated endpoint. Only name steps with visible changes."""
        history = True
        rivals = state[PERMUTATIONS[hidden]]
        for i, (start, action, prior, end) in enumerate(path):
            stop = path[i+1][0] if i+1 < len(path) else ms+1
            final = i == len(path)-1
            reads = [(row, direct) for t, row, direct in self.frames if start <= t < stop
                     and np.count_nonzero((row != 0) & (row != end)) <= (0 if final else 1)]
            rivals = rivals[:, PERMUTATIONS[action]]
            if len(reads) < 2:
                if final:
                    return None
                history = False
                continue
            verified = (np.stack([row for row, _ in reads]) == end).sum(axis=0) >= 2
            if final:
                direct_rows = [row for row, direct in reads if direct]
                if len(direct_rows) < 2:
                    return None
                counts = (np.stack(direct_rows) == end).sum(axis=0)
                verified &= counts > 0
                anchored = counts >= 2
                if np.any(np.all(rivals[:, anchored] == end[anchored], axis=1)):
                    return None
                if verified.sum() < 10 or np.count_nonzero(verified & (state != end)) < 2:
                    return None
            if verified.sum() < 8 or np.count_nonzero(verified & (prior != end)) < 2:
                history = False
            if not final and np.count_nonzero(verified & (path[i+1][3] != end)) < 2:
                history = False
        if not history and (not locked or verified.sum() < 14 or np.count_nonzero(verified & (state != end)) < 4):
            return None
        self.consumed = len(self.decoder.confirmations.events)
        moves = [ACTIONS[item[1]] for item in path] if history else []
        return moves, end.copy()
