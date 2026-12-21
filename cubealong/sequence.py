"""Keep competing two-turn histories separate from confirmed changes."""

from collections import deque
from typing import NamedTuple

import numpy as np

from .tracking import ACTIONS, CANONICAL, PERMUTATIONS


class TurnPair:
    """Bounded search over two observed steps. No guesses from an endpoint alone."""

    def __init__(self):
        self.first = deque()
        self.second = deque()

    def clear(self):
        self.first.clear()
        self.second.clear()

    def observe(self, ms, states, reading, costs):
        """Only called with two directly observed centers and at least ten stickers."""
        for queue in (self.first, self.second):
            while queue and ms-queue[0][0] > 500:
                queue.popleft()
        if not costs[0]:
            self.clear()
            return
        if costs.min() == 0:
            self.second.clear()
            if costs[0] >= 3:
                self.first.append((ms, reading))
            return
        if costs.min() < 2 or len(self.first) < 2 or ms-self.first[-1][0] > 250:
            self.second.clear()
            return
        # First establish that at least three distinct stickers really
        # changed. Multiple first moves may still explain that pattern.
        before = np.stack([row for _, row in self.first])
        seen = np.count_nonzero(before, axis=0) >= 2
        bad = (before[:, None] != 0) & (before[:, None] != states)
        choices = np.flatnonzero(~bad.any(axis=(0, 2)))
        if not len(choices) or np.count_nonzero(states[choices[0], seen] != states[0, seen]) < 3:
            return
        self.second.append((ms, reading))
        if len(self.second) < 3 or ms-self.second[0][0] < 100:
            return
        after = np.stack([row for _, row in self.second])
        seen = np.count_nonzero(after, axis=0) >= 2
        # Include staying put and same-face alternatives in the comparison.
        candidates = states[choices][:, PERMUTATIONS]
        errors = (after[:, None, None] != 0) & (after[:, None, None] != candidates)
        paths = np.argwhere(~errors.any(axis=(0, 3)))
        if len(paths) != 1:
            return
        parent, last = paths[0]
        first = choices[parent]
        if not last or ACTIONS[first][0] == ACTIONS[last][0]:
            return
        final = candidates[parent, last]
        # A unique path still needs repeated visible differences from
        # every single turn and every competing second step.
        rivals = np.vstack([states, candidates.reshape(-1, 54)])
        margin = (rivals[:, seen] != final[seen]).sum(axis=1)
        if np.count_nonzero(margin < 2) != 1 or (states[first, seen] != final[seen]).sum() < 3:
            return
        return (ACTIONS[first], ACTIONS[last]), final.copy()


class HiddenTurn:
    """Keep a possible concealed change alive across a later visible turn."""

    def __init__(self):
        self.times = deque()
        self.possible = np.zeros(len(ACTIONS), bool)

    def clear(self):
        self.times.clear()
        self.possible.fill(False)

    def observe(self, ms, matches):
        # Called for registered views compatible with staying still.
        if not matches[1:].any():
            self.clear()
            return
        while self.times and ms-self.times[0][0] > 500:
            self.times.popleft()
        self.times.append((ms, matches.copy()))
        if len(self.times) >= 3 and ms-self.times[0][0] >= 100:
            persistent = np.logical_and.reduce([row for _, row in self.times])
            self.possible |= persistent
            self.possible[0] = False

    def alternatives(self, states, move, readings):
        # Test the same observed turn from each still-plausible prior state.
        if not self.possible.any():
            return None
        alternatives = states[self.possible][:, PERMUTATIONS[move]]
        observed = np.any(np.array(readings) != 0, axis=0)
        agrees = np.all(alternatives[:, observed] == states[move, observed], axis=1)
        if agrees.any():
            return np.vstack([states[move], alternatives[agrees]])


class TurnReading(NamedTuple):
    ms: int
    move: int
    single: bool
    direct: bool
    costs: np.ndarray
    colors: np.ndarray


class TurnConsensus:
    """Check a single change against every grip allowed by the measured centers."""

    def __init__(self):
        self.rows = deque()

    def observe(self, ms, pose, fits, state, hidden):
        while self.rows and ms-self.rows[0].ms > 400:
            self.rows.popleft()
        if pose is None or not len(fits) or any(face.projected for face in pose.faces):
            return
        single = len(pose.faces) == 1
        if np.count_nonzero(pose.colors) < (7 if single else 9):
            return

        # Minimize over rolls separately for staying put and for each turn.
        # A regrip that explains all the stickers always wins.
        colors = pose.colors[CANONICAL[fits]]
        states = state[PERMUTATIONS]
        errors = ((colors[:, None] != 0) & (colors[:, None] != states)).sum(axis=2)
        costs = errors.min(axis=0)
        if not costs[0]:
            self.rows.clear()
            return
        move = int(costs.argmin())
        if costs[move] > 1 or costs[0]-costs[move] < 3 or (costs == costs[move]).sum() != 1:
            return

        if single:
            # A changed strip disappearing can identify an undo even when
            # the roll is unknown. All rolls must agree on a uniform face.
            if np.unique(pose.colors[pose.colors != 0]).size != 1 or errors[:, move].any():
                return
        elif (errors[:, move] == costs[move]).sum() != 1:
            return
        reading = colors[errors[:, move].argmin()]
        if self.rows and (self.rows[-1].move, self.rows[-1].single) != (move, single):
            self.rows.clear()
        self.rows.append(TurnReading(ms, move, single, len(fits) == 1, costs, reading))
        if len(self.rows) < 4 or ms-self.rows[0].ms < 120:
            return

        direct = sum(row.direct for row in self.rows)
        # A disputed sticker needs corroboration from multiple views with
        # two measured centers. Also demand a lead over the closest rival.
        costs = np.sum([row.costs for row in self.rows], axis=0)
        if costs[move] and direct < 3:
            return
        if np.delete(costs, move).min()-costs[move] < 6:
            return
        seen = np.sum([row.colors == states[move] for row in self.rows], axis=0) >= 3
        changed = seen & (state != states[move])
        if changed.sum() < 3:
            return
        if not direct and not single and np.unique(states[move, changed]).size < 2:
            return
        if hidden.possible.any():
            # An inferred grip cannot rule out an earlier concealed turn.
            if direct != len(self.rows) or hidden.alternatives(
                    states, move, [np.where(seen, states[move], 0)]) is not None:
                return
        return [ACTIONS[move]], states[move].copy()
