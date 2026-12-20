"""Experimental causal tracker. Score partial views against a known, scanned start."""

from collections import deque

import numpy as np

from .calibration import ORDER
from .pose import CENTER, ROTATIONS, SLOTS
from .sequence import HiddenTurn, TurnPair
from .settled import conflicts, observation, reliability, reveal_pair
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS, initial_state
from .vision import FACES

CHANNELS = [ORDER.index(c) for c in FACES[1:]]


def color_scores(pose):
    """Log likelihoods relative to an unobserved color. Limit any one patch's vote."""
    scores = np.zeros((54, 7))
    reliability_by_cell = reliability(pose)
    for face, slots in zip(pose.faces, pose.cells):
        if face.votes is None:
            scores[slots, pose.colors[slots]] = 1
        else:
            votes = face.votes[:, CHANNELS]
            # The uniform component models occlusion and model errors.
            scores[slots, 1:] = np.log1p(4*votes)/np.log(5)
    weights = np.where(pose.colors != 0, reliability_by_cell, .15)
    scores[CENTER] = 0  # fixed centers only determine orientation
    return scores * weights[:, None]


class Orientation:
    """Resolve the physical 3D axes and carry them across short partial views."""

    def __init__(self):
        self.rotation = self.anchor = self.updated = None

    def register(self, ms, pose, fits, states, direct):
        if not len(fits):
            return None
        rotations = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
        colors = pose.colors[CANONICAL[fits]]
        costs = ((colors[:, None] != 0) & (colors[:, None] != states)).sum(axis=2).min(axis=1)
        choice = int(costs.argmin())
        continued = False
        if len(fits) > 1 and np.partition(costs, 1)[1]-costs[choice] < 2:
            if self.anchor is None or ms-self.anchor > 350:
                return None
            cos = ((self.rotation * rotations).sum(axis=(1, 2))-1)/2
            choice = int(cos.argmax())
            if cos[choice] < .91 or costs[choice] > costs.min():
                return None
            # A continuous orientation cannot disprove a possible regrip
            # when a different registration still explains no change.
            if (np.all((colors == 0) | (colors == states[0]), axis=1).any()
                    and np.any((colors[choice] != 0) & (colors[choice] != states[0]))):
                return None
            continued = True
        if costs[choice] <= 1:
            self.rotation = rotations[choice]
            self.updated = ms
            if direct:
                self.anchor = ms
        return fits[choice], continued


class TurnWindow:
    """Keep alternative turn identities and onset times until enough stickers agree."""

    def __init__(self):
        self.frames = deque()

    def clear(self):
        self.frames.clear()

    def rank(self, ms, scores, states, colors, direct, slide):
        while self.frames and ms-self.frames[0][0] > 450:
            self.frames.popleft()
        evidence = scores[np.arange(54), states]
        gain = (evidence-evidence[:1]).sum(axis=1)
        self.frames.append((ms, gain, colors, direct))
        # For each possible turn, optimize when it began. Earlier frames
        # belong to the unchanged state. Allow the no-turn path throughout.
        totals = np.cumsum([entry[1] for entry in reversed(self.frames)], axis=0)
        best = totals.max(axis=0)
        if slide:
            best[ACTIONS.index(slide)] += 1
        best[0] = 0
        move = int(best.argmax())
        if not move or gain[move] <= 0:
            return [], None
        history = list(self.frames)[-(1+int(totals[:, move].argmax())):]
        # A motion observation can help separate close candidates, but a
        # single patch or a single frame can never confirm a move.
        contenders = np.flatnonzero(best[1:] >= best[move]-2)+1
        options = [ACTIONS[i] for i in contenders]
        if (len(options) != 1 or best[move] < 5 or len(history) < 3
                or ms-history[0][0] < 90 or sum(e[1][move] > 0 for e in history) < 3):
            return options, None
        readings = np.stack([e[2] for e in history])
        seen = np.sum(readings == states[move], axis=0) >= 2
        margin = (states[:, seen] != states[move, seen]).sum(axis=1)
        strong = margin[0] >= 3 and np.min(np.delete(margin, move)) >= 2
        if not strong and slide == ACTIONS[move]:
            strong = margin[0] >= 2 and np.min(np.delete(margin, move)) >= 1
        if not strong or not any(e[3] and e[1][move] > 0 for e in history):
            return options, None
        # Do not clear a possible hidden turn with a stray pixel, a
        # projected grid or a view whose orientation was inferred.
        anchored = np.stack([e[2] for e in history if e[3]])
        verified = np.sum(anchored == states[move], axis=0) >= 2
        return options, (move, np.where(verified, states[move], 0))


class TemporalTracker:
    """Live alternative to SettledTracker. Never takes a target move as input."""

    def __init__(self, scan=None):
        self.state = initial_state([] if scan is None else None, scan)
        self.moves = []
        self.locked = False
        self.grip = Orientation()
        self.starts = deque()
        self.window = TurnWindow()
        self.hidden = HiddenTurn()
        self.pair = TurnPair()
        self.slots = self.slide = self.last_seen = self.conflict = None

    def commit(self, sample, moves, state):
        self.moves.extend(moves)
        self.state = state
        self.window.clear()
        self.hidden.clear()
        self.pair.clear()
        self.slide = self.conflict = None
        sample.update(status="tracked", decision="ready", conflicts=0, pending=[], possible=[])
        return sample

    def step(self, ms, faces, flow=None):
        sample, pose, fits = observation(faces)
        if self.last_seen is None or ms-self.last_seen > 250:
            self.window.clear()
            self.pair.clear()
            self.starts.clear()
            self.hidden.times.clear()
            self.conflict = self.slide = None
        if self.slide and ms-self.slide[0] > 350:
            self.slide = None
        if self.slots is not None and flow is not None:
            move = flow.turn(self.slots)
            if move:
                self.slide = ms, move
        self.slots = None
        if not len(fits) or sample["visible"] < 5:
            return sample
        states = self.state[PERMUTATIONS]
        projected = any(face.projected for face in pose.faces)
        direct = len(fits) == 1 and not projected
        result = self.grip.register(ms, pose, fits, states if self.locked else states[:1], direct)
        if result is None:
            return sample
        fit, continued = result
        sample.update(status="uncertain", continued=continued, pattern_grip=len(fits) > 1,
                      projected=projected)
        self.slots = SLOTS[fit, pose.cells[0]]
        colors = pose.colors[CANONICAL[fit]]
        errors = (colors != 0) & (colors != states)
        costs = errors.sum(axis=1)
        self.last_seen = ms
        if not self.locked:
            if projected or costs[0] > 1 or sample["visible"] < 7 or len(pose.faces) < 2:
                return sample
            supported = errors[0] @ reliability(pose)[CANONICAL[fit]] < .75
            while self.starts and ms-self.starts[0][0] > 350:
                self.starts.popleft()
            self.starts.append((ms, supported))
            if (len(self.starts) >= 3 and ms-self.starts[0][0] >= 60
                    and any(ok for _, ok in self.starts)):
                self.locked = True
                sample.update(status="tracked", decision="ready")
            return sample

        if direct and sample["visible"] >= 10:
            pair = self.pair.observe(ms, states, colors, costs)
            if pair and not self.hidden.possible.any():
                sample["recovered_pair"] = True
                return self.commit(sample, *pair)
        sample["conflicts"] = int(costs.min())
        if sample["conflicts"] and (costs == costs.min()).sum() == 1:
            sample["suspect"] = conflicts(pose, fit, errors[costs.argmin()])
        if costs.min() > 1:
            if self.conflict is None:
                self.conflict = ms
            if ms-self.conflict >= 1500:
                sample["decision"] = "rescan"
            return sample
        self.conflict = None
        scores = color_scores(pose)[CANONICAL[fit]]
        slide = self.slide[1] if self.slide else None
        options, result = self.window.rank(ms, scores, states, colors, direct, slide)
        if costs[0] == 0:
            matches = costs == 0
            if direct and sample["visible"] >= 10:
                self.hidden.observe(ms, matches)
            if matches[1:].any():
                sample.update(ambiguous=True, reveal=reveal_pair(pose, states, matches))
            elif direct:
                sample.update(status="tracked", decision="ready")
            return sample
        sample["possible"] = options
        if result is None:
            if len(options) == 1:
                sample.update(decision="provisional", pending=options)
            return sample
        move, verified = result
        if costs[move]:
            return sample
        rivals = self.hidden.alternatives(states, move, [verified])
        if rivals is not None:
            sample.update(ambiguous=True, hidden=True, reveal=reveal_pair(
                pose, rivals, np.ones(len(rivals), bool)))
            return sample
        return self.commit(sample, [ACTIONS[move]], states[move])
