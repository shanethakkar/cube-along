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
        self.rotation = self.direct_rotation = self.anchor = None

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
            if direct:
                self.anchor = ms
                self.direct_rotation = self.rotation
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


class InterruptedPair:
    """Check partial intermediate grids against a later, directly registered pair of faces."""

    def __init__(self):
        self.partial = deque()
        self.direct = deque()

    def clear(self):
        self.partial.clear()
        self.direct.clear()

    def remember(self, ms, pose, grip):
        # With both grids still fitted, their geometry can bridge a brief
        # center dropout. Never advance the grip or copy any old colors.
        if (grip.anchor is None or ms-grip.anchor > 350 or len(pose.faces) < 2
                or any(face.projected for face in pose.faces)):
            return
        rotations = pose.rotation @ ROTATIONS.transpose(0, 2, 1)
        cosines = ((grip.direct_rotation*rotations).sum(axis=(1, 2))-1)/2
        near = np.flatnonzero(cosines > .91)
        if len(near) != 1:
            return
        reading = pose.colors[CANONICAL[near[0]]]
        centers = reading[CENTER]
        if np.any((centers != 0) & (centers != np.arange(1, 7))):
            return
        while self.partial and ms-self.partial[0][0] > 350:
            self.partial.popleft()
        self.partial.append((ms, reading))
        self.direct.clear()

    def recover(self, ms, states, colors, costs):
        if not costs[0] or not self.partial or ms-self.partial[-1][0] > 600:
            self.clear()
            return
        while self.direct and ms-self.direct[0][0] > 300:
            self.direct.popleft()
        self.direct.append((ms, colors))
        if len(self.direct) < 4 or ms-self.direct[0][0] < 120 or not costs.min():
            return

        # The endpoint must distinguish the ordered pair from doing
        # nothing, every single turn and all other pairs by two stickers.
        after = np.stack([c for _, c in self.direct])
        seen = np.count_nonzero(after, axis=0) >= 2
        reading = after.max(axis=0)
        if np.any((after != 0) & (after != reading)):
            return
        paths = states[:, PERMUTATIONS]
        margin = (paths[:, :, seen] != reading[seen]).sum(axis=2)
        candidates = np.argwhere(margin < 2)
        if len(candidates) != 1:
            return
        first, second = candidates[0]
        middle, final = states[first], paths[first, second]
        if (not first or not second or ACTIONS[first][0] == ACTIONS[second][0]
                or np.any((reading != 0) & (reading != final))
                or np.count_nonzero(seen & (middle != final)) < 3):
            return

        # Require a distinct intermediate observation before that endpoint.
        # A single stray patch cannot create a second turn.
        start = self.direct[0][0]
        prior = [(t, c) for t, c in self.partial if 0 < start-t <= 350]
        if len(prior) < 2 or start-prior[-1][0] > 250:
            return
        before = np.stack([c for _, c in prior])
        errors = np.count_nonzero((before != 0) & (before != middle), axis=1)
        support = np.flatnonzero(errors <= 1)
        if len(support) < 2 or prior[support[-1]][0]-prior[support[0]][0] < 40:
            return
        verified = (before[support] == middle).sum(axis=0) >= 2
        if (np.count_nonzero(verified & (states[0] != middle)) >= 3
                and np.count_nonzero(verified & (middle != final)) >= 2):
            return (ACTIONS[first], ACTIONS[second]), final.copy()


class PartialChange:
    """Ask for a second side when a lone face disagrees in every possible roll."""

    def __init__(self):
        self.frames = deque()

    def observe(self, ms, pose, fits, state):
        if len(fits) != 4 or len(pose.faces) != 1 or pose.faces[0].projected:
            self.frames.clear()
            return
        slots = pose.cells[0]
        reading = pose.colors[slots]
        center = reading[4]
        while self.frames and (ms-self.frames[0][0] > 350 or self.frames[0][1][4] != center):
            self.frames.popleft()
        self.frames.append((ms, reading))
        if len(self.frames) < 3 or ms-self.frames[0][0] < 100:
            return
        # Require the same two or more changed stickers in several frames.
        # Do not vote on a turn or use the apparent roll to break a tie.
        repeated = (np.stack([c for _, c in self.frames]) == reading).sum(axis=0) >= 3
        known = repeated & (reading != 0)
        expected = state[SLOTS[fits][:, slots]]
        if np.all(np.count_nonzero((expected != reading) & known, axis=1) >= 2):
            return FACES[center]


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
        self.interrupted = InterruptedPair()
        self.change = PartialChange()
        self.slots = self.slide = self.last_seen = self.conflict = None

    def commit(self, sample, moves, state):
        self.moves.extend(moves)
        self.state = state
        self.window.clear()
        self.hidden.clear()
        self.pair.clear()
        self.interrupted.clear()
        self.change.frames.clear()
        sample.pop("changed_face", None)
        self.slide = self.conflict = None
        sample.update(status="tracked", decision="ready", conflicts=0, pending=[], possible=[])
        return sample

    def observe(self, ms, faces):
        return observation(faces)

    def step(self, ms, faces, flow=None):
        sample, pose, fits = self.observe(ms, faces)
        self.observation = pose, fits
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
        if self.locked:
            changed = self.change.observe(ms, pose, fits, self.state)
            if changed:
                sample.update(changed_face=changed, status="uncertain")
        if self.locked and len(fits) != 1 and sample["visible"] >= 4:
            self.interrupted.remember(ms, pose, self.grip)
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
            if not pair:
                pair = self.interrupted.recover(ms, states, colors, costs)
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
