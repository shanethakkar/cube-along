"""Track slow turns between steady views. No access to lesson prompts."""

from collections import deque

import cv2
import numpy as np

from .faces import CENTERS
from .geometry import NORMALS, dot
from .pose import CENTER, ROTATIONS, SLOTS, fit_pose, indices
from .scan import TOP, face_points
from .sequence import HiddenTurn, TurnPair
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS, initial_state
from .vision import FACES

FACE_CELLS = {f: indices(face_points(f)) for f in TOP}


def reveal_pair(pose, states, matches):
    """Pick an adjacent face that best distinguishes the remaining explanations."""
    known = [FACES[face] for face in pose.colors[CENTER] if face]
    if not known:
        return None
    # Also distinguish doing nothing from a single plausible turn.
    candidates = states[matches | (np.arange(len(matches)) == 0)]
    scores = {}
    for anchor in known:
        for face, slots in FACE_CELLS.items():
            if dot(NORMALS[anchor], NORMALS[face]) != 0:
                continue
            grids = candidates[:, slots]
            differences = np.count_nonzero(grids[:, None] != grids[None, :], axis=2)
            scores[anchor, face] = (np.count_nonzero(differences), face not in known,
                                    int(differences.sum()))
    return max(scores, key=scores.get)


def reliability(pose):
    """Separate a patch's competing color votes from foreshortening of the grid."""
    weights = np.ones(54)
    for face, slots in zip(pose.faces, pose.cells):
        if face.votes is None:
            continue
        top = np.sort(face.votes, axis=1)[:, -2:]
        weights[slots] = top[:, 1] - top[:, 0]
        if face.visibility is not None:
            weights[slots] *= .65 + .35*face.visibility
        edges = face.corners - np.roll(face.corners, 1, axis=0)
        area = cv2.contourArea(face.corners)
        if area < .24*np.max(np.sum(edges**2, axis=1)):
            weights[slots] *= .5
    return weights


def center_fits(pose):
    """All proper cube rotations matching the observed fixed centers."""
    if not np.any(pose.colors[CENTER]):
        return np.array([], dtype=int)
    centers = pose.colors[CANONICAL[:, CENTER]]
    return np.flatnonzero(np.all((centers == 0) | (centers == np.arange(1, 7)), axis=1))


def observation(faces):
    """Return every registration consistent with the visible fixed centers."""
    pose = fit_pose(faces, (768, 432))
    if len(faces) > 1 and (pose is None or len(pose.faces) < 2):
        alternate = fit_pose(faces, (768, 432), focal=960)
        if alternate is not None and len(alternate.faces) >= 2:
            pose = alternate
    sample = dict(faces=len(pose.faces) if pose else 0, visible=0, conflicts=0,
                  decision="uncertain", pending=[], status="lost", possible=[])
    fits = np.array([], dtype=int)
    if pose is not None:
        sample["visible"] = int(np.count_nonzero(pose.colors))
        if len(pose.faces) < 2 or sample["visible"] < 10:
            sample["status"] = "uncertain"
        fits = center_fits(pose)
    return sample, pose, fits


def conflicts(pose, rotation, wrong):
    """Locate disagreements for the preview without replacing any measured color."""
    points = []
    for face, slots in zip(pose.faces, pose.cells):
        mask = wrong[SLOTS[rotation, slots]]
        if mask.any():
            points.extend(face.project(CENTERS[mask]))
    return points


class SettledTracker:
    """Register a held start, then compare each new view to 19 legal outcomes."""

    def __init__(self, scan=None):
        self.state = initial_state([] if scan is None else None, scan)
        self.locked = False
        self.moves = []
        self.start_views = deque()
        self.evidence = deque()
        self.previous = None
        self.last_clean = None
        self.conflict_since = None
        self.pair = TurnPair()
        self.hidden = HiddenTurn()
        self.rotation = None
        self.oriented_at = None
        self.slots = None
        self.slide = None

    def register(self, ms, sample, pose, fits, per_grip):
        """Choose an orientation from centers, the pattern or a recent 3D pose."""
        rotations = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
        scores = per_grip.min(axis=1) if self.locked else per_grip[:, 0]
        choice = int(scores.argmin())
        if len(fits) > 1:
            margin = np.partition(scores, 1)[1] - scores[choice]
            if scores[choice] > 1 or margin < 3:
                if self.oriented_at is None or ms-self.oriented_at > 180:
                    return None
                cosines = ((self.rotation*rotations).sum(axis=(1, 2))-1)/2
                choice = int(cosines.argmax())
                if cosines[choice] <= .9 or scores[choice] != 0:
                    return None
                # Never break a tie in favor of a turn over an unchanged state.
                if per_grip[:, 0].min() == 0 and per_grip[choice, 0]:
                    return None
                sample["continued"] = True
            sample["pattern_grip"] = True
        self.slots = SLOTS[fits[choice], pose.cells[0]]
        if not sample.get("continued") and scores[choice] == 0:
            self.rotation, self.oriented_at = rotations[choice], ms
        return choice

    def step(self, ms, faces, flow=None):
        sample, pose, fits = observation(faces)
        self.observation = pose, fits
        if self.slide and ms-self.slide[0] > 350:
            self.slide = None
        if self.locked and flow is not None and self.slots is not None:
            turn = flow.turn(self.slots)
            if turn:
                self.slide = ms, turn
        self.slots = None
        if self.slide:
            sample["slide"] = self.slide[1]
        if self.last_clean is None or ms - self.last_clean > 250:
            self.evidence.clear()
            self.start_views.clear()
            self.pair.clear()
            self.hidden.times.clear()
        if self.previous is None or ms - self.previous > 250:
            self.conflict_since = None
        if not len(fits) or sample["visible"] < 6:
            return sample
        states = self.state[PERMUTATIONS]
        direct = len(fits) == 1 and sample["visible"] >= 10
        readings = pose.colors[CANONICAL[fits]]
        errors = (readings[:, None] != 0) & (readings[:, None] != states)
        per_grip = errors.sum(axis=2)
        choice = self.register(ms, sample, pose, fits, per_grip)
        anchored = choice is not None and sample["visible"] >= (10 if self.locked else 7)
        if not anchored and not self.locked:
            return sample
        # If the orientation is still unknown, keep any move consistent
        # with at least one of the four twists around the visible center.
        costs = per_grip.min(axis=0) if choice is None else per_grip[choice]
        matches = costs == 0
        if anchored:
            fit = fits[choice]
            wrong = errors[choice]
            penalties = wrong @ reliability(pose)[CANONICAL[fit]]
        if not self.locked and anchored and costs[0] == 1 and penalties[0] < .75:
            # One unreliable non-center may help register a known start.
            # Never use this exception as evidence of a turn.
            sample["suspect"] = conflicts(pose, fit, wrong[0])
            sample["weak_start"] = True
            matches[0] = True
        if self.locked and direct:
            pair = self.pair.observe(ms, states, readings[0], costs)
            if pair and not self.hidden.possible.any():
                moves, self.state = pair
                self.moves.extend(moves)
                self.pair.clear()
                self.hidden.clear()
                self.evidence.clear()
                self.slide = self.conflict_since = None
                self.previous = self.last_clean = ms
                sample.update(decision="ready", status="tracked", recovered_pair=True)
                return sample
        if anchored:
            self.previous = ms
            sample["status"] = "uncertain"
            sample["conflicts"] = int(costs.min() if self.locked else costs[0])
            if sample.get("weak_start"):
                sample["conflicts"] = 0
            if sample["conflicts"]:
                best = penalties.argmin() if self.locked else 0
                if not self.locked or (costs == costs[best]).sum() == 1:
                    sample["suspect"] = conflicts(pose, fit, wrong[best])
                    if (best and costs[best] == 1 and costs[0] >= 4
                            and np.partition(costs, 1)[1] >= 3):
                        sample["closest"] = ACTIONS[best]
                if self.conflict_since is None:
                    self.conflict_since = ms
                if ms - self.conflict_since >= 1500:
                    sample["decision"] = "rescan"
                # A noisy reading cannot vote. Keep recent clean evidence
                # only if the same move is still the unique closest fit.
                compatible = (best and costs[best] == 1 and (costs == 1).sum() == 1
                              and all(entry[1][best] for entry in self.evidence))
                if not compatible:
                    self.evidence.clear()
                self.start_views.clear()
                return sample
            self.last_clean = ms
            self.conflict_since = None
        if not matches.any():
            return sample

        # A verified start can establish a grip without eliminating every
        # hidden turn. Afterwards an unresolved tie must never advance it.
        if matches[0]:
            # A view compatible with no change adds no positive evidence.
            # It can still contradict an earlier proposed turn.
            if self.evidence and not (matches & np.logical_and.reduce(
                    [e[1] for e in self.evidence])).any():
                self.evidence.clear()
            if not anchored:
                sample["reveal"] = reveal_pair(pose, states, matches)
                return sample
            if self.locked:
                self.hidden.observe(ms, matches)
            if self.locked and matches[1:].any():
                sample["ambiguous"] = True
                sample["reveal"] = reveal_pair(pose, states, matches)
                return sample
            self.evidence.clear()
            sample["status"] = "tracked"
            if self.locked:
                sample["decision"] = "ready"
                return sample
            while self.start_views and ms-self.start_views[0] > 500:
                self.start_views.popleft()
            self.start_views.append(ms)
            if len(self.start_views) >= 3 and ms-self.start_views[0] >= 100:
                self.locked = True
                sample["decision"] = "ready"
            return sample

        return self.changed(ms, sample, pose, states, matches, direct,
                            readings[choice] if anchored else None)

    def changed(self, ms, sample, pose, states, matches, direct, reading):
        # Only actual evidence of change enters this window. Incompatible
        # views drop older hypotheses. No history survives a confirmed move.
        while self.evidence and ms-self.evidence[0][0] > 500:
            self.evidence.popleft()
        possible = matches.copy()
        if self.evidence:
            possible &= np.logical_and.reduce([e[1] for e in self.evidence])
            if not possible.any():
                self.evidence.clear()
                possible = matches
        self.evidence.append((ms, matches, reading, direct))
        sample["possible"] = [ACTIONS[i] for i in np.flatnonzero(possible)]
        if not direct or possible.sum() != 1:
            sample["reveal"] = reveal_pair(pose, states, possible)
        # A quick change of angle may hide the second center by the
        # final frame. Require independent multi-face evidence first.
        recent = [e for e in self.evidence if e[3] and ms-e[0] <= 200]
        sliding = self.slide and self.slide[1] in sample["possible"]
        supported = len(recent) >= 3
        if not direct and not (supported and matches.sum() == 1 and possible.sum() == 1):
            return sample
        if possible.sum() != 1:
            sample["ambiguous"] = True
            return sample
        best = possible.argmax()
        sample.update(status="tracked", decision="provisional", pending=[ACTIONS[best]])
        readings_seen = [e[2] for e in self.evidence if e[2] is not None]
        if sum(e[3] for e in self.evidence) < 2 or len(self.evidence) < 3 or ms-self.evidence[0][0] < 100:
            return sample
        # Count distinct observed stickers, never repeated votes at one spot.
        # Single-face views can narrow possibilities but cannot replace the
        # evidence required from uniquely registered multi-face views.
        seen = np.count_nonzero(readings_seen, axis=0)
        differs = states != states[best]
        repeated = differs[:, seen >= 2].sum(axis=1)
        margin = np.delete(repeated, best).min()
        strong = repeated[0] >= 3 and margin >= 2
        if not strong and sliding and direct and len(recent) >= 3:
            # Relative motion can corroborate complementary views. Require
            # a unique choice even using only repeated sticker positions.
            combined = differs[:, seen >= 1].sum(axis=1)
            strong = (repeated[0] >= 2 and margin >= 1 and combined[0] >= 4
                      and np.delete(combined, best).min() >= 3)
            sample["motion_supported"] = bool(strong)
        if not strong:
            sample["ambiguous"] = True
            sample["reveal"] = reveal_pair(pose, states, possible)
            return sample
        alternatives = self.hidden.alternatives(states, best, readings_seen)
        if alternatives is not None:
            sample.update(ambiguous=True, decision="uncertain", pending=[], hidden=True,
                          status="uncertain", reveal=reveal_pair(
                              pose, alternatives, np.ones(len(alternatives), bool)))
            return sample
        self.hidden.clear()
        self.slide = None
        self.pair.clear()
        sample.pop("reveal", None)
        sample["partial_finish"] = not direct
        self.moves.append(ACTIONS[best])
        self.state = states[best].copy()
        self.evidence.clear()
        sample.update(decision="ready", pending=[])
        return sample
