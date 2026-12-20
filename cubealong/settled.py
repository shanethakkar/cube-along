"""Check one slow turn between stable views. No access to lesson prompts."""

from collections import deque

import numpy as np

from .faces import CENTERS
from .geometry import NORMALS, dot
from .pose import CENTER, SLOTS, fit_pose, indices
from .scan import TOP, face_points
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
        if np.any(pose.colors[CENTER]):
            centers = pose.colors[CANONICAL[:, CENTER]]
            fits = np.flatnonzero(np.all((centers == 0) | (centers == np.arange(1, 7)), axis=1))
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

    def step(self, ms, faces):
        sample, pose, fits = observation(faces)
        if self.last_clean is None or ms - self.last_clean > 250:
            self.evidence.clear()
            self.start_views.clear()
        if self.previous is None or ms - self.previous > 250:
            self.conflict_since = None
        if not len(fits) or sample["visible"] < 6:
            return sample
        # With one center, keep all four possible twists of the visible face.
        # A move is plausible if ANY registration agrees with the camera.
        readings = pose.colors[CANONICAL[fits]]
        states = self.state[PERMUTATIONS]
        errors = (readings[:, None] != 0) & (readings[:, None] != states)
        direct = len(fits) == 1 and sample["visible"] >= 10
        per_grip = errors.sum(axis=2)
        if len(fits) > 1 and sample["visible"] >= 10:
            # A second center may be covered. Require a unique, exact fit
            # across the visible sticker pattern on at least two faces.
            # Include every legal turn once the starting scan is registered.
            scores = per_grip.min(axis=1) if self.locked else per_grip[:, 0]
            if scores.min() == 0 and np.partition(scores, 1)[1] >= 3:
                choice = [scores.argmin()]
                fits = fits[choice]
                readings, errors, per_grip = readings[choice], errors[choice], per_grip[choice]
                sample["pattern_grip"] = True
        anchored = direct or sample.get("pattern_grip", False)
        if not anchored and not self.locked:
            return sample
        costs = per_grip.min(axis=0)
        matches = costs == 0
        if anchored:
            self.previous = ms
            sample["status"] = "uncertain"
            sample["conflicts"] = int(costs.min() if self.locked else costs[0])
            if sample["conflicts"]:
                best = costs.argmin() if self.locked else 0
                if not self.locked or (costs == costs[best]).sum() == 1:
                    sample["suspect"] = conflicts(pose, fits[0], errors[0, best])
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
        self.evidence.append((ms, matches, readings[0] if anchored else None, direct))
        sample["possible"] = [ACTIONS[i] for i in np.flatnonzero(possible)]
        if not direct or possible.sum() != 1:
            sample["reveal"] = reveal_pair(pose, states, possible)
        if not direct:
            return sample
        if possible.sum() != 1:
            sample["ambiguous"] = True
            return sample
        best = possible.argmax()
        sample.update(status="tracked", decision="provisional", pending=[ACTIONS[best]])
        registered = [e[2] for e in self.evidence if e[2] is not None]
        if sum(e[3] for e in self.evidence) < 2 or len(self.evidence) < 3 or ms-self.evidence[0][0] < 100:
            return sample
        # Count distinct observed stickers, never repeated votes at one spot.
        # Single-face views can narrow possibilities but cannot replace the
        # evidence required from uniquely registered multi-face views.
        visible = np.count_nonzero(registered, axis=0) >= 2
        differences = (states[:, visible] != states[best, visible]).sum(axis=1)
        if differences[0] < 3 or np.delete(differences, best).min() < 2:
            sample["ambiguous"] = True
            sample["reveal"] = reveal_pair(pose, states, possible)
            return sample
        self.moves.append(ACTIONS[best])
        self.state = states[best].copy()
        self.evidence.clear()
        sample.update(decision="ready", pending=[])
        return sample
