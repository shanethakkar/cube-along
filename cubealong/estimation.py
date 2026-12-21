"""Estimate sticker layouts independently of the observed move history."""

from collections import deque
from functools import lru_cache

import numpy as np

from .grips import GripCandidates
from .paths import PathEvidence
from .pose import CENTER, POINTS, ROTATIONS, SLOTS
from .sequence import TurnConsensus
from .settled import center_fits, reveal_pair
from .stream import SequenceEvidence
from .strips import StickerTracks
from .temporal import TemporalTracker, color_scores
from .tracking import CANONICAL, PERMUTATIONS
from .vision import FACES


def sticker_map(layout):
    return {point: FACES[color] for point, color in zip(POINTS, layout)}


@lru_cache(maxsize=1)
def neighborhoods():
    """Breadth first, merging all paths with the same sticker permutation."""
    layers = [np.arange(54, dtype=np.uint8)[None]]
    seen = {layers[0].tobytes()}
    for _ in range(3):
        layer = []
        for parent in layers[-1]:
            for child in parent[PERMUTATIONS[1:]]:
                key = child.tobytes()
                if key not in seen:
                    seen.add(key)
                    layer.append(child)
        layers.append(np.stack(layer))
    return np.vstack(layers), np.repeat(np.arange(4), [len(layer) for layer in layers])


class GripMemory:
    """Follow a visible grid while its orientation stays continuous."""

    def __init__(self):
        self.rotation = self.seen = None
        self.outlines = {}

    def register(self, ms, pose, fits):
        if pose is None or not len(fits) or any(f.projected for f in pose.faces):
            return None
        rotations = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
        direct = len(fits) == 1
        if not direct and (self.seen is None or ms-self.seen > 250):
            return None
        if self.seen is not None and ms-self.seen <= 250:
            cos = ((rotations*self.rotation).sum(axis=(1, 2))-1)/2
            pick = int(cos.argmax())
            if direct and cos[pick] < .5:
                return None
            if not direct:
                # A nearly frontal plane can flip tilt. Check the actual
                # corner correspondence in the image to preserve roll.
                for face, cells in zip(pose.faces, pose.cells):
                    center = pose.colors[cells[4]]
                    if center not in self.outlines:
                        continue
                    previous = self.outlines[center]
                    corners = face.corners
                    scale = np.linalg.norm(previous-previous.mean(axis=0))
                    errors = []
                    for fit in fits:
                        slots = SLOTS[fit, cells[[0, 2, 8, 6]]]
                        aligned = corners[np.argsort(slots)]
                        errors.append(np.linalg.norm(aligned-previous)/scale)
                    pick = int(np.argmin(errors))
                    if errors[pick] > .65 or cos[pick] < .25:
                        return None
                    break
                else:
                    return None
        else:
            pick = 0
        fit = fits[pick]
        self.seen, self.rotation = ms, rotations[pick]
        self.outlines = {}
        for face, cells in zip(pose.faces, pose.cells):
            center = pose.colors[cells[4]]
            if center:
                slots = SLOTS[fit, cells[[0, 2, 8, 6]]]
                self.outlines[center] = face.corners[np.argsort(slots)]
        return fit


class LayoutSearch:
    """Compare reachable states against repeated, registered camera observations."""

    def __init__(self):
        self.frames = deque()
        self.previous = None
        self.candidates = None
        self.anchor = None

    def reset(self, ms, old):
        self.previous = ms, old
        self.anchor = ms
        self.frames.clear()
        self.candidates = None

    def observe(self, ms, pose, fit, direct, state, moving):
        slots = CANONICAL[fit]
        colors = pose.colors[slots]
        delta = (colors != 0) & (colors != state)
        self.candidates = None
        if self.anchor is None:
            self.anchor = ms
        if not delta.any():
            if direct and np.count_nonzero(colors) >= 10:
                self.anchor = ms
                self.frames.clear()
            return None
        if np.count_nonzero(delta) < 2:
            return None
        while self.frames and ms-self.frames[0][0] > 420:
            self.frames.popleft()
        self.frames.append((ms, colors, color_scores(pose)[slots], direct, moving))
        # Use the newest compatible suffix. A later clear view can revise
        # an earlier hypothesis. Do not blend two different endpoints.
        window = []
        union = np.zeros(54, np.uint8)
        for frame in reversed(self.frames):
            row = frame[1]
            if np.any((union != 0) & (row != 0) & (row != union)):
                break
            window.append(frame)
            union = np.maximum(union, row)
        span = ms-window[-1][0]
        if len(window) < 3 or span < 90:
            return None
        readings = np.stack([r[1] for r in window])
        seen = np.count_nonzero(readings, axis=0) >= 2
        changes = seen & (union != state)
        if changes.sum() < 3:
            return None
        # Weak, undecided color votes help rank hypotheses but cannot
        # satisfy the repeated sticker requirements above.
        scores = np.mean([r[2] for r in window], axis=0)
        direct_rows = [r for r in window if r[3]]
        verified = np.zeros_like(seen)
        if direct and len(direct_rows) >= 3 and ms-direct_rows[-1][0] >= 90:
            verified = np.count_nonzero([r[1] for r in direct_rows], axis=0) >= 2
        strong = verified.sum() >= 10 and np.count_nonzero(verified & changes) >= 3
        permutations, depths = neighborhoods()
        elapsed = ms-self.anchor
        limit = 3 if strong and elapsed >= 300 and seen.sum() >= 14 else 2
        n = np.searchsorted(depths, limit, side="right")
        states = state[permutations[:n]]
        depth = depths[:n]
        # Also reconsider the layout from before a recent correction or
        # turn. This allows a bad branch to be abandoned in one step.
        if strong and self.previous and ms-self.previous[0] <= 2000:
            short = depths <= 2
            prior = self.previous[1][permutations[short]]
            states = np.vstack([states, prior])
            depth = np.r_[depth, depths[short]+1]
        visible = np.flatnonzero(scores.max(axis=1))
        likelihood = scores[visible, states[:, visible]].sum(axis=1)
        penalty = .65 if elapsed < 220 and not any(r[4] for r in window) else .35
        cost = likelihood.max()-likelihood + penalty*depth
        errors = np.count_nonzero(states[:, seen] != union[seen], axis=1)
        order = np.argsort(cost+errors)
        self.candidates = states[order[:6]]
        best = order[0]
        if errors[best] or np.any((colors != 0) & (states[best] != colors)):
            return None
        other = np.any(states != states[best], axis=1)
        if np.any(other & (errors == 0) & (depth <= depth[best])):
            return None
        if strong:
            # A carried grid may rank the options, but direct observations
            # alone must separate this layout from equally short rivals.
            rivals = states[other & (depth <= depth[best])]
            if np.all(np.count_nonzero(rivals[:, verified] != union[verified], axis=1) >= 2):
                return "recovered", states[best].copy()
        # Do not explain a uniform strip as two moves or guess a pair
        # from a turning layer that hasn't settled.
        if span < 160 or (depth[best] > 1 and (moving or len(np.unique(union[changes])) < 2)):
            return None
        return "likely", states[best].copy()


class StateTracker(TemporalTracker):
    """Keep turn evidence and estimated endpoints as separate outputs."""

    def __init__(self, scan=None, *, paths=True, practice=False):
        super().__init__(scan)
        self.tracks = StickerTracks() if practice else None
        self.consensus = TurnConsensus() if practice else None
        self.orientation = GripMemory()
        self.grips = GripCandidates()
        self.stream = SequenceEvidence(scan)
        self.paths = PathEvidence() if paths else None
        self.search = LayoutSearch()
        self.estimate = self.state
        self.gap_index = None
        self.preview_ms = None

    def observe(self, ms, faces):
        sample, pose, fits = super().observe(ms, faces)
        if self.grips.update(ms, faces, pose, fits, self.state):
            # Keep all rolls of the remaining observed center. A competing
            # grip can withhold a decision, never manufacture a new center.
            warm = CENTER[np.isin(pose.colors[CENTER], (1, 2))]
            pose.colors[warm] = 0
            fits = center_fits(pose)
            sample.update(visible=int(np.count_nonzero(pose.colors)), ambiguous_grip=True)
        anchor = self.state if self.locked and not self.hidden.possible.any() else None
        if self.paths:
            self.paths.observe(ms, pose, fits, anchor)
        self.stream.follow(ms, faces, pose, fits, anchor)
        return sample, pose, fits

    def commit(self, sample, moves, state):
        if moves and not sample.get("sequence") and (
                self.stream.conflicts(self.state, state)
                or (self.paths and len(moves) == 1 and self.paths.conflicts(self.state, state))):
            sample.pop("recovered_pair", None)
            sample.update(ambiguous=True, status="uncertain", decision="uncertain")
            return sample
        if self.paths:
            if not moves:
                moves = self.paths.explain(self.state, state)
                if moves:
                    sample["path_recovered"] = True
            self.paths.frames.clear()
        return super().commit(sample, moves, state)

    def step(self, ms, faces, flow=None):
        before = self.state
        count = len(self.moves)
        sample = super().step(ms, faces, flow)
        pose, fits = self.observation
        fit = self.orientation.register(ms, pose, fits)
        direct = fit is not None and len(fits) == 1
        sample["grip"] = "direct" if direct else "continued" if fit is not None else "lost"
        if sample.get("projected"):
            sample["grip"] = "projected"
        if direct and len(self.moves) == count and sample["decision"] != "rescan":
            recovered = self.stream.resolve(ms, self.state, self.hidden.possible, self.locked)
            if recovered:
                self.locked = True
                sample["sequence"] = True
                self.commit(sample, *recovered)
                if len(self.moves) == count:
                    self.gap_index = count
                    sample["recovered_layout"] = True
                for key in ("suspect", "hidden", "ambiguous", "reveal"):
                    sample.pop(key, None)
        if len(self.moves) != count or sample.get("sequence"):
            self.search.reset(ms, before)
            self.preview_ms = None
        elif self.locked and fit is not None:
            result = self.search.observe(ms, pose, fit, direct, self.state, bool(flow and flow.moving))
            if result and not direct:
                # A regrip can look like a turn if the plane was placed
                # wrong. Compare against every center-compatible roll.
                rolls = pose.colors[CANONICAL[fits]]
                if np.any(np.all((rolls == 0) | (rolls == self.state), axis=1)):
                    result = None
            if result:
                quality, layout = result
                if quality == "recovered" and not self.hidden.possible.any():
                    self.commit(sample, [], layout)
                    self.search.reset(ms, before)
                    self.preview_ms = None
                    if len(self.moves) == count:
                        self.gap_index = count
                        sample["recovered_layout"] = True
                    sample.pop("suspect", None)
                else:
                    self.preview_ms = ms
                    self.estimate = layout
            elif self.preview_ms is not None:
                colors = pose.colors[CANONICAL[fit]]
                if np.count_nonzero((colors != 0) & (colors != self.estimate)) >= 2:
                    self.preview_ms = None
            if self.search.candidates is not None and sample["decision"] == "uncertain":
                rivals = self.search.candidates
                sample["reveal"] = reveal_pair(pose, rivals, np.ones(len(rivals), bool))
        if self.consensus is not None:
            self.check_consensus(ms, faces, flow, sample, before, direct)
        if (self.preview_ms is None or ms-self.preview_ms > 350
                or sample["decision"] == "rescan"):
            self.estimate = self.state
            self.preview_ms = None
        else:
            sample.update(decision="uncertain", status="uncertain")
        sample["layout"] = ("likely" if self.preview_ms is not None else
                            "tracked" if sample["decision"] == "ready" else "holding")
        sample["history_gap"] = self.gap_index is not None
        return sample

    def check_consensus(self, ms, faces, flow, sample, before, direct):
        """Only fill a gap left by the existing turn and layout checks."""
        slide = self.tracks.observe(ms, faces, flow, *self.observation, direct, self.state, self.hidden)
        if not self.locked or sample["decision"] == "rescan" or self.state is not before:
            self.tracks.clear()
            self.consensus.rows.clear()
            return
        result = self.consensus.observe(ms, *self.observation, self.state, self.hidden)
        if result and slide and result[0] != slide[0]:
            return
        if not (result or slide):
            return
        self.commit(sample, *(result or slide))
        if self.state is before:  # A competing sequence vetoed this turn.
            return
        self.consensus.rows.clear()
        self.search.reset(ms, before)
        self.preview_ms = None
        self.tracks.clear()
        sample["consensus" if result else "slide"] = True
        for key in ("suspect", "hidden", "ambiguous", "reveal"):
            sample.pop(key, None)
        if not direct:
            sample.update(status="uncertain", decision="uncertain")
