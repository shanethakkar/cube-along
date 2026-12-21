"""Register measured sticker positions across a short loss of the fixed centers."""

from collections import deque

import numpy as np

from .pose import CENTER, ROTATIONS, SLOTS
from .tracking import ACTIONS, CANONICAL, PERMUTATIONS
from .vision import FACES

# Cycling corner zero clockwise changes the indexing of all nine stickers.
ROLLS = np.stack([np.rot90(np.arange(9).reshape(3, 3), -i).ravel() for i in range(4)])
CORNERS = (np.arange(4)[None] - np.arange(4)[:, None]) % 4
CENTER_COLORS = dict(zip(CENTER, range(1, 7)))


class StickerTracks:
    """Keep the addresses of visible stickers. Never fill in missing colors."""

    def __init__(self):
        self.anchor = self.seen = self.last = None
        self.rotation = self.partial = self.primary = None
        self.planes = {}
        self.outlines = {}
        self.slides = deque()
        self.matches = deque()
        self.after = deque()

    def clear(self):
        """Forget turn evidence while keeping the physical grid reference."""
        self.slides.clear()
        self.matches.clear()
        self.after.clear()

    def align(self, ms, face, used):
        # Match the stabilized outline even if the detector cycles corners.
        # Reject a tie between two earlier faces or a contradictory center.
        match = None
        for key, (stamp, corners, slots) in self.planes.items():
            if ms-stamp > 260 or key in used or face.stickers[4] not in ("?", FACES[CENTER_COLORS[key]]):
                continue
            errors = np.linalg.norm(corners[CORNERS]-face.corners, axis=(1, 2))
            if errors.min() > .65*np.linalg.norm(corners-corners.mean(axis=0)):
                continue
            if match is not None:
                return None
            match = slots[ROLLS[errors.argmin()]]
        return match

    def register(self, ms, faces, pose, fits, direct):
        self.partial = self.primary = None
        self.outlines = {}
        if self.seen is not None and ms-self.seen > 300:
            self.anchor = None
            self.planes.clear()
            self.clear()
        if direct:
            rotation = pose.rotation @ ROTATIONS[fits[0]].T
            if self.rotation is not None and np.trace(rotation @ self.rotation.T) < 2.6:
                self.clear()
            self.anchor = ms
            self.planes.clear()
            self.rotation = rotation
        if self.anchor is None or ms-self.anchor > 3500:
            return None

        # Two measured planes constrain tilt even with one obscured center.
        # A single plane can only continue a recently observed corner order.
        current = {}
        if len(fits) and len(pose.faces) >= 2 and not any(f.projected for f in pose.faces):
            rotations = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
            trace = (self.rotation*rotations).sum(axis=(1, 2))
            pick = trace.argmax()
            if trace[pick] > 2.85:  # within 23 degrees
                self.rotation = rotations[pick]
                if not direct and len(fits) > 1:
                    self.partial = self.rotation
                current = {id(f): SLOTS[fits[pick], cells] for f, cells in zip(pose.faces, pose.cells)}

        colors = np.zeros(54, np.uint8)
        used = set()
        for i, face in enumerate(faces):
            if face.projected:
                continue
            slots = current.get(id(face))
            if slots is None:
                slots = self.align(ms, face, used)
            if slots is None or slots[4] in used:
                continue
            used.add(slots[4])
            self.seen = ms
            self.planes[slots[4]] = ms, face.corners, slots
            self.outlines[CENTER_COLORS[slots[4]]] = face.corners-face.corners.mean(axis=0)
            colors[slots] = [FACES.index(c) if c != "?" else 0 for c in face.stickers]
            if i == 0:
                self.primary = slots, colors[slots]
        return colors

    def motion(self, ms, flow):
        # Flow belongs to the previous primary grid. It measures a band
        # sliding relative to the two other rows or columns of that grid.
        if self.primary is None or not flow or not flow.band or not 0 < ms-self.last <= 150:
            return
        slots, colors = self.primary
        axis, edge, _ = flow.band
        band = np.take(np.arange(9).reshape(3, 3), edge, axis)
        if np.count_nonzero(colors[band]) < 2:
            return
        ids = slots[band]
        before = [known[ids] for stamp, known in self.matches if 0 < ms-stamp < 350]
        if before:
            known = ids[np.any(before, axis=0)]
            if len(known) >= 2:
                self.slides.append((ms, flow.turn(slots), known))

    def observe(self, ms, faces, flow, pose, fits, direct, state, hidden):
        self.motion(ms, flow)
        self.last = ms
        colors = self.register(ms, faces, pose, fits, direct)
        for queue, age in ((self.matches, 350), (self.slides, 600), (self.after, 350)):
            while queue and ms-queue[0][0] > age:
                queue.popleft()
        if colors is None:
            return
        self.matches.append((ms, colors == state))
        if not self.slides or np.count_nonzero(colors) < 5:
            return

        # A sliding finger alone is insufficient. The same sticker positions
        # must have changed, and the endpoint must select the move uniquely.
        move = self.slides[-1][1]
        index = ACTIONS.index(move)
        states = state[PERMUTATIONS]
        errors = np.count_nonzero((colors != 0) & (states != colors), axis=1)
        if not errors[0]:
            self.after.clear()
        if errors[0] < 2 or errors[index] or np.count_nonzero(errors == 0) != 1:
            return
        if self.after and self.after[-1][1] != move:
            self.after.clear()
        self.after.append((ms, move, colors))
        if len(self.after) < 3 or ms-self.after[0][0] < 80:
            return
        seen = np.count_nonzero([row for _, _, row in self.after], axis=0) >= 2
        changed = seen & (state != states[index])
        if not any(m == move and changed[ids].sum() >= 2 for _, m, ids in self.slides):
            return
        if hidden.possible.any():
            # Never use a carried orientation to dismiss a concealed turn.
            if not len(fits) or hidden.alternatives(states, index, [np.where(seen, colors, 0)]) is not None:
                return
            alternatives = states[hidden.possible][:, PERMUTATIONS[index]]
            readings = pose.colors[CANONICAL[fits]][:, None]
            if np.any(np.all((readings == 0) | (readings == alternatives), axis=2)):
                return
        return [move], states[index].copy()
