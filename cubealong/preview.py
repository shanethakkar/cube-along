"""Causal evidence for the comparison display. Never confirm a move here."""

from collections import deque

import cv2
import numpy as np

from .calibration import ORDER
from .pose import CENTER, ROTATIONS, SLOTS
from .recovery import Recovery, measure
from .vision import FACES

WARM = np.array([color in ("R", "L") for color in FACES])
COLOR_IDS = np.array([FACES.index(color) for color in ORDER], np.uint8)


class StickerMemory:
    """Pool recent votes in physical sticker coordinates, only on a measured grip."""

    def __init__(self):
        self.history = deque(maxlen=6)
        self.rotation = None

    def step(self, ms, pose, fits, moving):
        if moving or len(fits) != 1 or any(f.projected for f in pose.faces):
            self.history.clear()
            self.rotation = None
            return None
        rotation = pose.rotation @ ROTATIONS[fits[0]].T
        if self.rotation is not None and (rotation*self.rotation).sum() < 2.88:
            self.history.clear()
        self.rotation = rotation
        while self.history and ms-self.history[0][0] > 180:
            self.history.popleft()
        votes = np.zeros((54, 6), np.float32)
        for face, cells in zip(pose.faces, pose.cells):
            if face.votes is None:
                continue
            slots = SLOTS[fits[0], cells]
            votes[slots] = face.votes
            if face.visibility is not None:
                votes[slots] *= face.visibility[:, None]
        # Weak readings must never supply their own grip or a hidden sticker.
        votes[CENTER] = 0
        self.history.append((ms, votes))
        if len(self.history) < 3 or ms-self.history[0][0] < 65:
            return None
        samples = np.stack([v for _, v in self.history])
        mean = samples.mean(axis=0)
        best = mean.argmax(axis=1)
        second, first = np.sort(mean, axis=1)[:, -2:].T
        winners = samples[:, np.arange(54), best]
        clear = (first >= .32) & (first-second >= .22)
        clear &= (winners >= .25).sum(axis=0) >= 3
        clear &= (winners[-1] >= .25) & (votes.argmax(axis=1) == best)
        return np.where(clear, COLOR_IDS[best], 0)


def contradicts(views, previous, best):
    """At least one roll fits best. All rolls must rule out the old layout."""
    if not len(views):
        return False
    known = views != 0
    if not np.any(np.all(~known | (views == best), axis=1)):
        return False
    changed = known & (views != previous) & ~(WARM[views] & WARM[previous])
    return bool(np.all(changed.any(axis=1)))


class LayoutPreview:
    """Hold the last displayed layout while a new leader is being checked."""

    def __init__(self, start):
        self.state = start.copy()
        self.leader = None
        self.samples = deque(maxlen=8)
        self.changes = 0
        self.reason = "start"
        self.changed_at = self.last_fit = None

    def step(self, ms, best, margin, views, update, pooled=None):
        if (not np.array_equal(best, self.leader) or
                (self.samples and ms-self.samples[-1][0] > 180)):
            self.leader = best.copy()
            self.since = ms
            self.samples.clear()
        self.samples.append((ms, views.copy()))
        reason = None
        if update is not None:
            reason = "supported"
        elif (ms-self.since >= 65 and margin >= 4 and not np.array_equal(best, self.state)
              and len(views) and np.any(np.all((views == 0) | (views == best), axis=1))):
            hits = sum(contradicts(v, self.state, best) for stamp, v in self.samples
                       if ms-stamp <= 180)
            if hits >= 2:
                reason = "repeated"
            elif (hits and pooled is not None and len(views) == 1 and
                  np.all((views[0] == 0) | (views[0] == best))):
                # Require additional support at a currently undecided cell.
                weak = np.where(views[0] == 0, pooled, 0)
                if contradicts(weak[None], self.state, best):
                    reason = "pooled"

        if reason:
            selected = update if update is not None else best
            if not np.array_equal(self.state, selected):
                self.changes += 1
                self.state = selected.copy()
                self.changed_at = ms
                self.last_fit = None
            self.reason = reason
        if len(views) and np.any(np.all((views == 0) | (views == self.state), axis=1)
                                 & (np.count_nonzero(views, axis=1) >= 6)):
            self.last_fit = ms
        return reason

    def stale(self, ms):
        return self.last_fit is None or ms-self.last_fit > 300


class PreviewTracker:
    """Share the exact layout decision between live capture and offline scoring."""

    def __init__(self, start, rapid=True):
        self.search = Recovery(start, partial=True, rapid=rapid)
        self.stickers = StickerMemory()
        self.preview = LayoutPreview(start)

    def observe(self, ms, faces, activity, prob):
        pose, fits, views, patterns = measure(faces)
        search = self.search
        update = search.camera(ms, views, patterns, activity, prob)
        best = search.states[0]
        self.margin = float(search.costs[1]) if len(search.costs) > 1 else 0.
        moving = (activity >= .5 or search.last_branch == ms or
                  not np.array_equal(self.preview.leader, best))
        pooled = self.stickers.step(ms, pose, fits, moving)
        self.preview.step(ms, best, self.margin, views, update, pooled)
        return pose, fits, views, patterns, update


class GripCandidates:
    """Carry possible 3D orientations briefly. They never vote on the stickers."""

    def __init__(self):
        self.angles = self.costs = self.last = self.direct = None
        self.pending = None

    def step(self, ms, pose, fits):
        if self.last is not None and ms-self.last > 180:
            self.angles = self.costs = None
        if pose is None or np.count_nonzero(pose.colors) < 5:
            return None
        if not len(fits):
            if np.any(pose.colors[CENTER]):
                return None
            # Without a measured center only recent continuity can
            # distinguish the 24 possible assignments of axes.
            fits = np.arange(len(ROTATIONS))
        angles = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
        costs = np.zeros(len(fits))
        if self.angles is not None:
            # Keep alternate rolls alive even if their current score is worse.
            cos = (np.einsum("ijk,ljk->il", angles, self.angles)-1)/2
            distance = np.arccos(np.clip(cos, -1, 1))
            costs = np.min(distance + np.exp((self.last-ms)/1100)*self.costs, axis=1)
            costs -= costs.min()
        self.angles, self.costs, self.last = angles, costs, ms
        if len(fits) == 1:
            self.direct = ms
            return None
        if self.direct is None or ms-self.direct > 1200 or np.partition(costs, 1)[1] < .28:
            return None
        return angles[costs.argmin()]

    def follow(self, view, ms, pose, fits):
        if len(fits) == 1 and view.rotation is not None:
            direct = pose.rotation @ ROTATIONS[fits[0]].T
            # A bad center can reverse the grip. Require another nearby
            # measurement before even offering a large jump to CubeView.
            if (direct*view.rotation).sum() < 1.85:
                last = self.pending
                self.pending = ms, direct
                if last is None or ms-last[0] > 180 or (last[1]*direct).sum() < 2.85:
                    view.follow(ms, None, (), [])
                    return
            else:
                self.pending = None
        inferred = self.step(ms, pose, fits)
        if len(fits) == 1:
            view.follow(ms, pose, fits, [])
            return
        if (inferred is None or view.rotation is None or view.seen is None
                or ms-view.seen > 180 or (inferred*view.rotation).sum() < 2.7):
            view.follow(ms, None, (), [])
            return
        # Preserve tilt when a lone square flips between two pose solutions.
        # With a second plane, follow tilt too, but damp weak measurements.
        delta = cv2.Rodrigues(inferred @ view.rotation.T)[0].ravel()
        if len(pose.faces) == 1:
            delta[:2] = 0.
        view.partial = True
        view.update(ms, cv2.Rodrigues(.55*delta)[0] @ view.rotation, [])
