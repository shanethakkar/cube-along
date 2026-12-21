"""Causal evidence for the comparison display. Never confirm a move here."""

from collections import deque

import cv2
import numpy as np

from .calibration import ORDER
from .estimation import neighborhoods
from .grips import extra_centers
from .pose import CENTER, ROTATIONS, SLOTS
from .recovery import Recovery, measure
from .rigid import JointLayouts, RigidTrack
from .surface import SurfaceTrack
from .tracking import ACTIONS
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


def contradicts(views, previous, best, minimum=1):
    """At least one roll fits best. All rolls must rule out the old layout."""
    if not len(views):
        return False
    known = views != 0
    if not np.any(np.all(~known | (views == best), axis=1)):
        return False
    changed = known & (views != previous) & ~(WARM[views] & WARM[previous])
    return bool(np.all(changed.sum(axis=1) >= minimum))


class NearbyLayouts:
    """Recheck short paths from the last supported layout independently of the beam."""

    def __init__(self):
        self.frames = deque(maxlen=8)
        self.anchor = None

    def step(self, ms, views, anchor, displayed):
        if not np.array_equal(anchor, self.anchor):
            self.frames.clear()
            self.anchor = anchor.copy()
            permutations, depths = neighborhoods()
            self.depth = depths[depths <= 2]
            self.layouts = anchor[permutations[:len(self.depth)]]
        if not len(views) or np.count_nonzero(views[0]) < 10:
            return None
        current = views[0]
        if len(views) > 1:
            # A partial view needs a unique matching (roll, layout) even
            # among the anchor and all single turns. Keep it display-only.
            if np.count_nonzero(current) < 12 or not np.all(
                    np.count_nonzero((views != 0) & (views != displayed), axis=1) >= 2):
                return None
            short = self.layouts[:len(ACTIONS)]
            fits = np.all((views[:, None] == 0) | (views[:, None] == short), axis=2)
            rolls = np.nonzero(fits)[0]
            if len(rolls) != 1:
                return None
            current = views[rolls[0]]
        while self.frames and ms-self.frames[0][0] > 240:
            self.frames.popleft()
        self.frames.append((ms, current.copy(), len(views) == 1))
        if len(self.frames) < 3 or not contradicts(views, displayed, current):
            return None
        agree = [(t, row, direct) for t, row, direct in self.frames
                 if not np.any((row != 0) & (current != 0) & (row != current))]
        if len(agree) < 3 or ms-agree[0][0] < 90:
            return None
        samples = np.stack([row for _, row, _ in agree])
        seen = (samples != 0).sum(axis=0) >= 2
        colors = samples.max(axis=0)
        if np.any((samples != 0) & (samples != colors)):
            return None
        changed = seen & (colors != displayed) & ~(WARM[colors] & WARM[displayed])
        if seen.sum() < 12 or changed.sum() < 3:
            return None
        errors = np.count_nonzero(self.layouts[:, seen] != colors[seen], axis=1)
        options = np.flatnonzero(errors == 0)
        if not len(options):
            return None
        first = options[0]
        depth = self.depth[first]
        if depth == 2:
            # Two turns have far more rivals. Require the repeated stickers
            # to be in sight together in a uniquely registered view now.
            direct = [row for _, row, unique in agree if unique]
            if len(views) != 1 or len(direct) < 3:
                return None
            verified = (np.count_nonzero(direct, axis=0) >= 2) & (current != 0)
            if verified.sum() < 14 or np.count_nonzero(verified & (colors != anchor)) < 5:
                return None
            rivals = np.count_nonzero(self.layouts[:, verified] != colors[verified], axis=1)
            if np.count_nonzero(rivals < 2) != 1:
                return None
        if np.count_nonzero((errors < 2) & (self.depth <= depth)) != 1:
            return None
        candidate = self.layouts[first]
        if np.all((current == 0) | (current == candidate)):
            return candidate
        return None


class LayoutPreview:
    """Hold the last displayed layout while a new leader is being checked."""

    def __init__(self, start):
        self.state = start.copy()
        self.leader = None
        self.samples = deque(maxlen=8)
        self.conflicts = deque(maxlen=6)
        self.disputed = False
        self.changes = 0
        self.reason = "start"
        self.changed_at = self.last_fit = None

    def step(self, ms, best, margin, views, update, pooled=None, nearby=None, joint=None,
             anchor=None, *, surface=None, candidate=None):
        if (not np.array_equal(best, self.leader) or
                (self.samples and ms-self.samples[-1][0] > 180)):
            self.leader = best.copy()
            self.since = ms
            self.samples.clear()
        self.samples.append((ms, views.copy()))
        reason = None
        selected = best
        if update is not None:
            reason, selected = "supported", update
        elif candidate is not None:
            reason, selected = "surface", candidate
        elif nearby is not None:
            reason, selected = "nearby", nearby
        elif joint is not None and not (margin >= 4 and np.any(
                np.all((views == 0) | (views == best), axis=1))):
            reason, selected = "joint", joint
        elif (ms-self.since >= 65 and margin >= 2 and not np.array_equal(best, self.state)
              and len(views) and np.any(np.all((views == 0) | (views == best), axis=1))):
            recent = [v for stamp, v in self.samples if ms-stamp <= 180]
            # A single misread sticker may persist across many frames.
            hits = sum(contradicts(v, self.state, best) for v in recent)
            strong = [v for v in recent if contradicts(v, self.state, best, 2)]
            # Leaving a supported state needs a wider view or repeated
            # multi-sticker changes. Correcting a tentative guess is cheaper.
            enough = (not np.array_equal(self.state, anchor) or len(strong) >= 2 or
                      any(np.count_nonzero(v[0]) >= 12 for v in strong))
            if hits >= 2 and margin >= 4 and enough:
                reason = "repeated"
            elif (np.array_equal(best, anchor) and len(views) == 1 and
                  sum(len(v) == 1 and np.count_nonzero(v) >= 10 for v in strong) >= 3):
                # Undo a tentative change when direct readings repeatedly
                # support returning to the last accepted layout.
                reason = "return"
            elif (margin >= 4 and pooled is not None and len(views) == 1 and
                  np.all((views[0] == 0) | (views[0] == best))):
                # Require additional support at a currently undecided cell.
                weak = np.where(views[0] == 0, pooled, 0)
                if contradicts(views, self.state, best) and contradicts(weak[None], self.state, best):
                    reason = "pooled"

        if surface is not None:
            known = surface != 0
            if (reason not in ("supported", "surface") and
                    (known.sum() < 5 or np.any(known & (surface != selected)))):
                reason = None
            if known.sum() >= 5:
                views = surface[None]
        if reason:
            if not np.array_equal(self.state, selected):
                self.changes += 1
                self.state = selected.copy()
                self.changed_at = ms
                self.last_fit = None
                self.conflicts.clear()
                self.disputed = False
            self.reason = reason
        if len(views) and np.count_nonzero(views[0]) >= (5 if surface is not None else 6):
            errors = np.count_nonzero((views != 0) & (views != self.state), axis=1)
            if errors.min() == 0:
                self.last_fit = ms
                self.conflicts.clear()
                self.disputed = False
            elif errors.min() >= 2:
                self.conflicts.append(ms)
                while ms-self.conflicts[0] > 250:
                    self.conflicts.popleft()
                if self.stale(ms) and len(self.conflicts) >= 3 and ms-self.conflicts[0] >= 90:
                    self.disputed = True
        return reason

    def stale(self, ms):
        return self.last_fit is None or ms-self.last_fit > 300


class PreviewTracker:
    """Share the exact layout decision between live capture and offline scoring."""

    def __init__(self, start, rapid=True):
        self.search = Recovery(start, partial=True, rapid=rapid)
        self.stickers = StickerMemory()
        self.preview = LayoutPreview(start)
        self.nearby = NearbyLayouts()
        self.body = RigidTrack()
        self.joint = JointLayouts()
        self.surface = SurfaceTrack(start)

    def observe(self, ms, faces, activity, prob, boxes=(), patches=()):
        pose, fits, views, patterns = measure(faces)
        self.body.step(ms, pose, fits, faces, boxes)
        search = self.search
        update = search.camera(ms, views, patterns, activity, prob)
        best = search.states[0]
        self.margin = float(search.costs[1]) if len(search.costs) > 1 else 0.
        moving = (activity >= .5 or search.last_branch == ms or
                  not np.array_equal(self.preview.leader, best))
        pooled = self.stickers.step(ms, pose, fits, moving)
        nearby = self.nearby.step(ms, views, search.anchor, self.preview.state)
        joint = self.joint.step(ms, self.body, views, self.nearby, self.preview.state, WARM)
        candidate = self.surface.step(ms, patches, search.anchor, self.preview.state)
        # A strip of a uniform side is distinctive during a short exercise.
        # For mixed faces require independent support from the full search.
        pixels = self.surface.row
        if not self.surface.simple:
            if candidate is not None and (not np.array_equal(candidate, best) or self.margin < 3
                                          or np.count_nonzero(pixels) < 10):
                candidate = None
            pixels = None
        elif candidate is not None and self.surface.direct != ms and not self.surface.at_start:
            if np.count_nonzero(pixels) < 10 and not np.array_equal(candidate, best):
                candidate = None
        self.preview.step(ms, best, self.margin, views, update, pooled, nearby, joint,
                          search.anchor, surface=pixels, candidate=candidate)
        return pose, fits, views, patterns, update


class GripCandidates:
    """Carry possible 3D orientations briefly. They never vote on the stickers."""

    def __init__(self):
        self.angles = self.costs = self.last = self.direct = None
        self.pending = None
        self.hints = deque(maxlen=5)

    def second_center(self, ms, pose, fits, faces):
        """Allow a repeated weak second center to guide only the display angle."""
        if len(fits) != 4 or np.count_nonzero(pose.colors) < 5:
            self.hints.clear()
            return None
        hints = extra_centers(pose, faces)
        for face, cells in zip(pose.faces, pose.cells):
            if pose.colors[cells[4]] or face.votes is None or face.projected:
                continue
            if face.visibility is not None and face.visibility[4] < .7:
                continue
            votes = face.votes[4]
            first, second = sorted(votes, reverse=True)[:2]
            color = ORDER[votes.argmax()]
            if (color not in "RL" and first >= .38 and first-second >= .28
                    and face.stickers.count(color) >= 3):
                hints.append((cells[4], FACES.index(color)))
        if not hints:
            return None
        choices = fits
        for cell, color in hints:
            choices = choices[SLOTS[choices, cell] == CENTER[color-1]]
        if len(choices) != 1:
            self.hints.clear()
            return None
        angle = pose.rotation @ ROTATIONS[choices[0]].T
        if self.hints and (angle*self.hints[-1][1]).sum() < 2.85:
            self.hints.clear()
        while self.hints and ms-self.hints[0][0] > 260:
            self.hints.popleft()
        self.hints.append((ms, angle))
        if len(self.hints) >= 3 and ms-self.hints[0][0] >= 65:
            return angle
        return None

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

    def follow_surface(self, view, ms, surface, direct):
        rotation = surface.rotation
        current = surface.pose
        if view.seen is not None and ms-view.seen <= 300:
            delta = cv2.Rodrigues(rotation @ view.rotation.T)[0].ravel()
            # Compare the measured outline of the same plane. A nearly
            # still square can yield wildly different tilt solutions.
            face = current.faces[0]
            center = current.colors[current.cells[0][4]]
            old = view.outlines.get(center)
            if old is not None:
                edges = face.corners-face.corners.mean(axis=0)
                error = min(np.linalg.norm(edges-np.roll(old, i, axis=0)) for i in range(4))
                relative = error/max(1., np.linalg.norm(old))
                delta[:2] *= np.clip(5*relative, .22, 1.)
            if len(current.faces) == 1:
                delta[:2] *= .45
            # Limit large reacquisition steps while the previous view is live.
            delta *= min(1., .65/max(.01, np.linalg.norm(delta)))
            rotation = cv2.Rodrigues(delta)[0] @ view.rotation
        view.partial = not direct
        view.update(ms, rotation, [])
        self.source = "surface" if surface.direct == ms else "continued"
        self.remember(view, current)

    def follow(self, view, ms, pose, fits, faces=(), body=None, surface=None):
        self.source = "partial"
        if surface is not None and surface.last == ms:
            direct = len(fits) == 1
            if surface.direct == ms or (not direct and view.seen is not None and
                                        (surface.rotation*view.rotation).sum() > 2.35):
                self.follow_surface(view, ms, surface, direct)
                return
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
        hint = self.second_center(ms, pose, fits, faces)
        if (body is not None and body.pose is not None and view.rotation is not None
                and ((body.rotation*view.rotation).sum() > 2.1
                     or (ms-view.seen > 300 and 60 <= ms-body.direct <= 350))):
            view.partial = True
            view.update(ms, body.rotation, [])
            self.source = body.source
            self.remember(view, body.pose)
            return
        if hint is not None and view.rotation is not None:
            if ms-view.seen > 300 or (hint*view.rotation).sum() > 2.7:
                view.partial = True
                view.update(ms, hint, [])
                self.source = "center hint"
                self.remember(view, pose)
                return
        if len(fits) == 1:
            self.source = "centers"
            view.follow(ms, pose, fits, [])
            return
        if (inferred is None or view.rotation is None or view.seen is None
                or ms-view.seen > 180 or (inferred*view.rotation).sum() < 2.7):
            if (view.seen is not None and ms-view.seen <= 250 and
                    (len(fits) == 4 or (not len(fits) and (pose is None or not pose.colors[CENTER].any())))):
                if view.follow_edges(ms, faces):
                    self.source = "edges"
                    return
            if (len(fits) == 4 and view.seen is not None and ms-view.seen <= 180
                    and np.count_nonzero(pose.colors) >= 5):
                # The center is still visible. Corner motion can measure roll
                # even when a single plane has two plausible tilts.
                view.follow(ms, pose, fits, [], continued=view.rotation)
            else:
                view.follow(ms, None, (), [])
            return
        # Preserve tilt when a lone square flips between two pose solutions.
        # With a second plane, follow tilt too, but damp weak measurements.
        delta = cv2.Rodrigues(inferred @ view.rotation.T)[0].ravel()
        if len(pose.faces) == 1:
            delta[:2] = 0.
        view.partial = True
        view.update(ms, cv2.Rodrigues(.55*delta)[0] @ view.rotation, [])
        self.remember(view, pose)

    @staticmethod
    def remember(view, pose):
        view.outlines = {pose.colors[slots[4]]: f.corners-f.corners.mean(axis=0)
                         for f, slots in zip(pose.faces, pose.cells) if pose.colors[slots[4]]}
        view.roll_target = view.rotation
