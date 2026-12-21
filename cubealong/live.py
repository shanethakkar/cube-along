"""Side-by-side camera experiment. The second tracker never writes to the move log."""

from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from .calibration import ORDER, patches
from .layers import LayerMotion, SliceMotion
from .model_view import CubeView
from .preview import GripCandidates, PreviewTracker
from .recovery import TurnGate
from .rigid import outlines
from .surface import read, sample
from .teacher import thumbnail
from .tracking import initial_state


def history_indices(times, history, *, latest=False):
    """Use only the most recent crop available at each 30 Hz sample time."""
    offsets = np.arange(history-1, -1, -1)*(1000/30)
    ends = times[-1:] if latest else times
    return np.maximum(0, np.searchsorted(times, ends[:, None]-offsets, side="right")-1)


class AdaptiveCrop:
    """Keep nearby and distant cubes legible to the same temporal models."""

    def __init__(self):
        self.widths = deque(maxlen=15)
        self.center = None
        self.size = 384

    def update_size(self, faces):
        spans = [np.ptp(f.corners, axis=0).max() for f in faces if not f.projected]
        if spans:
            self.widths.append(max(spans))
            self.size = int(np.clip(np.median(self.widths)*2.6, 160, 384))
        return self.size

    def step(self, image, faces):
        self.update_size(faces)
        crop, self.center = thumbnail(image, faces, self.center, size=self.size)
        return crop


def green_edges(image, faces):
    """Recheck yellow or undecided edges when the patch itself is strongly green."""
    result = []
    for face in faces:
        if (face.projected or face.votes is None or
                not any(c in "D?" for c in face.stickers)):
            result.append(face)
            continue
        hue, sat, value = cv2.split(cv2.cvtColor(patches(image, face.corners), cv2.COLOR_BGR2HSV))
        green = ((hue >= 52) & (hue <= 82) & (sat >= 75) & (value >= 72)).mean(axis=1)
        labels = list(face.stickers)
        for i in np.flatnonzero(green >= .78):
            if i == 4 or (face.visibility is not None and face.visibility[i] < .7):
                continue
            if labels[i] == "D" or (labels[i] == "?" and face.votes[i, ORDER.index("F")] >= .2):
                labels[i] = "F"
        result.append(replace(face, stickers="".join(labels)))
    return result


class LiveModels:
    """Load optional Torch dependencies only when the comparison was selected."""

    def __init__(self, turns, activity, device):
        import torch
        from .turns import load_pair
        torch.set_num_threads(2)
        self.device = device
        self.net, self.gate, _, _ = load_pair(turns, activity, device)
        # Initialize kernels before the camera opens.
        self(np.array([0]), np.zeros((1, 64, 64, 3), np.uint8))

    def __call__(self, times, frames):
        from .turns import infer
        prob, motion = infer(self.net, self.gate, frames, self.device,
                             lambda h: history_indices(times, h, latest=True))
        return float(motion[0]), prob[0]


class LiveRecovery(PreviewTracker):
    """A fresh search and short crop history for each accepted scan."""

    def __init__(self, models, scan=None, *, rapid=True):
        self.models = models
        start = initial_state([] if scan is None else None, scan)
        super().__init__(start, rapid)
        self.view = CubeView()
        self.grips = GripCandidates()
        self.motion = LayerMotion(early=True)
        self.slice_motion = SliceMotion()
        self.layer = self.last_outer = None
        self.suppressed = None
        self.frames = deque()
        self.crop = AdaptiveCrop()
        self.changes = self.revisions = 0
        self.last_update = None
        self.cool = False

    def step(self, ms, image, faces, *, detections=()):
        if self.frames and ms-self.frames[-1][0] > 400:
            # No timing evidence across a capture interruption.
            self.frames.clear()
            self.crop = AdaptiveCrop()
            self.search.gate = TurnGate(self.search.rapid)
            self.search.misses = 0
        self.frames.append((ms, self.crop.step(image, faces)))
        # Keep one sample at or before the oldest requested time (300 ms).
        while len(self.frames) > 1 and self.frames[1][0] <= ms-300:
            self.frames.popleft()
        times, frames = zip(*self.frames)
        activity, prob = self.models(np.asarray(times), np.stack(frames))
        before = self.preview.changes
        self.boxes = outlines(detections)
        boxes = self.boxes or [f for f in faces if not f.projected]
        patches = read(boxes, faces, sample(image, boxes), cool=self.cool)
        faces = green_edges(image, faces)
        pose, fits, views, patterns, update = self.observe(ms, faces, activity, prob, self.boxes, patches)
        self.grips.follow(self.view, ms, pose, fits, faces, self.body, self.surface)
        if update is not None:
            self.changes += 1
            self.revisions += int(self.search.revised)
            self.last_update = ms
        changed = before != self.preview.changes
        # A carried roll can locate motion, never confirm a sticker.
        motion_fits = [self.body.fit] if self.body.index is not None else fits
        motion_pose = pose
        if (len(motion_fits) != 1 and self.surface.direct == ms
                and self.surface.last == ms and np.count_nonzero(self.surface.row) >= 10):
            motion_pose, motion_fits = self.surface.pose, [self.surface.fit]
        outer = self.motion.step(ms, image, motion_pose, motion_fits, reset=changed)
        middle = self.slice_motion.step(ms, image, motion_pose, motion_fits, reset=changed)
        if not len(views):
            status = "partial" if patterns else "lost"
        elif len(views) > 1 or self.view.seen != ms:
            status = "partial"
        elif (np.count_nonzero(views[0]) < 10 or activity >= .5 or
              np.any((views[0] != 0) & (views[0] != self.search.anchor)) or
              not np.array_equal(self.search.anchor, self.search.states[0])):
            status = "checking"
        else:
            status = "consistent"
        self.layer = self.preview_motion(ms, status, outer, middle)
        source = self.grips.source if self.view.seen == ms else "held"
        options = 0 if self.grips.angles is None else len(self.grips.angles)
        if source in ("surface", "continued"):
            options = self.surface.options
            if status == "lost" and np.count_nonzero(self.surface.row) >= 3:
                status = "partial"
        return dict(grip_source=source, status=status, updated=update is not None, revised=self.search.revised,
                    changes=self.changes, revisions=self.revisions,
                    mode="combined" if self.search.rapid else "partial",
                    crop=self.crop.size, margin=round(self.margin, 3),
                    grip_options=options,
                    partial_grip=self.view.partial,
                    grip_age_ms=ms-self.view.seen if self.view.seen is not None else None,
                    preview_changes=self.preview.changes, reason=self.preview.reason,
                    age_ms=ms-self.preview.changed_at if self.preview.changed_at is not None else None,
                    tentative=not np.array_equal(self.preview.state, self.search.anchor),
                    stale=self.preview.stale(ms), disputed=self.preview.disputed,
                    layer=(dict(move=self.layer[0], degrees=round(self.layer[1]*90))
                           if self.layer else None))

    def preview_motion(self, ms, status, outer, middle):
        """Show a quick coherent strip immediately. Reject slow drift and regrips."""
        if status == "consistent" and self.motion.active is not None:
            self.suppressed = self.motion.started
        previous, self.last_outer = self.last_outer, None
        if status == "consistent" or self.view.seen is None or ms-self.view.seen > 180:
            return None
        if not outer or len(self.motion.support) < 3:
            return middle
        age = ms-self.motion.started
        same = previous and outer[0] == previous[0]
        if not same and age > 180:
            return middle
        self.last_outer = outer
        # A large one-frame jump is more likely a bad flow match. Require
        # another sample unless motion is already building over several frames.
        sustained = status == "partial" and self.motion.growing >= 4
        early = ((self.suppressed != self.motion.started or sustained)
                 and age <= 150 and (age > 0 or outer[1] < .26))
        return middle or (outer if same or early else None)
