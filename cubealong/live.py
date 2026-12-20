"""Side-by-side camera experiment. The second tracker never writes to the move log."""

from collections import deque

import numpy as np

from .model_view import CubeView
from .recovery import Recovery, TurnGate, measure
from .teacher import thumbnail
from .tracking import initial_state


def history_indices(times, history, *, latest=False):
    """Use only the most recent crop available at each 30 Hz sample time."""
    offsets = np.arange(history-1, -1, -1)*(1000/30)
    ends = times[-1:] if latest else times
    return np.maximum(0, np.searchsorted(times, ends[:, None]-offsets, side="right")-1)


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


class LiveRecovery:
    """A fresh search and short crop history for each accepted scan."""

    def __init__(self, models, scan=None, *, rapid=True):
        self.models = models
        start = initial_state([] if scan is None else None, scan)
        self.search = Recovery(start, partial=True, rapid=rapid)
        self.view = CubeView()
        self.frames = deque()
        self.center = None
        self.changes = self.revisions = 0
        self.last_update = None

    def step(self, ms, image, faces):
        if self.frames and ms-self.frames[-1][0] > 400:
            # No timing evidence across a capture interruption.
            self.frames.clear()
            self.center = None
            self.search.gate = TurnGate(self.search.rapid)
            self.search.misses = 0
        thumb, self.center = thumbnail(image, faces, self.center)
        self.frames.append((ms, thumb))
        # Keep one sample at or before the oldest requested time (300 ms).
        while len(self.frames) > 1 and self.frames[1][0] <= ms-300:
            self.frames.popleft()
        times, frames = zip(*self.frames)
        activity, prob = self.models(np.asarray(times), np.stack(frames))
        pose, fits, views, patterns = measure(faces)
        self.view.follow(ms, pose, fits, [])
        update = self.search.camera(ms, views, patterns, activity, prob)
        if update is not None:
            self.changes += 1
            self.revisions += int(self.search.revised)
            self.last_update = ms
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
        return dict(status=status, updated=update is not None, revised=self.search.revised,
                    changes=self.changes, revisions=self.revisions,
                    mode="combined" if self.search.rapid else "partial")
