"""Learn recent turn activity from a causal camera window, independent of move identity."""

import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibration import ORDER
from .perception import block, sample_colors
from .settled import observation
from .teacher import DEV, TEST, TRAIN, thumbnail
from .vision import FACES


def targets(times, events):
    """A positive sample has a logged transition within the preceding 133 ms."""
    return (np.searchsorted(events, times, side="right") >
            np.searchsorted(events, times-400/3, side="right"))


def windows(length, history):
    """Pad each recording with its own first image. Never cross a session boundary."""
    return np.maximum(np.arange(length)[:, None]-np.arange(history-1, -1, -1), 0)


class Activity(nn.Module):
    def __init__(self, history):
        super().__init__()
        self.history = history
        self.features = nn.Sequential(block(3*history, 24), block(24, 40), block(40, 64),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))

    def forward(self, images):
        x = images.permute(0, 1, 4, 2, 3).float()/127.5-1
        channels = torch.cat((x[:, -1:], x[:, 1:]-x[:, :-1]), dim=1)
        return self.features(channels.flatten(1, 2)).flatten()


class RecentTurn:
    """Offline replay only. Recent activity can withhold a weak center, never assign a move."""

    def __init__(self, path, device):
        self.net, self.videos = load_model(path, device)
        self.device = device
        self.frames = deque(maxlen=self.net.history)
        self.center = None
        self.last = []

    @torch.inference_mode()
    def step(self, image, faces, prob):
        thumb, self.center = thumbnail(image, faces, self.center)
        self.frames.append(thumb)
        sequence = [self.frames[0]]*(self.net.history-len(self.frames))+list(self.frames)
        score = float(self.net(torch.as_tensor(np.stack(sequence)[None], device=self.device)).sigmoid()[0])
        faces, self.last = centers(faces, prob, image.shape, score, self.last)
        return faces, score


def centers(faces, prob, shape, activity, last):
    """Fill at most one missing center, with two quiet, consistent observations."""
    if (activity > .25 or len(faces) < 2 or any(f.projected for f in faces)
            or sum(f.stickers[4] == "?" for f in faces) != 1):
        return faces, []
    i = next(i for i, f in enumerate(faces) if f.stickers[4] == "?")
    face = faces[i]
    if (face.votes is None or face.stickers.count("?") > 5
            or (face.visibility is not None and face.visibility[4] < .65)):
        return faces, []
    sites = np.mgrid[-2:3, -2:3].reshape(2, -1).T*.125+1.5
    xy = face.project(sites).reshape(1, -1, 2)
    scores = sample_colors(prob, shape, xy)[0].mean(0)
    name = FACES[scores.argmax()]
    if not name or scores.max() < .93 or name == "U":
        return faces, []
    index = ORDER.index(name)
    if face.votes[4].max() > .2 and face.votes[4].argmax() != index:
        return faces, []
    middle = xy.mean((0, 1))
    radius = np.linalg.norm(face.corners-middle, axis=1).mean()
    seen = [(name, middle)]
    if not any(n == name and np.linalg.norm(p-middle) < .35*radius for n, p in last):
        return faces, seen
    votes = face.votes.copy()
    votes[4] = 0
    votes[4, index] = .65
    candidate = list(faces)
    candidate[i] = replace(face, stickers=face.stickers[:4]+name+face.stickers[5:], votes=votes)
    sample, _, fits = observation(candidate)
    if len(fits) != 1 or sample["visible"] < 10:
        return faces, []
    return candidate, seen


def samples(root, keys, history, device):
    images, indices, labels, videos = [], [], [], []
    count = 0
    for key in keys:
        report = json.loads((root/key/"report.json").read_text())
        with np.load(root/key/"sequence.npz") as data:
            digest = str(data["sha256"])
            if (digest in videos or digest != report["sha256"] or not report["capture"].startswith(key)
                    or (key in TRAIN) != (report["role"] == "train")):
                raise ValueError("Incorrect or duplicate recording")
            videos.append(digest)
            frames = data["images"]
            indices.append(count+windows(len(frames), history))
            count += len(frames)
            images.append(frames)
            labels.append(targets(data["times"], data["events"]))
    tensors = [torch.as_tensor(np.concatenate(x), device=device) for x in (images, indices, labels)]
    return *tensors, videos


def train(root, output, device, history, epochs):
    if epochs < 1:
        raise ValueError("Use at least one epoch")
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(1221)
    images, indices, labels, videos = samples(root, TRAIN, history, device)
    net = Activity(history).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    print(history, "frames", len(indices), "positive", labels.sum().item(), flush=True)
    for epoch in range(epochs):
        total = 0.
        for batch in torch.randperm(len(indices), device=device).split(96):
            x = images[indices[batch]].float()
            gain = torch.empty((len(x), 1, 1, 1, 3), device=device).uniform_(.8, 1.2)
            x = (x*gain).clamp(0, 255)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(x), labels[batch].float())
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
        schedule.step()
        print(epoch+1, round(total/len(indices), 4), flush=True)
    with output.open("xb") as stream:
        torch.save(dict(model=net.state_dict(), history=history, videos=videos), stream)


def load_model(path, device):
    data = torch.load(path, weights_only=True, map_location="cpu")
    net = Activity(data["history"])
    net.load_state_dict(data["model"])
    return net.to(device).eval(), set(data["videos"])


@torch.inference_mode()
def score(root, keys, path, device):
    net, training = load_model(path, device)
    results = []
    for key in keys:
        images, indices, labels, videos = samples(root, [key], net.history, device)
        if training.intersection(videos):
            raise ValueError("Evaluation overlaps training")
        prob = torch.cat([net(images[chunk]).sigmoid() for chunk in indices.split(96)])
        results.append((prob.cpu().numpy(), labels.cpu().numpy()))
        print(key, metrics(*results[-1]))
    print("pooled", metrics(*(np.concatenate(a) for a in zip(*results))))


def metrics(prob, labels):
    positive = prob >= .5
    correct = int((positive & labels).sum())
    return dict(frames=len(labels), positive=int(labels.sum()), predicted=int(positive.sum()),
                correct=correct, precision=round(correct/max(1, int(positive.sum())), 4),
                recall=round(correct/max(1, int(labels.sum())), 4),
                f1=round(2*correct/max(1, int(positive.sum()+labels.sum())), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--score", choices=("dev", "test"))
    parser.add_argument("--history", type=int, choices=(1, 8), default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.score:
        score(args.root, DEV if args.score == "dev" else TEST, args.path, args.device)
    else:
        train(args.root, args.path, args.device, args.history, args.epochs)
