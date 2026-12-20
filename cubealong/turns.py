"""Offline quarter-turn classification and camera-only event proposals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .activity import load_model, samples, windows
from .perception import block
from .recovery import QUARTERS, TurnGate
from .teacher import DEV, FRESH, TEST, TRAIN
from .tracking import PERMUTATIONS

HISTORY = 10


def identities(states):
    matches = (states[:-1, PERMUTATIONS[QUARTERS]] == states[1:, None, :]).all(axis=2)
    if not np.all(matches.sum(1) == 1):
        raise ValueError("Expected one logged quarter turn per transition")
    return matches.argmax(1)


class TurnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(block(HISTORY*3, 32), block(32, 48), block(48, 80),
                                    block(80, 96), nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                    nn.Dropout(.25), nn.Linear(384, 12))

    def forward(self, frames):
        x = frames.permute(0, 1, 4, 2, 3).float()/127.5-1
        return self.layers(torch.cat([x[:, -1:], x[:, 1:]-x[:, :-1]], 1).flatten(1, 2))


def train(root, path, device, epochs):
    if path.exists() or epochs < 1:
        raise ValueError("Choose a new output and positive epoch count")
    torch.manual_seed(312)
    images, indices, _, videos = samples(root, TRAIN, HISTORY, device)
    targets = []
    counts = np.zeros(12, int)
    for key in TRAIN:
        with np.load(root/key/"sequence.npz") as data:
            events, times = data["events"], data["times"]
            labels = identities(data["states"])
            inside = (events >= times[0]) & (events <= times[-1])
            counts += np.bincount(labels[inside], minlength=12)
            # Teach the most recent transition for four samples after the sensor fires.
            last = np.searchsorted(events, times, side="right")-1
            valid = (last >= 0) & inside[last] & (times-events[last] < 400/3)
            targets.append(np.where(valid, labels[last], -1))
    y = torch.as_tensor(np.concatenate(targets), device=device)
    selected = torch.where(y >= 0)[0]
    net = TurnNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        total = 0.
        for batch in selected[torch.randperm(len(selected), device=device)].split(64):
            x = images[indices[batch]].float()
            gain = torch.empty((len(x), 1, 1, 1, 3), device=device).uniform_(.85, 1.15)
            logits = net((x*gain).clamp(0, 255))
            joint = logits.view(-1, 6, 2)
            loss = (F.cross_entropy(logits, y[batch]) +
                    .5*F.cross_entropy(joint.logsumexp(2), y[batch]//2) +
                    .5*F.cross_entropy(joint.logsumexp(1), y[batch]%2))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        schedule.step()
        print(epoch+1, round(total/len(selected), 4), flush=True)
    with path.open("xb") as stream:
        torch.save(dict(model=net.state_dict(), videos=videos, counts=counts.tolist()), stream)


def triggers(times, activity):
    """Fire on two consecutive positive frames, re-arm after a quiet interval."""
    gate = TurnGate()
    for i, (ms, prob) in enumerate(zip(times, activity, strict=True)):
        strong, _ = gate.step(ms, prob, -np.inf)
        if strong:
            yield i


def match_events(times, proposed, events, tolerance=133.34):
    """One-to-one matches, independent of predicted identity."""
    cursor = 0
    for i in proposed:
        while cursor < len(events) and events[cursor] < times[i]-tolerance:
            cursor += 1
        if cursor < len(events) and events[cursor] <= times[i]+tolerance:
            yield i, cursor
            cursor += 1


def correct(prob, labels):
    joint = prob.reshape(-1, 6, 2)
    return np.array([len(labels), (joint.sum(2).argmax(1) == labels//2).sum(),
                     (joint.sum(1).argmax(1) == labels%2).sum(), (prob.argmax(1) == labels).sum()])


def load_pair(path, activity, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = TurnNet()
    net.load_state_dict(checkpoint["model"])
    net.to(device).eval()
    gate, training = load_model(activity, device)
    return net, gate, training.union(checkpoint["videos"]), checkpoint["counts"]


@torch.inference_mode()
def infer(net, gate, frames, device, history):
    images = torch.as_tensor(frames, device=device)
    turns = torch.as_tensor(history(HISTORY), device=device)
    timing = torch.as_tensor(history(gate.history), device=device)
    prob = torch.cat([net(images[b]).softmax(1) for b in turns.split(96)]).cpu().numpy()
    motion = torch.cat([gate(images[b]).sigmoid() for b in timing.split(96)]).cpu().numpy()
    return prob, motion


def predictions(root, keys, path, activity, device):
    net, gate, training, counts = load_pair(path, activity, device)
    evaluated = set()
    for key in keys:
        with np.load(root/key/"sequence.npz") as data:
            digest = str(data["sha256"])
            images = data["images"]
        if digest in training or digest in evaluated:
            raise ValueError("Evaluation overlaps training or another evaluation video")
        evaluated.add(digest)
        prob, motion = infer(net, gate, images, device, lambda h: windows(len(images), h))
        yield key, digest, prob, motion, counts


def score(root, keys, path, activity, device):
    totals = []
    for key, _, prob, motion, counts in predictions(root, keys, path, activity, device):
        with np.load(root/key/"sequence.npz") as data:
            times = data["times"]
            proposed = list(triggers(times, motion))
            events = data["events"]
            inside = (events >= times[0]) & (events <= times[-1])
            events, labels = events[inside], identities(data["states"])[inside]
        # Conditional diagnostic only. Do not use these indices to generate proposals.
        at = np.minimum(np.searchsorted(times, events)+1, len(times)-1)
        prior = np.tile(counts, (len(labels), 1))
        pairs = np.array(list(match_events(times, proposed, events)), int).reshape(-1, 2)
        stats = np.r_[correct(prior, labels), correct(prob[at], labels), len(proposed),
                      correct(prob[pairs[:, 0]], labels[pairs[:, 1]])]
        totals.append(stats)
        print(key, stats.tolist())
    print("baseline / supplied timing / proposals / matched timing")
    print("each group counts total, layer, direction, exact")
    print(np.sum(totals, axis=0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--score", choices=("dev", "test", "fresh"))
    parser.add_argument("--activity", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.score:
        if not args.activity:
            parser.error("Provide --activity for camera timing")
        split = dict(dev=DEV, test=TEST, fresh=FRESH)
        score(args.root, split[args.score], args.path, args.activity, args.device)
    else:
        train(args.root, args.path, args.device, args.epochs)
