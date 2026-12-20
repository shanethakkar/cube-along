"""Train a small color and face detector with optional annotated local crops."""

import argparse
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .annotations import IGNORE, augment, load_annotations
from .perception import Perception
from .synthetic import SIZE, render


class Scenes(Dataset):
    def __init__(self, seed, count, annotations=None):
        self.real = load_annotations(annotations) if annotations else []
        self.seed, self.count = seed, count

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if self.real and i % 3 == 0:
            rng = np.random.default_rng(self.seed+i)
            scene = augment(self.real[rng.integers(len(self.real))], rng)
        else:
            scene = render(self.seed+i)
        quads = np.zeros((3, 4, 2), np.float32)
        quads[:len(scene.faces)] = scene.faces
        return scene.image, scene.labels[::2, ::2], quads


def objective(output, labels, quads, grid):
    colors, geometry = output
    # Background dominates. Keep it as a negative while emphasizing sticker colors.
    weight = colors.new_tensor([.22, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    # A sparse crop may contain no color targets after augmentation.
    color = F.cross_entropy(colors.float(), labels.long(), weight=weight, ignore_index=IGNORE,
                            reduction="sum")
    mass = torch.where(labels == 0, weight[0], (labels != IGNORE).float()).sum()
    color = color/mass.clamp_min(1e-6)
    centers = quads.mean(2)
    valid = quads.abs().sum((2, 3)) > 0
    dist = ((centers[:, :, None]-grid)**2).sum(-1)
    heat = (torch.exp(-dist/32)*valid[..., None]).amax(1)
    confidence = geometry[:, 0].flatten(1).float()
    detection = (F.binary_cross_entropy_with_logits(confidence, heat, reduction="none") *
                 (1+12*heat)).mean()
    # Each of nine positions near a face center votes for the four corners.
    # A square has four equivalent starting corners. Preserve winding.
    near = dist.topk(9, largest=False).indices
    vectors = geometry[:, 1:].flatten(2).transpose(1, 2)
    batch = torch.arange(len(labels), device=labels.device)[:, None, None]
    votes = vectors[batch, near].float().reshape(len(labels), 3, 9, 4, 2)
    target = (quads[:, :, None]-grid[near][..., None, :])/40
    errors = torch.stack([(votes-target.roll(k, dims=3)).abs().mean((3, 4)) for k in range(4)])
    use = valid[..., None] & (dist.gather(2, near) < 80)
    corners = (errors.amin(0)*use).sum()/use.sum().clamp_min(1)
    return torch.stack([color, 2*detection, 3*corners])


def train(path, *, seed, steps, batch, workers, device, annotations=None, initial=None, lr=.003):
    if not 0 < lr < float("inf"):
        raise ValueError("Use a finite positive learning rate")
    if min(steps, batch) < 1 or min(seed, workers) < 0:
        raise ValueError("Use positive batch and steps and a nonnegative seed and worker count")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu for a small smoke test.")
    path.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = Scenes(seed, steps*batch, annotations)
    parent = torch.load(initial, map_location="cpu", weights_only=True) if initial else None
    sources = [] if parent is None else [*parent.get("sources", []), (parent["seed"], parent["scenes"])]
    videos = set(parent.get("videos", [])) if parent else set()
    if annotations:
        videos.update(row["source"] for row in json.loads(annotations.read_text()) if "source" in row)
    cuda = device == "cuda"
    loader = DataLoader(data, batch_size=batch, num_workers=workers, pin_memory=cuda)
    model = Perception().to(device, memory_format=torch.channels_last)
    if parent is not None:
        model.load_state_dict(parent["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    # Avoid a zero-length warmup for short CPU checks.
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps,
                                                    pct_start=.1 if steps >= 20 else .3)
    scaler = torch.amp.GradScaler(device, enabled=cuda)
    axis = torch.arange(0, SIZE, 4, device=device, dtype=torch.float32)
    grid = torch.cartesian_prod(axis, axis).flip(1)
    start = monotonic()
    print("Training", sum(p.numel() for p in model.parameters()), "parameters on", device, flush=True)
    for step, samples in enumerate(loader, 1):
        images, labels, quads = [x.to(device, non_blocking=True) for x in samples]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=cuda):
            output = model(images)
        losses = objective(output, labels, quads, grid)
        scaler.scale(losses.sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        # Time the schedule by batches seen, including an occasional
        # overflow skipped by the mixed-precision scaler during warmup.
        schedule.step()
        if step % 100 == 0 or step in (1, steps):
            print(step, round(monotonic()-start, 1), [round(x, 4) for x in losses.tolist()], flush=True)
        if step % 1000 == 0 or step == steps:
            checkpoint = dict(model=model.state_dict(), seed=seed, scenes=step*batch, sources=sources,
                              videos=sorted(videos))
            torch.save(checkpoint, path/f"{step}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--annotations", type=Path, help="Mix local annotated crops into one third of the samples")
    parser.add_argument("--initial", type=Path, help="Start from a local checkpoint")
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=71000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train(**vars(parser.parse_args()))
