"""Optional PyTorch experiment. Predict visible colors and unordered face grids."""

from dataclasses import replace

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibration import ORDER
from .faces import CENTERS
from .vision import FACES


def block(n, out):
    return nn.Sequential(nn.Conv2d(n, out, 3, stride=2, padding=1, bias=False),
                         nn.BatchNorm2d(out), nn.ReLU(),
                         nn.Conv2d(out, out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out), nn.ReLU())


def mix(n, out):
    return nn.Sequential(nn.Conv2d(n, out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out), nn.ReLU())


class Perception(nn.Module):
    """Fully convolutional so the camera can use portrait inputs at test time."""

    def __init__(self):
        super().__init__()
        self.a = block(3, 16)
        self.b = block(16, 32)
        self.c = block(32, 64)
        self.d = block(64, 96)
        self.coarse = mix(96+64, 64)
        self.mid = mix(64+32, 64)
        self.faces = nn.Sequential(mix(64, 64), mix(64, 48), nn.Conv2d(48, 9, 1))
        self.colors = nn.Sequential(mix(64+16, 32), nn.Conv2d(32, 7, 1))

    def forward(self, images):
        def join(coarse, fine):
            return torch.cat([F.interpolate(coarse, size=fine.shape[-2:]), fine], dim=1)
        a = self.a(images.permute(0, 3, 1, 2).float()/127.5-1)
        b = self.b(a)
        c = self.c(b)
        mid = self.mid(join(self.coarse(join(self.d(c), c)), b))
        return self.colors(join(mid, a)), self.faces(mid)


def proposals(output, scale):
    """Group nearby corner votes, aligning cyclic starting corners before averaging."""
    scores = output[0]
    peaks = np.argwhere((scores >= cv2.dilate(scores, np.ones((5, 5), np.uint8))) & (scores >= .55))
    result = []
    for y, x in sorted(peaks, key=lambda p: -scores[tuple(p)])[:6]:
        yy, xx = np.mgrid[max(0, y-1):y+2, max(0, x-1):x+2].reshape(2, -1)
        keep = (yy < scores.shape[0]) & (xx < scores.shape[1])
        yy, xx = yy[keep], xx[keep]
        votes = output[1:, yy, xx].T.reshape(-1, 4, 2)*40 + np.stack([xx, yy], axis=1)[:, None]*4
        choices = np.stack([np.roll(votes, k, axis=1) for k in range(4)])
        reference = output[1:, y, x].reshape(4, 2)*40 + np.array([x, y])*4
        shifts = ((choices-reference)**2).sum((2, 3)).argmin(0)
        aligned = choices[shifts, np.arange(len(votes))]
        corners = np.average(aligned, axis=0, weights=scores[yy, xx]**2)
        corners = np.float32((corners+.5)*scale-.5)
        if cv2.isContourConvex(corners) and cv2.contourArea(corners, oriented=True) > 0:
            result.append((float(scores[y, x]), corners))
    return result


class LearnedReader:
    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = Perception()
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval()
        self.device = device
        self.videos = set(saved.get("videos", []))
        self.ancestors = [range(start, start+size) for start, size in saved.get("sources", [])]
        self.training = range(saved["seed"], saved["seed"]+saved["scenes"])

    @torch.inference_mode()
    def predict(self, image, width=256):
        h, w = image.shape[:2]
        height = max(16, round(h*width/w/16)*16)
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        colors, faces = self.model(torch.from_numpy(resized[None]).to(self.device))
        faces[:, 0].sigmoid_()
        scale = np.array([w/width, h/height])
        grids = proposals(faces[0].cpu().numpy(), scale)
        prob = colors[0].softmax(0).permute(1, 2, 0).cpu().numpy()
        return grids, prob


def sample_colors(prob, shape, xy):
    """Map unscaled image points to the half-resolution color head."""
    scale = np.array(prob.shape[1::-1])/np.array(shape[1::-1])
    points = (np.asarray(xy)+.5)*scale-.25
    return cv2.remap(prob, points.astype(np.float32), None, cv2.INTER_LINEAR)


def supplement(faces, prob, shape):
    """Fill missing noncenter labels on directly measured grids for replay."""
    offsets = np.mgrid[-2:3, -2:3].reshape(2, -1).T*.105
    sites = CENTERS[:, None]+offsets
    out = []
    for face in faces:
        if face.projected or "?" not in face.stickers:
            out.append(face)
            continue
        xy = face.project(sites).reshape(9, -1, 2)
        pixels = sample_colors(prob, shape, xy)
        scores = pixels.mean(1)
        labels = list(face.stickers)
        votes = face.votes.copy() if face.votes is not None else None
        for i, label in enumerate(labels):
            if label != "?" or i == 4 or (face.visibility is not None and face.visibility[i] < .5):
                continue
            color = scores[i].argmax()
            if not color or scores[i, color] < .9:
                continue
            name = FACES[color]
            # Bright yellow can look white. A persistent false white
            # vote produced a wrong recovered layout in a labeled replay.
            if name == "U":
                continue
            if votes is not None:
                index = ORDER.index(name)
                if votes[i].max() >= .4 and votes[i].argmax() != index:
                    continue
                votes[i] = 0
                votes[i, index] = .6
            labels[i] = name
        out.append(replace(face, stickers="".join(labels), votes=votes))
    return out


def neighbor(image, faces, grids, prob, palette):
    """Add one independently detected plane only when color and geometry agree."""
    from .faces import read_face
    from .pose import adjacent, fit_pose
    from .refine import FOCAL_SCALE
    from .settled import center_fits
    from .visibility import screen

    if len(faces) != 1 or faces[0].projected or faces[0].stickers[4] == "?":
        return faces
    candidates = []
    for score, corners in grids:
        if score < .65 or adjacent(faces[0].corners, corners) is None:
            continue
        face = read_face(image, corners, score, palette=palette)
        if face is None:
            continue
        side = screen(image, [face])[0]
        if side.stickers[4] == "?" or side.stickers.count("?") > 4:
            continue
        pose = fit_pose(faces+[side], image.shape, FOCAL_SCALE*max(image.shape[:2]))
        if pose is None or len(center_fits(pose)) != 1:
            continue
        # Check the calibrated labels against the independent color head.
        # Do not assign any new colors from the network itself.
        xy = side.project(CENTERS).reshape(9, 1, 2)
        scores = sample_colors(prob, image.shape, xy)[:, 0]
        agree = [name != "?" and scores[i, FACES.index(name)] > .75
                 for i, name in enumerate(side.stickers)]
        if agree[4] and sum(agree) >= 5:
            candidates.append(side)
    return faces+candidates if len(candidates) == 1 else faces
