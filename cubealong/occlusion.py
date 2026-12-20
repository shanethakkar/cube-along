"""Optional, local fingertip observations. A hand may be behind the cube."""

from dataclasses import replace

import cv2
import numpy as np

from .faces import CENTERS


def covered_cells(faces, hands):
    """Return likely fingertip overlaps in grid order, without inferring depth."""
    segments = []
    for hand in hands:
        points = np.asarray(hand)
        # Estimate finger thickness from the width of the knuckles.
        radius = max(2, np.linalg.norm(points[5]-points[17])*.13)
        for tip in (4, 8, 12, 16, 20):
            segments.append((points[tip-1], points[tip], radius))
    if not segments:
        return [[] for face in faces]
    a, b, radii = zip(*segments)
    direction = np.subtract(b, a)
    length2 = np.maximum(1, (direction**2).sum(axis=1))
    results = []
    for face in faces:
        delta = face.project(CENTERS)[:, None, :] - a
        t = np.clip((delta*direction).sum(axis=2)/length2, 0, 1)
        distance = np.linalg.norm(delta-t[..., None]*direction, axis=2)
        results.append(np.flatnonzero((distance < radii).any(axis=1)).tolist())
    return results


def mask_whites(faces, covered):
    """Treat white under a fingertip as missing. Never invent a replacement color."""
    result = []
    for face, indices in zip(faces, covered, strict=True):
        cells = list(face.stickers)
        votes = None if face.votes is None else face.votes.copy()
        for index in indices:
            if cells[index] == 'U':
                cells[index] = '?'
                if votes is not None:
                    votes[index] = 0
        result.append(replace(face, stickers=''.join(cells), votes=votes))
    return result


class Fingers:
    def __init__(self, path):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2)
        self.model = vision.HandLandmarker.create_from_options(options)

    def step(self, ms, image, faces):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        output = self.model.detect_for_video(frame, round(ms))
        h, w = image.shape[:2]
        hands = [np.array([(p.x*w, p.y*h) for p in hand]) for hand in output.hand_landmarks]
        return covered_cells(faces, hands)

    def close(self):
        self.model.close()
