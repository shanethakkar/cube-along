"""Follow projected cube seams across short detector gaps using current pixels."""

from itertools import product

import cv2
import numpy as np

from .bridge import GridMemory
from .faces import read_face
from .geometry import NORMALS
from .pose import CENTER, SLOTS, camera_matrix, fit_pose
from .refine import FOCAL_SCALE
from .scan import face_points
from .settled import center_fits
from .visibility import screen
from .vision import FACES

# Coordinates in the local frame of the last good fit. A face's four
# corners and internal seam intersections share one rigid transform.
NORMAL = np.array([NORMALS[f] for f in FACES[1:]])
CELLS = np.array([face_points(f) for f in FACES[1:]])
OUTER = NORMAL[:, None, :]*1.5
CORNERS = OUTER + 1.5*(CELLS[:, [0, 2, 8, 6]]-OUTER)
SEAMS = np.array([p for p in product((-1.5, -.5, .5, 1.5), repeat=3)
                  if max(map(abs, p)) == 1.5])
CENTER_NAMES = {slot: name for slot, name in zip(CENTER, FACES[1:])}


def project(points, rotation, translation, camera):
    xyz = (points @ rotation.T + translation) @ camera.T
    return np.float32(xyz[..., :2]/xyz[..., 2:])


class CubeMemory(GridMemory):
    """Only a fresh two-center detection can establish or renew a 3D anchor."""

    def __init__(self):
        super().__init__()
        self.last_direct = None
        self.guides = []

    def start(self, ms, gray, faces, camera):
        pose = fit_pose(faces, gray.shape, camera[0, 0])
        if pose is None or len(pose.faces) < 2:
            return False
        fits = center_fits(pose)
        if len(fits) != 1:
            return False
        # The centers are fixed, so the inferred mapping is valid for
        # scrambled cubes too. Never carry the variable sticker colors.
        self.names = [CENTER_NAMES[slot] for slot in SLOTS[fits[0], CENTER]]
        self.last_direct = self.seen = ms
        self.gray = gray
        self.rotation, self.translation = pose.rotation, pose.translation
        # A missing third plane can be outlined without promoting it to
        # a detected face or weakening the two direct observations.
        observed = {slots[4] for slots in pose.cells}
        for i in np.flatnonzero(self.visible()):
            if CENTER[i] not in observed:
                grid = project(CORNERS[i], self.rotation, self.translation, camera)
                if cv2.contourArea(grid) > .002 * gray.size:
                    self.guides.append(grid)
        return True

    def visible(self):
        return (NORMAL @ self.rotation.T) @ -self.translation > 1.5

    def follow(self, ms, gray, camera):
        if (self.last_direct is None or ms-self.last_direct > 450
                or not 0 < ms-self.seen <= 140 or gray.shape != self.gray.shape):
            return False
        # Track only intersections on outward-facing planes. Large changes
        # from a sliding layer or finger should fail the rigid fit below.
        visible = self.visible()
        if visible.sum() < 2:
            return False
        points = SEAMS[(SEAMS @ NORMAL[visible].T == 1.5).any(axis=1)]
        old = project(points, self.rotation, self.translation, camera)
        params = dict(winSize=(15, 15), maxLevel=2, minEigThreshold=.0002)
        now, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None, **params)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, now, None, **params)
        good = (ok[:, 0] & valid[:, 0]).astype(bool) & (np.linalg.norm(back-old, axis=1) < 1.5)
        if good.sum() < 8:
            return False
        obj, xy = points[good], now[good].astype(float)
        rv = cv2.Rodrigues(self.rotation)[0]
        t = self.translation.copy().reshape(3, 1)
        try:
            rv, t = cv2.solvePnPRefineLM(obj, xy, camera, None, rv, t)
            prediction = project(obj, cv2.Rodrigues(rv)[0], t.ravel(), camera)
            inliers = np.linalg.norm(prediction-xy, axis=1) < 3
            if inliers.sum() < max(8, .65*len(obj)):
                return False
            # Require depth variation plus support on the silhouette,
            # where a camera-facing plane meets a hidden one.
            kept = obj[inliers]
            outline = (kept @ NORMAL[~visible].T == 1.5).any(axis=1)
            if outline.sum() < 2 or np.linalg.matrix_rank(kept-kept[0]) < 3:
                return False
            rv, t = cv2.solvePnPRefineLM(obj[inliers], xy[inliers], camera, None, rv, t)
        except cv2.error:
            return False
        rotation = cv2.Rodrigues(rv)[0]
        if (not .85 < t[2, 0]/self.translation[2] < 1.15 or t[2, 0] < 3 or
                np.trace(rotation @ self.rotation.T) < 2.7):
            return False
        self.rotation, self.translation = rotation, t.ravel()
        self.seen, self.gray = ms, gray
        return True

    def step(self, ms, image, faces, palette):
        faces = screen(image, faces)
        self.guides = []
        if palette is None or any(f.projected for f in faces):
            self.anchor = self.last_direct = None
            return faces
        camera = camera_matrix(image.shape, FOCAL_SCALE*max(image.shape[:2]))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if len(faces) >= 2 and self.start(ms, gray, faces, camera):
            return super().step(ms, image, faces, palette)
        if not self.follow(ms, gray, camera):
            self.last_direct = None
            return super().step(ms, image, faces, palette)
        corners = project(CORNERS, self.rotation, self.translation, camera)
        grids = [(self.names[i], corners[i]) for i in np.flatnonzero(self.visible())]
        known = {face.stickers[4] for face in faces}
        for face in faces:
            name = face.stickers[4]
            if name == "?":
                continue
            mid = face.corners.mean(axis=0)
            radius = np.linalg.norm(face.corners-mid, axis=1).mean()
            if not any(n == name and np.linalg.norm(c.mean(axis=0)-mid) < .35*radius for n, c in grids):
                self.last_direct = self.anchor = None
                return faces
        self.guides = [c for _, c in grids]
        if len(faces) > 1 or "?" in known:
            return faces
        extra = []
        for name, c in grids:
            if name in known or np.any(c < 0) or np.any(c >= image.shape[1::-1]):
                continue
            reading = read_face(image, c, palette=palette)
            if reading is None:
                continue
            reading = screen(image, [reading])[0]
            if (reading.stickers[4] == name and reading.stickers.count("?") <= 4
                    and reading.votes is not None and reading.votes[4].max() >= .75):
                reading.projected = True
                extra.append(reading)
        if extra:
            extra.sort(key=lambda f: -cv2.contourArea(f.corners))
            return faces+extra
        return super().step(ms, image, faces, palette)
