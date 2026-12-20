"""Follow projected cube seams across short detector gaps using current pixels."""

from itertools import product

import cv2
import numpy as np

from .bridge import GridMemory
from .faces import project_grid, read_face
from .geometry import NORMALS
from .pose import CENTER, POINTS, ROTATIONS, SLOTS, camera_matrix, fit_pose
from .refine import FOCAL_SCALE, far_edge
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

    def __init__(self, *, predict=False):
        super().__init__()
        self.last_direct = None
        self.guides = []
        self.predict = predict
        self.positions = None
        self.previous = None

    def start(self, ms, gray, faces, camera):
        pose = fit_pose(faces, gray.shape, camera[0, 0])
        if pose is None or len(pose.faces) < 2:
            return False
        fits = center_fits(pose)
        if len(fits) != 1:
            return False
        # The centers are fixed, so the inferred mapping is valid for
        # scrambled cubes too. Never carry the variable sticker colors.
        self.basis = ROTATIONS[fits[0]]
        self.observed = {face.stickers[4] for face in pose.faces}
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

    def recover(self, ms, gray, camera, faces, image, palette):
        """Use a short pose forecast to orient a single freshly detected face."""
        if (self.previous is None or self.last_direct is None or len(faces) != 1
                or not 0 < ms-self.seen <= 140 or ms-self.last_direct > 450
                or gray.shape != self.gray.shape):
            return False
        face = faces[0]
        name = face.stickers[4]
        if name == "?" or face.stickers.count("?") > 4 or face.confidence < .7:
            return False
        index = self.names.index(name)
        if not self.visible()[index]:
            return False
        stamp, old_rotation, old_t = self.previous
        # Work in fixed-center coordinates even when the detector switched
        # its primary face. Limit extrapolation to one frame of prior motion.
        fraction = min(1., (ms-self.seen)/(self.seen-stamp))
        delta = cv2.Rodrigues(self.rotation @ self.basis.T @ old_rotation.T)[0]
        if np.linalg.norm(delta) > .3:
            return False
        guess = cv2.Rodrigues(delta*fraction)[0] @ self.rotation
        offset = self.translation + fraction*(self.translation-old_t)
        if offset[2] < 3:
            return False
        template = CORNERS[index]
        predicted = project(template, guess, offset, camera)
        options = np.stack([np.roll(face.corners, i, 0) for i in range(4)])
        errors = np.linalg.norm(options-predicted, axis=2).max(axis=1)
        width = np.sqrt(cv2.contourArea(face.corners))
        if errors.min() > .36*width:
            return False
        xy = options[errors.argmin()].astype(float)
        # Anchor depth to the measured scale. Use in-plane roll to
        # update the forecast without letting a noisy square flip its tilt.
        a, b = predicted-predicted.mean(0), xy-xy.mean(0)
        u, _, v = np.linalg.svd(b.T @ a)
        roll = u @ v
        scale = np.sum((a @ roll.T)*b)/np.sum(a*a)
        if (not .87 < scale < 1.15 or np.linalg.det(roll) < 0
                or np.linalg.norm(scale*a @ roll.T-b, axis=1).max() > .085*width):
            return False
        rot = guess.copy()
        rot[:2] = roll @ rot[:2]
        center = template.mean(0)
        xyz = guess @ center + offset
        ray = np.linalg.solve(camera, np.r_[project_grid(xy, [(1.5, 1.5)])[0], 1.])
        t = ray*xyz[2]/scale-rot @ center
        if t[2] < 3 or np.trace(rot @ self.rotation.T) < 2.86:
            return False
        # Bound the unobserved side against the motion forecast. A single
        # near-frontal square often allows two very different depths.
        forecast = project(CORNERS, guess, offset, camera)
        shift = (xy-predicted).mean(axis=0)
        # The primary plane can flip in depth. Require a matching center
        # and a physical boundary on a second side before accepting it.
        for i in np.flatnonzero((NORMAL @ rot.T) @ -t > 1.5):
            if i == index or self.names[i] not in self.observed:
                continue
            side = project(CORNERS[i], rot, t, camera)
            if np.linalg.norm(side-forecast[i]-shift, axis=1).max() > .14*width:
                continue
            if np.any(side < 0) or np.any(side >= image.shape[1::-1]):
                continue
            shared = np.linalg.norm(side[:, None]-xy, axis=2).min(axis=1)
            edge = int((shared+np.roll(shared, -1)).argmin())
            if not far_edge(image, np.roll(side, -edge, axis=0)):
                continue
            measured = read_face(image, side, palette=palette)
            if measured and measured.stickers[4] == self.names[i] and measured.stickers.count("?") <= 4:
                self.recovered_side = self.names[i]
                self.rotation, self.translation, self.gray, self.seen = rot, t, gray, ms
                return True
        return False

    def step(self, ms, image, faces, palette):
        if self.predict and self.last_direct is not None:
            pose = (self.seen, self.rotation @ self.basis.T, self.translation.copy())
        else:
            pose = None
        self.recovered_side = None
        result = self._step(ms, image, faces, palette)
        self.positions = self.previous = None
        if self.predict and self.last_direct is not None:
            # Project every sticker, including hidden slots. These coordinates
            # are for alignment only and never substitute for a pixel reading.
            camera = camera_matrix(image.shape, FOCAL_SCALE*max(image.shape[:2]))
            self.positions = project(np.array(POINTS), self.rotation @ self.basis.T, self.translation, camera)
            if pose and 0 < ms-pose[0] <= 140:
                self.previous = pose
        return result

    def _step(self, ms, image, faces, palette):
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
            # Preserve a working planar transfer. A lone square has much
            # less depth information than the last full two-plane fit.
            carried = super().step(ms, image, faces, palette)
            if (not self.predict or len(carried) > len(faces)
                    or not self.recover(ms, gray, camera, faces, image, palette)):
                self.last_direct = None
                return carried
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
            if self.recovered_side and name != self.recovered_side:
                continue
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
