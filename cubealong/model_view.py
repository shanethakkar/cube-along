"""Render the confirmed cube in the player's frame. This view never votes on moves."""

from itertools import product

import cv2
import numpy as np
from PIL import Image

from .calibration import NAMES
from .geometry import COLORS, NORMALS, SLICES, SOLVED, moved
from .pose import ROTATIONS
from .vision import FACES

# OpenCV axes are image-right, down and away from the camera. The person
# faces the camera. Both view bases are proper rotations, not reflections.
PLAYER = np.diag([-1., -1., 1.])
CAMERA = np.diag([1., -1., -1.])
# A slightly raised, rightward viewpoint exposes the top and right edges.
# Keep this display offset out of the grip and move calculations.
PRESENTATION = (cv2.Rodrigues(np.deg2rad([30., 0., 0.]))[0]
                @ cv2.Rodrigues(np.deg2rad([0., -15., 0.]))[0])
LABELS = dict(U="Top", D="Bottom", L="Left", R="Right", F="Front", B="Back")
DIRECTIONS = {"": "clockwise", "'": "counterclockwise", "2": "half turn"}
PANEL = "#141E30"


def nearest_grip(rotation, previous=None):
    """Snap to the nearest of 24 legal grips, with hysteresis near diagonal views."""
    scores = (ROTATIONS * (PLAYER @ rotation)).sum(axis=(1, 2))
    best = int(scores.argmax())
    if previous is not None and scores[best]-scores[previous] < .15:
        return previous
    if scores[best]-np.partition(scores, -2)[-2] < .06:
        return None
    return best


def relative_face(face, grip):
    axis = ROTATIONS[grip] @ NORMALS[face]
    return next(f for f, n in NORMALS.items() if tuple(axis) == n)


def describe(move, grip):
    color = NAMES[move[0]]
    direction = DIRECTIONS[move[1:]]
    if grip is None:
        return "?", f"{color.capitalize()} center · {direction}"
    face = relative_face(move[0], grip)
    return face+move[1:], f"{LABELS[face]} ({color}) · {direction}"


def change_hint(face):
    return f"Keep {NAMES[face]} visible. Tilt to show another center before turning again."


def layout_hint(sample):
    if sample.get("reveal"):
        first, second = sample["reveal"]
        return f"Tilt to show {NAMES[second]} beside {NAMES[first]} to check this layout."
    return "Show two centers to check this layout. No move added."


def surfaces():
    """Build plastic faces and rounded sticker insets on the 26 visible cubies."""
    for center in product((-1, 0, 1), repeat=3):
        if center == (0, 0, 0):
            continue
        for normal in NORMALS.values():
            n = np.array(normal)
            a, b = np.eye(3)[n == 0]
            point = center + .5*n
            outer = np.dot(center, n) == 1
            for radius, bevel, offset in ((.497, .035, -.006), (.448, .085, 0.)):
                if offset == 0 and not outer:
                    continue
                arc = []
                for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                    for u, v in ((radius, radius-bevel), (radius-bevel, radius)):
                        if x*y < 0:
                            u, v = v, u
                        arc.append(point+offset*n+x*u*a+y*v*b)
                yield center, n, arc, tuple(point) if offset == 0 else None


_CENTERS, _NORMALS, _PATCHES, _KEYS = zip(*surfaces())
CENTERS = np.array(_CENTERS)
PATCHES = np.array(_PATCHES)
NORMALS_3D = np.array(_NORMALS, dtype=float)


def render(state, basis, move=None, progress=0., size=340):
    """Orthographic 3D projection, with a physically rotating layer."""
    points = PATCHES.copy()
    normals = NORMALS_3D.copy()
    if move:
        axis = np.array(NORMALS[SLICES.get(move[0], move[0])])
        angle = {"": -90, "'": 90, "2": -180}[move[1:]]
        layer = CENTERS @ axis == (0 if move[0] in SLICES else 1)
        turn = cv2.Rodrigues(axis*np.deg2rad(angle*progress))[0]
        points[layer] = points[layer] @ turn.T
        normals[layer] = normals[layer] @ turn.T
    camera = points @ basis.T
    facing = normals @ basis[2]
    depth = camera[:, :, 2].mean(axis=1)
    scale = size*2
    xy = np.rint(scale*(.5+camera[:, :, :2]*[.187, -.187])).astype(np.int32)
    # Fill the supersampled RGB buffer in one native drawing operation.
    canvas = np.empty((scale, scale, 3), np.uint8)
    cv2.rectangle(canvas, (0, 0), (scale-1, scale-1), (20, 30, 48), cv2.FILLED)
    for i in np.argsort(depth):
        if facing[i] <= .001:
            continue
        key = _KEYS[i]
        if key is None:
            color = (5, 10, 19)
        else:
            shade = .83+.17*facing[i]
            color = tuple(round(float(c*shade)) for c in COLORS[state[key]])
        cv2.fillConvexPoly(canvas, xy[i], color, lineType=cv2.LINE_AA)
    return Image.fromarray(cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA))


class CubeView:
    """Keep confirmed state, pose smoothing and display-only turn animation separate."""

    def __init__(self, state=SOLVED):
        self.state = state
        self.preview = None
        self.layer = None
        self.rotation = self.grip = self.seen = None
        self.partial = False
        self.outlines = {}
        self.roll_target = self.jump = None
        self.history = []
        self.animation = []

    def _read_grip(self, ms, pose, fits):
        if pose is None or not len(fits) or np.count_nonzero(pose.colors) < 5:
            return None, False
        direct = len(fits) == 1 and not any(f.projected for f in pose.faces)
        candidates = pose.rotation @ ROTATIONS[fits].transpose(0, 2, 1)
        if self.seen is None or ms-self.seen > 180:
            # One center alone cannot recover the roll after a gap.
            return (candidates[0], False) if direct else (None, False)

        # A misread center can flip a two-face fit by 180 degrees in one
        # frame. Allow a larger step with direct evidence (~55 vs ~32
        # degrees), but wait for reacquisition on abrupt changes.
        cosines = ((self.rotation*candidates).sum(axis=(1, 2))-1)/2
        near = np.flatnonzero(cosines > (.57 if direct else .85))
        if len(near) != 1:
            return None, False
        return candidates[near[0]], not direct

    def _partial_roll(self, outlines):
        """A single plane can flip tilt solutions. Its edges still measure roll."""
        common = outlines.keys() & self.outlines.keys()
        if not common or self.roll_target is None:
            return None
        key = max(common, key=lambda k: np.linalg.norm(outlines[k]))
        before, after = self.outlines[key], outlines[key]
        # Corner numbering can cycle as a face rotates in the image.
        aligned = max((np.roll(after, i, axis=0) for i in range(4)),
                      key=lambda points: (before*points).sum())
        cross = (before[:, 0]*aligned[:, 1]-before[:, 1]*aligned[:, 0]).sum()
        roll = np.arctan2(cross, (before*aligned).sum())
        if abs(roll) > .55:
            return None
        if abs(roll) > .055:
            self.roll_target = cv2.Rodrigues(np.array([0., 0., roll]))[0] @ self.roll_target
            self.outlines = outlines
        return self.roll_target

    def follow_edges(self, ms, faces):
        """Bridge a brief drop in readable stickers on a previously located plane."""
        outlines = {}
        for face in faces:
            center = face.stickers[4]
            if face.projected or center == "?" or face.stickers.count(center) < 3:
                continue
            key = FACES.index(center)
            if key not in self.outlines:
                continue
            edges = face.corners-face.corners.mean(axis=0)
            if .8 < np.linalg.norm(edges)/np.linalg.norm(self.outlines[key]) < 1.25:
                outlines[key] = edges
        rotation = self._partial_roll(outlines)
        if rotation is None:
            return False
        self.partial = True
        self.update(ms, rotation, [])
        return True

    def follow(self, ms, pose, fits, moves, *, continued=None, tracks=None):
        """Carry the display through a partial view without changing the move search."""
        rotation, self.partial = self._read_grip(ms, pose, fits)
        if continued is not None:
            rotation, self.partial = continued, True
        if tracks is not None and self.seen is not None and ms-self.seen <= 250:
            # Two measured planes still supply tilt when a center is hidden.
            # With just one matched outline keep the old tilt and follow roll.
            planes = tracks.partial
            if planes is not None and np.trace(planes @ self.rotation.T) > 2.8:
                self.partial = True
                self.outlines = tracks.outlines
                self.roll_target = self.rotation if np.trace(planes @ self.rotation.T) > 2.99 else planes
                self.update(ms, self.roll_target, moves, damp_noise=True)
                return
            if rotation is None and tracks.outlines and len(fits) != 1:
                self.partial = True
                self.update(ms, self._partial_roll(tracks.outlines), moves, damp_noise=True)
                return
        if rotation is not None:
            outlines = {pose.colors[slots[4]]: f.corners-f.corners.mean(axis=0)
                        for f, slots in zip(pose.faces, pose.cells)
                        if pose.colors[slots[4]] and not f.projected}
            if self.partial:
                recent = self.seen is not None and ms-self.seen <= 250
                # When the detector drops out completely, the seam tracker
                # can still measure tilt across two planes. Require both
                # centers, a unique nearby grip and a recent display.
                rigid = len(fits) == 1 and len(pose.faces) >= 2 and all(f.projected for f in pose.faces)
                if rigid and recent:
                    self.roll_target, self.outlines = rotation, {}
                else:
                    rotation = self._partial_roll(outlines) if recent else None
            elif self.rotation is not None and np.trace(rotation @ self.rotation.T) < 2.73:
                # A change over 30 degrees needs a second nearby observation,
                # including when a new face reappears after a gap.
                last = self.jump
                self.jump = ms, rotation
                if last is None or ms-last[0] > 220 or np.trace(rotation @ last[1].T) < 2.88:
                    rotation = None
            else:
                self.jump = None
        self.update(ms, rotation, moves, damp_noise=tracks is not None)
        if rotation is not None and not self.partial:
            self.outlines = outlines
            self.roll_target = self.rotation

    def update(self, ms, rotation, moves, *, damp_noise=False):
        if rotation is not None:
            if self.seen is None or ms-self.seen > 350:
                self.rotation = rotation
                self.grip = None
            else:
                delta = cv2.Rodrigues(rotation @ self.rotation.T)[0]
                # Smooth on the rotation group. Follow a deliberate regrip
                # faster than a few degrees of detector noise during a hold.
                angle = np.linalg.norm(delta)
                tolerance = .07 if damp_noise else .045
                if angle > tolerance:
                    speed = np.clip((angle-tolerance)/(.275-tolerance), 0, 1)
                    if damp_noise:
                        speed *= speed
                    dt = np.clip(ms-self.seen, 10, 85)
                    gain = 1 - np.exp(-dt/(240-195*speed))
                    self.rotation = cv2.Rodrigues(gain*delta)[0] @ self.rotation
            self.grip = nearest_grip(self.rotation, self.grip)
            self.seen = ms
        added = moves[len(self.history):]
        if added:
            self.animation.clear()
            start = ms
            if len(added) == 1 and self.layer and self.layer[0] == added[0]:
                # Invert the animation's smoothstep to finish from the measured angle.
                t = .5 - np.sin(np.arcsin(1-2*self.layer[1])/3)
                start -= round(165*t)
            self.layer = None
            grip = self.grip if self.seen is not None and ms-self.seen <= 350 else None
            # A burst of late confirmations should not leave the display
            # a second behind the hands. Catch up to the last two turns.
            for i, move in enumerate(added):
                self.history.append(describe(move, grip))
                if i >= len(added)-2:
                    self.animation.append((start+165*len(self.animation), self.state, move))
                self.state = moved(self.state, move)

    def picture(self, ms, camera=False):
        if self.rotation is None:
            return None
        basis = (CAMERA if camera else PRESENTATION @ PLAYER) @ self.rotation
        if self.preview is not None:
            return render(self.preview, basis)
        if self.layer is not None:
            return render(self.state, basis, *self.layer)
        for start, state, move in self.animation:
            if ms < start+165:
                t = max(0, (ms-start)/165)
                return render(state, basis, move, t*t*(3-2*t))
        self.animation.clear()
        return render(self.state, basis)

    def centers(self):
        if self.grip is None:
            return {}
        return {relative_face(f, self.grip): f for f in NORMALS}


class ModelPanel:
    """A separate panel keeps reconstructed stickers out of the raw camera preview."""

    def __init__(self, root):
        import tkinter as tk
        self.canvas = tk.Canvas(root, width=356, height=608, bg=PANEL, highlightthickness=0)
        self.canvas.grid(row=0, column=1, padx=(0, 12))
        self.canvas.create_text(178, 27, text="3D CUBE    /    ESTIMATED STATE", fill="#A8B6CA",
                                font=("DejaVu Sans", 11, "bold"))
        self.buttons = []
        for i, name in enumerate(("Your view", "Camera view")):
            button = tk.Button(self.canvas, text=name, command=lambda v=i: self.select(v),
                               borderwidth=0, highlightthickness=0,
                               font=("DejaVu Sans", 11, "bold"), takefocus=False)
            self.canvas.create_window(96+164*i, 71, width=158, height=37, window=button)
            self.buttons.append(button)
        self.image = self.canvas.create_image(178, 269)
        self.note = self.canvas.create_text(178, 454, font=("DejaVu Sans", 13, "bold"))
        self.detail = self.canvas.create_text(178, 500, width=335, fill="#D5DCE7", justify="center",
                                            font=("DejaVu Sans", 11))
        self.canvas.create_line(16, 540, 340, 540, fill="#35415A")
        self.select(0)
        self.reset()

    def select(self, camera):
        self.camera = bool(camera)
        for i, button in enumerate(self.buttons):
            button.configure(bg="#64E4C5" if camera == i else "#26354B",
                             fg="#0B101B" if camera == i else "#F3F6FA")

    def reset(self, waiting=False):
        self.photo = None
        self.canvas.itemconfigure(self.image, image="")
        self.canvas.delete("centers")
        self.canvas.delete("waiting")
        self.canvas.create_text(178, 269, text="Finding your grip" if waiting else "Waiting for the scan",
                                tags="waiting", fill="#A8B6CA", font=("DejaVu Sans", 16, "bold"))
        self.canvas.itemconfigure(self.note, text="Show two centers" if waiting else "Camera and model",
                                  fill="#F3F6FA")
        self.canvas.itemconfigure(self.detail, text="The dots show camera readings. The cube shows the last confirmed sticker layout.")

    def update(self, model, ms, sample):
        from PIL import ImageTk
        picture = model.picture(ms, self.camera)
        if picture is None:
            return
        self.canvas.delete("waiting")
        self.photo = ImageTk.PhotoImage(picture)
        self.canvas.itemconfigure(self.image, image=self.photo)
        current = model.seen == ms
        clear = current and not model.partial and model.layer is None and sample["decision"] == "ready"
        if sample["decision"] == "rescan":
            status = "State unclear · rescan"
        elif model.layer is not None:
            status = "Tentative turn" if current else "Tentative turn · grip held"
        elif not current:
            status = "Holding last grip"
        elif model.preview is not None:
            status = "Likely layout · check"
        elif sample.get("recovered_layout"):
            status = "Layout recovered"
        elif sample.get("changed_face"):
            status = "Possible change"
        elif model.partial:
            status = "Following a partial view"
        elif not clear:
            status = "Checking sticker changes"
        else:
            status = "Tracking your cube"
        self.canvas.itemconfigure(self.note, text=status, fill="#64E4C5" if clear else "#FFC174")
        detail = ("Compare this side with the camera dots." if self.camera else
                  "Turn names follow your grip when each move is detected.")
        if not clear:
            detail = "Last confirmed layout. Show two centers to check for missed turns."
        if sample.get("recovered_layout"):
            detail = "The stickers match. The move order is unclear."
        elif model.preview is not None:
            detail = layout_hint(sample)
        elif model.layer is not None:
            detail = f"Following the {NAMES[model.layer[0][0]]} layer. Waiting for stickers to confirm."
        elif sample.get("changed_face") and sample["decision"] == "uncertain":
            detail = change_hint(sample["changed_face"])
        self.canvas.itemconfigure(self.detail, text=detail)
        self.canvas.delete("centers")
        centers = model.centers()
        if centers:
            for i, key in enumerate("UFR"):
                x = 61+117*i
                rgb = COLORS[centers[key]]
                self.canvas.create_oval(x-8, 558, x+8, 574, fill="#%02x%02x%02x" % rgb,
                                        outline="", tags="centers")
                self.canvas.create_text(x, 590, text="Your "+LABELS[key].lower(), fill="#F3F6FA",
                                        font=("DejaVu Sans", 10), tags="centers")
