"""Use a rigid cube to place sticker samples on weak webcam views."""

import cv2
import numpy as np

from .faces import Face, PRIMARY_AREA, read_face, read_grids
from .geometry import NORMALS, dot
from .pose import CORNERS, POINTS, camera_matrix, fit_pose
from .visibility import screen

POINT_ARRAY = np.array(POINTS)
# The portrait preview is a center crop of the wider webcam view.
FOCAL_SCALE = 1.25
SQUARE_3D = CORNERS.copy()
SQUARE_3D[:, 2] = 0


def _read_fitted(image, corners, palette, face, original):
    """Preserve measured colors and fill blanks supported at both sample locations."""
    old = next((f for f in original if np.array_equal(f.corners, face.corners)), None)
    fitted = read_face(image, corners, face.confidence, palette=palette)
    if old is None:
        # The detector found this outline but the raw grid was too narrow
        # or occluded. Require at least four readable stickers on the refit.
        return fitted if fitted is not None and fitted.stickers.count("?") <= 5 else None
    labels = list(old.stickers)
    votes = old.votes.copy()
    if fitted is not None:
        for i, color in enumerate(fitted.stickers):
            best = int(fitted.votes[i].argmax())
            if labels[i] == "?" and color != "?" and votes[i, best] >= .3:
                labels[i] = color
                votes[i] = fitted.votes[i]
    return Face(old.confidence, corners, "".join(labels), votes)


def refine_grids(image, detections, palette, original):
    """Fit the detector's shared edges even when a face has few clear stickers."""
    if len(detections) < 2 or (len(original) >= 2 and all(f.stickers[4] != "?" for f in original[:2])):
        return original
    raw = [Face(score, np.float32(xy), "?"*9) for score, xy in detections
           if score >= .55 and cv2.isContourConvex(np.float32(xy))]
    raw.sort(key=lambda f: cv2.contourArea(f.corners), reverse=True)
    minimum = PRIMARY_AREA*image.shape[0]*image.shape[1]
    if len(raw) < 2 or cv2.contourArea(raw[0].corners) < minimum:
        return original

    focal = FOCAL_SCALE*max(image.shape[:2])
    pose = fit_pose(raw, image.shape, focal)
    if pose is None or len(pose.faces) < 2:
        return original
    camera = camera_matrix(image.shape, focal)
    refined = []
    for face, slots in zip(pose.faces, pose.cells):
        # Each corner lies half a sticker beyond the outermost center.
        centers = POINT_ARRAY[slots]
        outer = centers[4]+1.5*(centers[[0, 2, 8, 6]]-centers[4])
        xyz = (outer @ pose.rotation.T + pose.translation) @ camera.T
        corners = np.float32(xyz[:, :2]/xyz[:, 2:])
        fitted = _read_fitted(image, corners, palette, face, original)
        if fitted is not None:
            refined.append(fitted)
    if len(refined) < max(len(original), 2) or cv2.contourArea(refined[0].corners) < minimum:
        return original
    a, b = (f.stickers[4] for f in refined[:2])
    if "?" in (a, b) or dot(NORMALS[a], NORMALS[b]) != 0:
        return original
    return refined


def far_edge(image, corners):
    """Check for a boundary where the predicted side ends, even on a solid color."""
    # Sample on both sides of the far edge, away from the rounded corners.
    along = np.linspace(.1, .9, 11)[:, None]
    edge = corners[2] + along*(corners[3]-corners[2])
    across = corners[2:] - corners[[1, 0]]
    offset = .14*(across[0]+along*(across[1]-across[0]))
    inside, outside = np.int32(edge-offset), np.int32(edge+offset)
    if np.any(outside < 0) or np.any(outside >= image.shape[1::-1]):
        return False
    inner = image[inside[:, 1], inside[:, 0]].astype(int)
    contrast = np.abs(inner - image[outside[:, 1], outside[:, 0]])
    return np.median(contrast.max(axis=1)) >= 24


def extend_grid(image, faces, palette):
    """Try both tilts of a single square. Accept only a visible adjacent grid."""
    if len(faces) != 1 or faces[0].projected:
        return faces
    front = faces[0]
    color = front.stickers[4]
    if color == "?" or front.stickers.count("?") > 4:
        return faces
    camera = camera_matrix(image.shape, FOCAL_SCALE*max(image.shape[:2]))
    # IPPE uses a square centered at the origin. Its far corners are
    # three sticker widths behind the four visible corners.
    try:
        count, rotations, translations, errors = cv2.solvePnPGeneric(
            SQUARE_3D, front.corners.astype(float), camera, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return faces
    if not count:
        return faces
    width = np.sqrt(cv2.contourArea(front.corners))
    candidates = []
    for rv, t, error in zip(rotations, translations, errors):
        if not (error[0] < .045*width and t[2, 0] > 2.6):
            continue
        rotation = cv2.Rodrigues(rv)[0]
        xyz = SQUARE_3D @ rotation.T + t.ravel() - 3*rotation[:, 2]
        if not np.all(xyz[:, 2] > 0):
            continue
        far = xyz @ camera.T
        far = np.float32(far[:, :2]/far[:, 2:])
        for i in range(4):
            j = (i+1)%4
            corners = np.float32([front.corners[j], front.corners[i], far[i], far[j]])
            if (cv2.contourArea(corners, oriented=True) < .2*width**2 or np.any(corners < 0)
                    or np.any(corners >= image.shape[1::-1])):
                continue
            if not far_edge(image, corners):
                continue
            side = read_face(image, corners, front.confidence, palette=palette)
            if side is None or side.stickers.count("?") > 3:
                continue
            center = side.stickers[4]
            if center == "?" or dot(NORMALS[color], NORMALS[center]) != 0:
                continue
            if side.votes[4].max() < .75 or side.stickers[6:] == "???":
                continue
            side.projected = True
            candidates.append(side)
    return faces+candidates if len(candidates) == 1 else faces


def cube_grids(ms, image, detections, palette, memory):
    """Prefer detected faces, then recent observations, then a single-plane projection."""
    original = read_grids(image, detections, palette=palette)
    refined = refine_grids(image, detections, palette, original)
    faces = memory.step(ms, image, refined, palette)
    extended = extend_grid(image, faces, palette)
    if any(f.projected and f.visibility is None for f in extended):
        return [f for f in screen(image, extended) if not f.projected or f.stickers[4] != "?"]
    return extended
