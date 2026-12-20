"""Seeded perspective renders for the optional single-frame perception experiment."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import NORMALS, TURNS, rotation
from .scan import face_points
from .vision import FACES

SIZE = 160
POINTS = [p for face in FACES[1:] for p in face_points(face)]
XYZ = np.array(POINTS)
NORMAL = np.repeat([NORMALS[f] for f in FACES[1:]], 9, axis=0)
RIGHT = np.repeat((XYZ[2::9]-XYZ[::9])/2, 9, axis=0)
DOWN = np.repeat((XYZ[6::9]-XYZ[::9])/2, 9, axis=0)
# BGR alternatives, including brighter stickerless plastic.
PALETTES = np.float32([
    [[39, 32, 211], [20, 114, 252], [25, 228, 250], [77, 168, 22], [213, 88, 13], [236, 236, 236]],
    [[50, 18, 219], [5, 91, 254], [0, 249, 242], [58, 215, 20], [225, 98, 0], [248, 249, 244]],
    [[34, 24, 177], [9, 134, 243], [34, 201, 244], [91, 140, 9], [161, 65, 19], [215, 219, 223]],
])


def permutation(move):
    applies, rotate = rotation(move)
    return np.argsort([POINTS.index(rotate(p) if applies(p) else p) for p in POINTS])


PERMS = np.stack([permutation(m) for m in TURNS])


@dataclass
class Scene:
    image: np.ndarray
    labels: np.ndarray  # visible sticker colors, zero for skin, plastic and background
    faces: np.ndarray  # projected quads of sufficiently visible, intact planes
    move: str
    degrees: float


def project(points, camera, center, distance, focal):
    xyz = points @ camera.T
    return center + focal*xyz[..., :2]/(distance+xyz[..., 2:])


def background(rng):
    image = np.empty((SIZE, SIZE, 3), np.uint8)
    image[:] = rng.integers(15, 220)
    for _ in range(rng.integers(4, 17)):
        p = rng.integers(-60, SIZE, 2)
        color = rng.integers(0, 256, 3)
        if rng.random() < .7:
            color = (color+3*color.mean())/4
        cv2.rectangle(image, tuple(p), tuple(p+rng.integers(6, 155, 2)), color.tolist(), -1)
    # Clothing, pale walls and skin can duplicate sticker colors. Put
    # overlapping curved edges and shadows on negatives as well as positives.
    for _ in range(rng.integers(4, 16)):
        center = tuple(rng.integers(0, SIZE, 2))
        axes = tuple(rng.integers(3, 86, 2))
        color = rng.choice([[60, 36, 23], [15, 12, 10], [150, 160, 190], [220, 220, 227],
                            [37, 33, 76], [97, 82, 55]])*rng.uniform(.42, 1.25)
        cv2.ellipse(image, center, axes, rng.uniform(0, 180), 0, 360, color.tolist(), -1)
    return cv2.GaussianBlur(image, (7, 7), rng.uniform(.25, 2.5))


def texture(rng, size, intensity):
    pattern = rng.normal(0, intensity, (size, size)).astype(np.float32)
    return cv2.resize(pattern, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def draw_cube(rng, image, ids, center, side, move, degrees):
    # Uniform random orientations, with positive camera depth into the image.
    q = rng.normal(size=4)
    x, y, z, w = q/np.linalg.norm(q)
    camera = np.array([[1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                       [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                       [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y]])
    distance = rng.uniform(10, 25)
    focal = distance*side/3
    # Center shifts the image crop. It cannot change the visible sides.
    eye = -distance * camera[2]
    # An outer slice and the rest are two convex blocks. Draw the nearer block last.
    axis = np.array(NORMALS[move])
    layer = XYZ @ axis > .5
    turn = cv2.Rodrigues(-np.deg2rad(degrees)*axis)[0]
    points, normals, right, down = [a.astype(float) for a in (XYZ, NORMAL, RIGHT, DOWN)]
    for a in (points, normals, right, down):
        a[layer] = a[layer] @ turn.T
    visible = normals @ eye > 1.5
    order = np.argsort(layer == (eye @ axis > .5))
    order = order[visible[order]]
    colors = np.repeat(np.arange(1, 7), 9)
    if rng.random() < .75:
        for m in rng.integers(len(PERMS), size=rng.integers(1, 26)):
            colors = colors[PERMS[m]]
    palette = PALETTES[rng.integers(3)] + rng.normal(0, 9, (6, 3))
    # Bright yellow can lose saturation in a cool webcam exposure.
    if rng.random() < .55:
        palette[FACES.index("D")-1] = [rng.uniform(63, 145), 233, 245]
    light = rng.normal(size=3)
    shade = rng.uniform(.62, 1.) + .35 * normals @ (light/np.linalg.norm(light))
    paint = palette[colors-1]*shade[:, None] + rng.normal(0, 5, (54, 1))
    # Bevels, dark seams and a variable inset distinguish stickered and bare plastic.
    stickerless = rng.random() < .55
    inset = rng.uniform(.465, .50) if stickerless else rng.uniform(.405, .47)
    bevel = rng.uniform(.04, .26)
    a = np.array([-1, -1+bevel, 1-bevel, 1, 1, 1-bevel, -1+bevel, -1])
    b = np.roll(a, -2)
    patch = points[:, None] + inset*(right[:, None]*a[:, None]+down[:, None]*b[:, None])
    corners = (right[:, None]*np.array([-1, 1, 1, -1])[:, None] +
               down[:, None]*np.array([-1, -1, 1, 1])[:, None])

    def pixels(p):
        return project(p, camera, center, distance, focal)

    cells = np.int32(np.rint(pixels(points[:, None]+.5*corners)))
    stickers = np.int32(np.rint(pixels(patch)))
    plastic = int(rng.integers(5, 55))
    for i in order:
        seam = (paint[i]*.64).tolist() if stickerless else (plastic,)*3
        cv2.fillConvexPoly(image, cells[i], seam)
        cv2.fillConvexPoly(ids, cells[i], 0)
        cv2.fillConvexPoly(image, stickers[i], paint[i].tolist())
        cv2.fillConvexPoly(ids, stickers[i], int(i)+1)
    centers = np.arange(4, 54, 9)
    quads = np.float32(pixels(points[centers, None]+1.5*corners[centers]))
    intact = visible[centers] & ((degrees == 0) | (np.abs(NORMAL[centers] @ axis) == 1))
    return colors, quads, intact


def render(seed):
    """Create one independent scene. No photographs or user data are read."""
    rng = np.random.default_rng(seed)
    image = background(rng)
    ids = np.zeros((SIZE, SIZE), np.uint8)
    center = rng.uniform(.28, .72, 2)*SIZE
    side = rng.uniform(35, 119)
    move = rng.choice(list(NORMALS))
    degrees = rng.uniform(-75, 75) if rng.random() < .18 else 0.
    empty = rng.random() < .13
    if not empty:
        colors, quads, intact = draw_cube(rng, image, ids, center, side, move, degrees)
    # Finger-shaped occluders enter from either side. Remove their color labels too.
    skin = np.array([110, 149, 201])*rng.uniform(.42, 1.25) + rng.normal(0, 12, 3)
    if rng.random() < .55:
        skin = rng.choice([[174, 155, 171], [108, 99, 132], [92, 130, 168]])*rng.uniform(.55, 1.45)
    # Sometimes several fingers wrap around the cube together. Shared
    # shadows and closely spaced parallel edges are challenging negatives.
    if rng.random() < .65:
        for sign in (-1, 1):
            slope = rng.uniform(-.65, .65)
            base = center + side*np.array([sign*rng.uniform(.21, .74), rng.uniform(-.6, .18)])
            thickness = max(5, round(side*rng.uniform(.17, .29)))
            for j in range(rng.integers(1, 5)):
                tip = base + [rng.normal(0, .12*side), j*thickness]
                wrist = tip + side*np.array([sign*rng.uniform(.6, 1.25), slope])
                a, b = tuple(np.int32(tip)), tuple(np.int32(wrist))
                for depth, tone in ((1., .52), (.94, .86), (.7, 1.), (.38, 1.10)):
                    cv2.line(image, a, b, (skin*tone).tolist(), max(1, int(depth*thickness)))
                cv2.line(ids, a, b, 0, thickness)
                # Nail highlights and a crease between the two segments.
                length = np.linalg.norm(wrist-tip)
                if length > 1 and rng.random() < .65:
                    direction = (wrist-tip)/length
                    angle = np.degrees(np.arctan2(*direction[::-1]))
                    nail = tuple(np.int32(tip+direction*thickness*.19))
                    cv2.ellipse(image, nail, (int(thickness*.38), int(thickness*.26)),
                                angle, 0, 360, (skin*1.12+10).tolist(), -1)
                    joint = tuple(np.int32(tip+(wrist-tip)*.52))
                    cv2.ellipse(image, joint, (2, int(thickness*.35)), angle,
                                75, 285, (skin*.61).tolist(), 1)
    for _ in range(rng.integers(4)):
        sign = rng.choice([-1, 1])
        end = center + side*np.array([sign*rng.uniform(-.12, .68), rng.uniform(-.64, .68)])
        start = end + side*np.array([sign*rng.uniform(.45, 1.2), rng.uniform(-.7, .9)])
        thickness = max(4, round(side*rng.uniform(.11, .31)))
        color = skin*rng.uniform(.65, 1.15)
        cv2.line(image, tuple(np.int32(start)), tuple(np.int32(end)), color.tolist(), thickness)
        cv2.line(ids, tuple(np.int32(start)), tuple(np.int32(end)), 0, thickness)
        for offset in (.16, .28):
            delta = np.array([0, -offset*thickness])
            highlight = color*rng.uniform(.86, 1.28)
            cv2.line(image, tuple(np.int32(start+delta)), tuple(np.int32(end+delta)),
                     highlight.tolist(), max(1, int(thickness*(1-3*offset))))
    faces = []
    labels = np.zeros_like(ids)
    if not empty:
        labels = np.uint8(np.r_[0, colors][ids])
        counts = np.bincount(ids.ravel(), minlength=55)[1:].reshape(6, 9)
        for quad, valid, cells in zip(quads, intact, counts):
            area = cv2.contourArea(quad)
            longest = np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1).max()
            if valid and area > max(240, .14*longest**2) and (cells > 4).sum() >= 4 and cells.sum() > .3*area:
                faces.append(quad)
    if rng.random() < .35:
        # A specular highlight retains the underlying sticker identity.
        p = tuple(np.int32(center+rng.normal(0, side*.23, 2)))
        spot = np.zeros_like(ids)
        cv2.circle(spot, p, int(side*.13), 135, -1)
        image = cv2.add(image, cv2.cvtColor(cv2.GaussianBlur(spot, (19, 19), 5), cv2.COLOR_GRAY2BGR))
    if rng.random() < .45:
        # A broad shadow across just one edge, independent of sticker color.
        shadow = np.zeros_like(ids)
        cv2.ellipse(shadow, tuple(np.int32(center+rng.normal(0, side*.4, 2))),
                    (int(side*.42), int(side*.92)), rng.uniform(0, 180), 0, 360, 110, -1)
        falloff = cv2.GaussianBlur(shadow, (25, 25), 6)
        image = np.uint8(image*(1-falloff[..., None]/255))
    # Coarse directional illumination plus finer background textures.
    field = texture(rng, 3, .21) + texture(rng, 8, .09)
    # Keep the fine texture distribution independent of the target mask.
    field += texture(rng, 18, rng.uniform(0, .08)) + texture(rng, 42, rng.uniform(0, .04))
    image = np.uint8(np.clip(image*(1+field[..., None]), 0, 255))
    if rng.random() < .22:
        kernel = np.zeros((7, 7), np.float32)
        end = rng.integers(-3, 4, 2)
        cv2.line(kernel, tuple(3-end), tuple(3+end), 1.)
        image = cv2.filter2D(image, -1, kernel/kernel.sum())
    image = cv2.GaussianBlur(image, (5, 5), rng.uniform(.2, 1.35))
    cast = rng.uniform(.8, 1.2, 3)*rng.uniform(.66, 1.32)
    noise = rng.normal(rng.uniform(-16, 32), rng.uniform(1, 7), ids.shape)
    image = np.uint8(np.clip(image*cast + noise[..., None], 0, 255))
    if rng.random() < .7:
        _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(58, 96))])
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return Scene(image, labels, np.float32(faces).reshape(-1, 4, 2), move, degrees)
