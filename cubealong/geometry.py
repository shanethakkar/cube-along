"""Sticker geometry in the player's frame. +X right, +Y up, +Z front."""

from itertools import product
from math import radians, sin, cos

NORMALS = {
    "R": (1, 0, 0), "L": (-1, 0, 0), "U": (0, 1, 0),
    "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1),
}
COLORS = {
    "R": (218, 44, 55), "L": (255, 139, 23), "U": (243, 244, 242),
    "D": (248, 213, 37), "F": (26, 171, 91), "B": (37, 103, 231),
}
# Middle slices follow the L, D and F turn directions respectively. They
# affect centers, so only use these physical transforms for transient motion.
SLICES = {"M": "L", "E": "D", "S": "F"}
TURNS = tuple(face + suffix for face in NORMALS for suffix in ("", "'", "2"))
REGRIPS = ("y", "y'", "y2")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


# Sticker positions use a surface depth of 1.5 and tangential offsets -1, 0, 1.
SOLVED = {
    tuple(1.5 * n if n else x for x, n in zip(offset, normal)): face
    for face, normal in NORMALS.items()
    for offset in product((-1, 0, 1), repeat=3) if dot(offset, normal) == 0
}


def rotation(move, fraction=1):
    """Return a point transform. A clockwise move is negative around its normal."""
    axis = NORMALS["U" if move in REGRIPS else SLICES.get(move[0], move[0])]
    angle = radians({"": -90, "'": 90, "2": -180}[move[1:]] * fraction)
    c, s = cos(angle), sin(angle)

    def rotate(point):
        distance = dot(axis, point)
        return tuple(round(c*x + s*v + (1-c)*distance*n, 9)
                     for x, v, n in zip(point, cross(axis, point), axis))

    def applies(center):
        if move[0] in SLICES:
            return abs(dot(axis, center)) < .5
        return move in REGRIPS or dot(axis, center) > 0.5

    return applies, rotate


def moved(state, move):
    applies, rotate = rotation(move)
    return {rotate(p) if applies(p) else p: color for p, color in state.items()}


def view(yaw, elevation):
    """Camera opposite the player at yaw 0. Positive yaw moves to player's right."""
    a, b = radians(yaw), radians(elevation)
    eye = (sin(a)*cos(b), sin(b), -cos(a)*cos(b))
    right = (-cos(a), 0, -sin(a))
    up = cross(eye, right)
    return right, up, eye
