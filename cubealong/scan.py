"""Convert six oriented faces into a physically reachable fixed-center 3x3."""

from collections import Counter

from .geometry import NORMALS, cross

# Face toward the viewer, with the indicated neighboring face at the top.
TOP = dict(U="B", R="U", F="U", D="F", L="U", B="U")
# Cyclic order is consistent around each corner. Edges start with U/D when
# present, otherwise F/B. This fixes the orientation convention for each piece.
CORNERS = "URF UFL ULB UBR DFR DLF DBL DRB".split()
EDGES = "UR UF UL UB DR DF DL DB FR FL BL BR".split()


def face_points(face):
    normal, top = NORMALS[face], NORMALS[TOP[face]]
    right = cross(top, normal)
    return [tuple(1.5*n + x*r + y*t for n, r, t in zip(normal, right, top))
            for y in (1, 0, -1) for x in (-1, 0, 1)]


def piece_points(piece):
    center = tuple(map(sum, zip(*(NORMALS[c] for c in piece))))
    return [tuple(x + .5*n for x, n in zip(center, NORMALS[c])) for c in piece]


def parity(state, pieces):
    rotations = {piece[i:]+piece[:i]: (k, i)
                 for k, piece in enumerate(pieces) for i in range(len(piece))}
    order = []
    orientation = 0
    for position in pieces:
        colors = "".join(state[p] for p in piece_points(position))
        if colors not in rotations:
            raise ValueError(f"Rescan faces {position}. Impossible piece {colors}")
        k, turn = rotations[colors]
        if k in order:
            raise ValueError(f"Duplicate piece. Recheck {pieces[order.index(k)]} and {position}")
        order.append(k)
        orientation += turn
    if orientation % len(pieces[0]):
        problem = "edge flip" if pieces == EDGES else "corner twist"
        raise ValueError(f"Impossible {problem}. Check face orientation and rescan")
    return sum(a > b for i, a in enumerate(order) for b in order[i+1:]) % 2


def read_scan(faces):
    if not isinstance(faces, dict) or set(faces) != set(TOP):
        raise ValueError("Supply exactly six faces U R F D L B")
    state = {}
    for face, top in TOP.items():
        cells = faces[face]
        if (not isinstance(cells, str) or len(cells) != 9 or cells[4] != face
                or any(c not in TOP for c in cells)):
            raise ValueError(f"Rescan {face} with {top} above it. Check center and all nine colors")
        state.update(zip(face_points(face), cells))
    if Counter(state.values()) != Counter({face: 9 for face in TOP}):
        raise ValueError("Expected nine stickers per color. Recheck the scan")
    if parity(state, CORNERS) != parity(state, EDGES):
        raise ValueError("Impossible piece swap. Check face orientation and rescan")
    return state
