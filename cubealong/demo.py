"""Generate private test clips of an idealized cube using orthographic projection."""

import json
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from .geometry import SOLVED, COLORS, NORMALS, dot, moved, rotation, view
from .video import WIDTH, HEIGHT

VIEWS = {"front": (0, 0), "high": (0, 28), "left": (-30, 28), "right": (30, 28)}
BACKGROUND = bytes((26, 29, 38)) * WIDTH * HEIGHT


def polygon(image, corners, color, scale=1):
    """Fill a projected convex sticker by horizontal scanlines."""
    edges = list(zip(corners, corners[1:] + corners[:1]))
    low, high = min(y for x, y in corners), max(y for x, y in corners)
    for row in range(max(0, int(low)), min(HEIGHT*scale, int(high) + 1)):
        y = row + 0.5
        xs = [x1 + (x2 - x1) * (y - y1) / (y2 - y1)
              for (x1, y1), (x2, y2) in edges if min(y1, y2) <= y < max(y1, y2)]
        if len(xs) == 2:
            left, right = max(0, round(min(xs))), min(WIDTH*scale, round(max(xs)))
            start = (row * WIDTH*scale + left) * 3
            image[start:start + 3 * (right-left)] = bytes(color) * (right-left)


def render(state, angles, move=None, fraction=0, *, scale=1, background=(26, 29, 38),
           basis=None):
    right, up, eye = view(*angles) if basis is None else basis
    if move:
        applies, rotate = rotation(move, fraction)
    patches = []
    for p, color in state.items():
        normal = NORMALS[SOLVED[p]]
        a, b = [i for i in range(3) if not normal[i]]
        turns = move and applies(p)
        if dot(eye, rotate(normal) if turns else normal) <= 0:
            continue
        corners = []
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            point = list(p)
            point[a] += dx * 0.463
            point[b] += dy * 0.463
            if turns:
                point = rotate(point)
            corners.append((scale * (WIDTH/2 + 43*dot(right, point)),
                            scale * (HEIGHT/2 - 43*dot(up, point))))
        depth = dot(eye, rotate(p) if turns else p)
        patches.append((depth, corners, COLORS[color]))
    image = bytearray(background) * (WIDTH*HEIGHT*scale**2)
    for _, corners, rgb in sorted(patches):
        polygon(image, corners, rgb, scale)
    return bytes(image)


def write_clip(path, angles):
    """10 fps, one second per action. The last turn happens behind a cover."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", "10", "-i", "pipe:0", "-c:v", "ffv1", str(path)]
    state = SOLVED
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            stream.write(render(state, angles) * 10)
            for move in ("R", "R'", "y", "y'", "B"):
                for step in range(1, 5):
                    stream.write(BACKGROUND if move == "B" else
                                 render(state, angles, move, step / 5))
                state = moved(state, move)
                stream.write(render(state, angles) * 6)
        if encoder.wait():
            raise ValueError("FFmpeg could not encode demo")


def generate():
    root = Path("local-data")
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="demo-", dir=root))
    sessions = []
    for name, (yaw, elevation) in VIEWS.items():
        path = folder / f"{name}.mkv"
        write_clip(path, (yaw, elevation))
        sessions.append({
            "video": path.name, "angle": name,
            "calibration": {"yaw": yaw, "elevation": elevation},
            "turns": [{"ms": 1400, "move": "R", "prompt": "R"},
                      {"ms": 2400, "move": "R'", "prompt": "R"},
                      {"ms": 5400, "move": "B"}],
        })
    manifest = folder / "sessions.json"
    manifest.write_text(json.dumps(sessions, indent=2) + "\n")
    return manifest
