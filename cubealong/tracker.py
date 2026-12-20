"""A deliberately narrow, fixed-grip baseline for calibrated footage."""

from dataclasses import dataclass
from math import dist

from .geometry import COLORS, NORMALS, REGRIPS, SOLVED, TURNS, dot, moved, view
from .video import WIDTH, HEIGHT


@dataclass(frozen=True)
class Event:
    ms: int
    kind: str
    move: str = ""


@dataclass(frozen=True)
class Calibration:
    yaw: float
    elevation: float
    pitch: float = 43
    x: float = WIDTH / 2
    y: float = HEIGHT / 2
    mirrored: bool = False

    def samples(self):
        right, up, eye = view(self.yaw, self.elevation)
        for p, face in SOLVED.items():
            if dot(NORMALS[face], eye) < 0.20:
                continue
            x = int(self.x + self.pitch * dot(p, right))
            y = int(self.y - self.pitch * dot(p, up))
            if self.mirrored:
                x = WIDTH - 1 - x
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                raise ValueError("Calibration puts samples outside the frame")
            yield p, 3 * (y * WIDTH + x)


def color_at(rgb, offset):
    pixel = rgb[offset:offset+3]
    nearest = min(COLORS, key=lambda face: dist(pixel, COLORS[face]))
    return nearest if dist(pixel, COLORS[nearest]) <= 65 else None


class Tracker:
    """Consume frames only. Never receive hints, labels or future frames."""

    def __init__(self, calibration):
        self.samples = list(calibration.samples())
        self.previous_ms = None
        self.obscured = False
        self.pending = None
        self.since = 0
        self.paused = False
        self.ready = False
        self._accept(SOLVED)

    def _accept(self, state):
        self.state = state
        self.options = {}
        for move in ("", *TURNS, *REGRIPS):
            candidate = moved(state, move) if move else state
            key = tuple(candidate[p] for p, _ in self.samples)
            self.options.setdefault(key, []).append((move, candidate))
            if not move:
                self.current = key

    def observe(self, frame):
        key = tuple(color_at(frame.rgb, offset) for _, offset in self.samples)
        gap = self.previous_ms is not None and frame.ms - self.previous_ms > 250
        self.previous_ms = frame.ms
        if self.ready and (gap or all(color is None for color in key)):
            self.obscured = True
        if gap or key != self.pending:
            self.pending, self.since = key, frame.ms
            return []
        if frame.ms - self.since < 200:
            return []
        if not self.ready and key == self.current:
            self.ready = True
        matches = self.options.get(key, [])
        if self.ready and key == self.current and not self.paused and not self.obscured:
            return []
        if not self.ready or len(matches) != 1:
            if not self.paused:
                self.paused = True
                return [Event(frame.ms, "uncertain")]
            return []
        self.obscured = False
        events = []
        if self.paused:
            self.paused = False
            events.append(Event(frame.ms, "recovered"))
        move, state = matches[0]
        if move:
            self._accept(state)
            kind = "regrip" if move in REGRIPS else "turn"
            events.append(Event(frame.ms, kind, move))
        return events
