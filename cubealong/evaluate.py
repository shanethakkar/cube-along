"""Replay without labels, then score confirmed turns once per physical action."""

from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

from .geometry import TURNS
from .tracker import Calibration, Tracker
from .video import frames

WINDOW_MS = 500


def replay(path, calibration=None):
    tracker = Tracker(calibration) if calibration else None
    events = []
    previous = 0
    longest_gap = 0
    for count, frame in enumerate(frames(path), 1):
        longest_gap = max(longest_gap, frame.ms - previous)
        previous = frame.ms
        if tracker:
            events.extend(tracker.observe(frame))
    info = {"frames": count, "last_ms": previous, "max_gap_ms": longest_gap}
    if tracker:
        info["status"] = ("uninitialized" if not tracker.ready else
                          "uncertain" if tracker.paused else "tracking")
    return info, events


def score(labels, events):
    """Match in order, allowing confirmation up to 500 ms after completion."""
    predictions = [e for e in events if e.kind == "turn"]
    matched, delays, missed, extra = [], [], [], []
    next_label = 0
    for event in predictions:
        while next_label < len(labels) and labels[next_label]["ms"] < event.ms - WINDOW_MS:
            missed.append(labels[next_label])
            next_label += 1
        i = next_label
        while i < len(labels) and labels[i]["ms"] <= event.ms:
            if labels[i]["move"] == event.move:
                missed.extend(labels[next_label:i])
                matched.append({"actual": labels[i], "confirmed_ms": event.ms})
                delays.append(event.ms - labels[i]["ms"])
                next_label = i + 1
                break
            i += 1
        else:
            extra.append(asdict(event))
    missed.extend(labels[next_label:])
    return {"matched": matched, "missed": missed, "extra": extra,
            "delays_ms": delays, "pauses": sum(e.kind == "uncertain" for e in events),
            "recoveries": sum(e.kind == "recovered" for e in events)}


def summarize(scores):
    delays = [d for s in scores for d in s["delays_ms"]]
    hits = len(delays)
    missed = sum(len(s["missed"]) for s in scores)
    extra = sum(len(s["extra"]) for s in scores)
    return {
        "clips": len(scores), "matched": hits, "missed": missed, "extra": extra,
        "precision": hits / (hits + extra) if hits + extra else None,
        "recall": hits / (hits + missed) if hits + missed else None,
        "median_delay_ms": median(delays) if delays else None,
        "pauses": sum(s["pauses"] for s in scores),
        "recoveries": sum(s["recoveries"] for s in scores),
    }


def validate(session):
    if not isinstance(session, dict) or not all(
        isinstance(session.get(k), str) and session[k].strip() for k in ("video", "angle")
    ):
        raise ValueError("Each session needs video and angle strings")
    if not isinstance(session.get("turns"), list):
        raise ValueError("Supply a turns list, empty for a verified idle clip")
    last = -1
    for turn in session["turns"]:
        if (not isinstance(turn, dict) or turn.get("move") not in TURNS or
                type(turn.get("ms")) is not int or turn["ms"] <= last):
            raise ValueError("Expected ordered outer turns with distinct nonnegative integer ms")
        last = turn["ms"]
    try:
        calibration = Calibration(**session["calibration"])
        values = (calibration.yaw, calibration.elevation, calibration.pitch,
                  calibration.x, calibration.y)
        if (not all(type(v) in (float, int) and math.isfinite(v) for v in values)
                or calibration.pitch < 3 or type(calibration.mirrored) is not bool):
            raise ValueError("Invalid camera geometry or mirror flag")
    except (KeyError, TypeError) as exc:
        raise ValueError("Expected calibration with yaw and elevation in degrees") from exc
    return calibration


def evaluate(manifest):
    manifest = Path(manifest)
    sessions = json.loads(manifest.read_text())
    if not isinstance(sessions, list) or not sessions:
        raise ValueError("Expected a nonempty JSON list of sessions")
    groups = defaultdict(list)
    reports = []
    for session in sessions:
        calibration = validate(session)
        info, events = replay(manifest.parent / session["video"], calibration)
        labels = session["turns"]
        if labels and labels[-1]["ms"] > info["last_ms"]:
            raise ValueError("Turn label extends past the final frame")
        results = score(labels, events)
        groups[session["angle"]].append(results)
        reports.append({"video": session["video"], "angle": session["angle"], **info,
                        "events": [asdict(e) for e in events], "score": results})
    return {"window_ms": WINDOW_MS, "sessions": reports,
            "angles": {name: summarize(items) for name, items in groups.items()},
            "total": summarize([r["score"] for r in reports])}
