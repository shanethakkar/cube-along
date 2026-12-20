"""Compare tentative layer directions to a frame-indexed smart-cube log."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2

from check_angles import grids
from check_settled import CLIP, trials
from cubealong.batch import match_events
from cubealong.layers import LayerMotion
from cubealong.probe import Probe
from cubealong.review import letterbox
from cubealong.settled import observation
from cubealong.tracking import load_grids, measured_faces, starting_cube


def record(events, frame, layer):
    if layer is None:
        return
    move, progress = layer
    # One onset per direction, allowing a 100 ms gap between sightings.
    if not events or events[-1]["move"] != move or frame-events[-1]["last"] > 12:
        events.append(dict(frame=frame, move=move, peak=0))
    events[-1].update(last=frame, peak=max(events[-1]["peak"], round(progress*90)))


def check(path):
    header, rows = load_grids(path)
    video = CLIP/"video.mp4"
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if header["sha256"] != digest or header["fps"] != 120 or header["stride"] != 4:
        raise ValueError("Use the frame-indexed recording at stride four")
    scramble = json.loads((CLIP/"scramble.json").read_text())["scramble"]["moves"]
    probe = Probe(grids(starting_cube(scramble)), estimate=True)
    motion = LayerMotion()
    raw, shown = [], []
    # Repeat with known starting layouts in the existing isolated turn
    # windows. The move under test is available only to the scorer.
    windows = defaultdict(list)
    isolated = []
    for _, scan, samples, labels in trials(path):
        trial = Probe(scan, estimate=True)
        sightings = []
        isolated.append((sightings, labels))
        for sample in samples:
            windows[sample["frame"]].append((trial, sightings))
    capture = cv2.VideoCapture(str(video))
    try:
        if header["frames"] != int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("Frame count does not match the recording")
        for row in rows:
            frame = row["frame"]
            for _ in range(4 if frame else 1):
                if not capture.grab():
                    raise ValueError(f"Missing frame {frame}")
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame}")
            ms = frame*1000/120
            image = letterbox(image)
            faces = measured_faces(row)
            _, pose, fits = observation(faces)
            record(raw, frame, motion.step(ms, image, pose, fits))
            probe.step(ms, faces, image)
            record(shown, frame, probe.model.layer)
            for trial, sightings in windows[frame]:
                trial.step(ms, faces, image)
                record(sightings, frame, trial.model.layer)
    finally:
        capture.release()
    log = json.loads((CLIP/"clip_ble_ground_truth.json").read_text())
    if log["clip"]["sha256"] != digest:
        raise ValueError("Wrong recording for the reference moves")
    for name, runs in (("Motion alone", [(raw, log["moves"])]),
                       ("Display", [(shown, log["moves"])]),
                       ("Display with fresh starts", isolated)):
        results = [match_events(events, labels, 120) for events, labels in runs]
        matched, missed, extra = ([item for group in groups for item in group] for groups in zip(*results))
        print(name, dict(matched=len(matched), missed=len(missed), unmatched=len(extra)))
        print("Unmatched previews", extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path)
    check(parser.parse_args().grids)
