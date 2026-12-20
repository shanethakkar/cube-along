"""Offline labels from public solve logs and the shared camera crop."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .batch import recording_start
from .pose import SLOTS
from .review import letterbox
from .settled import observation
from .tracking import ACTIONS, PERMUTATIONS, initial_state, load_grids, measured_faces
from .vision import FACES

TRAIN = "0565 4477 4990 4a46 4c13 4e8d 513b 581d 5dca 64b5 650b 9d59".split()
DEV = ["bef", "6eb1", "7dfc"]
TEST = ["813f", "872d", "8a74", "9a74"]
FRESH = ["ae22", "c228", "c5cc"]
BURSTS = ["ca3e", "daa1", "e0ee"]


def states_after(start, moves):
    states = [start]
    for move in moves:
        if not move:
            raise ValueError("Empty turn")
        states.append(states[-1][PERMUTATIONS[ACTIONS.index(move)]])
    return np.stack(states)


def load_capture(clip, path):
    header, rows = load_grids(path)
    rights = json.loads((clip/"rights_record.json").read_text())
    artifacts = {a["path"]: a for a in rights["artifacts"]}
    timed = (clip/"clip_ble_ground_truth.json").exists()
    log = "clip_ble_ground_truth.json" if timed else "cube_session.json"
    for name in ("video.mp4", "scramble.json", log):
        info = artifacts[f"captures/{clip.name}/{name}"]
        with (clip/name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if info["public_license"] != "CC-BY-SA-4.0" or digest != info["sha256"]:
            raise ValueError(f"Unexpected rights or checksum for {name}")
        if name == "video.mp4" and digest != header["sha256"]:
            raise ValueError("Measurements from another capture")
    start = initial_state(*recording_start(json.loads((clip/"scramble.json").read_text())))
    moves = json.loads((clip/log).read_text())["moves"]
    states = states_after(start, [m["move"] for m in moves])
    timestamps = np.array([m["frame"]*1000/header["fps"] if timed else m["t_ms"] for m in moves])
    if not len(moves) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError("Missing or unordered turn times")
    if not timed and not np.array_equal(states[-1], initial_state([])):
        raise ValueError("Full session does not solve the stated scramble")
    return header, rows, states, timestamps, timed


def register(rows):
    observed = []
    for row in rows:
        faces = [f for f in measured_faces(row) if not f.projected]
        sample, pose, fits = observation(faces)
        observed.append((pose, fits) if sample["visible"] >= 7 and len(fits) else None)
    return observed


def clock_costs(observed, states):
    """For each measured view and legal layout, minimize conflicts over compatible rolls."""
    cost = np.zeros((len(observed), len(states)))
    for i, item in enumerate(observed):
        if item is None:
            continue
        pose, fits = item
        visible = np.flatnonzero(pose.colors)
        predicted = states[:, SLOTS[fits][:, visible]]
        errors = np.count_nonzero(predicted != pose.colors[visible], axis=2).min(1)
        cost[i] = np.minimum(errors, 5)
    return cost


def offsets(times, events, cost):
    """Align the reconstructed sticker timeline to the camera, including truncated video."""
    trials = np.arange(-10000, 15001, 20)
    indices = np.searchsorted(events, times[:, None]-trials, side="right")
    errors = cost[np.arange(len(times))[:, None], indices]

    def best(section):
        total = section.sum(0)
        index = total.argmin()
        return int(trials[index]), float(np.median(total)-total[index])

    offset, gain = best(errors)
    early, late = (best(section) for section in np.array_split(errors, 2))
    return dict(offset=offset, early=early[0], late=late[0], gain=gain,
                trusted=abs(early[0]-late[0]) <= 80 and min(early[1], late[1]) >= 30
                and -10000 < offset < 15000)


def outline(item, state):
    """Use a rigid multi-face fit with a unique color registration. Mask unobserved cells."""
    if item is None:
        return []
    pose, fits = item
    seen = pose.colors != 0
    if len(pose.faces) < 2 or seen.sum() < 10:
        return []
    labels = state[SLOTS[fits]]
    errors = np.count_nonzero(labels[:, seen] != pose.colors[seen], axis=1)
    if errors.min() > 1 or np.count_nonzero(errors < errors.min()+2) != 1:
        return []
    best = labels[errors.argmin()]
    faces = []
    for face, cells in zip(pose.faces, pose.cells):
        visible = (pose.colors[cells] == best[cells])
        if face.visibility is not None:
            visible &= face.visibility >= .5
        if visible.sum() < 3 or face.confidence < .65:
            return []
        names = "".join(FACES[color] if ok else "?" for ok, color in zip(visible, best[cells]))
        faces.append(dict(quad=face.corners.tolist(), labels=names))
    return faces


def thumbnail(image, faces, center, *, size=384):
    """Follow the measured cube center causally, even across short detector gaps."""
    if faces:
        corners = np.vstack([f.corners for f in faces[:3]])
        middle = (corners.min(0)+corners.max(0))/2
        center = middle if center is None else .65*center+.35*middle
    x, y = center if center is not None else (216, 384)
    patch = cv2.getRectSubPix(image, (size, size), (float(x), float(y)))
    return cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA), center


def prepare(clip, path, dest, *, training):
    header, rows, states, events, timed = load_capture(clip, path)
    if header.get("perception") or header.get("activity"):
        raise ValueError("Use original calibrated measurements for alignment")
    if header["stride"] != 4 or not 118 <= header["fps"] <= 122:
        raise ValueError("Use the public 120 fps videos sampled every fourth frame")
    times = np.array([r["frame"]*1000/header["fps"] for r in rows])
    observed = register(rows)
    clock = offsets(times, events, clock_costs(observed, states))
    if timed:
        clock.update(estimated=clock["offset"], offset=0, trusted=True)
    if not clock["trusted"]:
        raise ValueError(f"Unstable alignment for {clip.name}: {clock}")
    aligned = events+clock["offset"]
    layout = np.searchsorted(aligned, times, side="right")
    distance = np.abs(times[:, None]-aligned).min(1)
    dest.mkdir(parents=True)
    video = cv2.VideoCapture(str(clip/"video.mp4"))
    crops = []
    frames = []
    center = None
    last = -1000
    try:
        if (int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != header["frames"]
                or abs(video.get(cv2.CAP_PROP_FPS)-header["fps"]) > .01):
            raise ValueError("Inconsistent video timing")
        for i, row in enumerate(rows):
            for _ in range(1 if not i else header["stride"]):
                if not video.grab():
                    raise ValueError("Truncated recording")
            ok, raw = video.retrieve()
            if not ok:
                raise ValueError("Missing frame")
            image = letterbox(raw)
            thumb, center = thumbnail(image, measured_faces(row), center)
            frames.append(thumb)
            if not training or times[i]-last < 200 or distance[i] < 100:
                continue
            faces = outline(observed[i], states[layout[i]])
            if not faces:
                continue
            points = np.vstack([f["quad"] for f in faces])
            if np.any(points < 0) or np.any(points >= image.shape[1::-1]):
                continue
            origin = np.maximum(0, points.min(0).astype(int)-56)
            x, y = origin
            right, bottom = points.max(0).astype(int)+56
            for face in faces:
                face["quad"] = (np.array(face["quad"])-origin).tolist()
            name = f'{row["frame"]}.png'
            if not cv2.imwrite(str(dest/name), image[y:bottom, x:right]):
                raise OSError("Could not write training crop")
            crops.append(dict(image=name, faces=faces, frame=row["frame"], layout=int(layout[i])))
            last = times[i]
    finally:
        video.release()
    np.savez(dest/"sequence.npz", images=np.stack(frames), times=times, events=aligned,
             states=states, layout=layout, sha256=header["sha256"])
    report = dict(capture=clip.name, sha256=header["sha256"], clock=clock,
                  frames=len(rows), events=int(((aligned >= 0) & (aligned <= times[-1])).sum()),
                  crops=len(crops), role="train" if training else "evaluation")
    (dest/"crops.json").write_text(json.dumps(crops))
    (dest/"report.json").write_text(json.dumps(report, indent=2))
    return report


def manifest(root, private=None):
    """Combine training captures only. Keep one local crop per three public crops."""
    entries = []
    for key in TRAIN:
        folder = root/key
        report = json.loads((folder/"report.json").read_text())
        if report["role"] != "train" or not report["capture"].startswith(key):
            raise ValueError("Unexpected training split")
        for entry in json.loads((folder/"crops.json").read_text()):
            entries.append(dict(entry, image=str(Path(key)/entry["image"]), source=report["sha256"]))
    if not entries:
        raise ValueError("No training labels")
    if private:
        extra = [dict(row, image=str((private.parent/row["image"]).resolve()))
                 for row in json.loads(private.read_text())]
        if not extra:
            raise ValueError("Empty local crop manifest")
        entries.extend(extra[i % len(extra)] for i in range(len(entries)//3))
    with (root/"train.json").open("x") as stream:
        json.dump(entries, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("keys", nargs="+", choices=TRAIN+DEV+TEST+FRESH+BURSTS+["manifest"])
    parser.add_argument("--root", type=Path, default=Path("local-data/cubed-v1/captures"))
    parser.add_argument("--private", type=Path, help="Optional trusted local training marks")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.keys == ["manifest"]:
        manifest(args.dest, args.private)
    elif "manifest" in args.keys or args.private:
        parser.error("Use manifest alone with optional --private")
    else:
        for key in args.keys:
            clip, = args.root.glob(key+"*")
            print(prepare(clip, args.grids/(key+".jsonl"), args.dest/key, training=key in TRAIN), flush=True)
