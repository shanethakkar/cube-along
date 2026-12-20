"""Extract camera evidence, reconstruct turns, evaluate or export independently."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from .faces import extract
from .scan import TOP
from .tracking import decode, load_grids, net_turns, starting_cube


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+int(x != y)))
        previous = current
    return previous[-1]


def normalized(moves):
    """Reduce consecutive turns of a face modulo four for a puzzle-effect check."""
    return [move for _, move in net_turns(enumerate(moves))]


def recording_start(data):
    """An on-camera scramble begins after the first frame of the recording."""
    facelets = data.get("initial_state", {}).get("recording_start_facelets")
    if facelets is None:
        return data["scramble"]["moves"], None
    if not isinstance(facelets, str) or len(facelets) != 54:
        raise ValueError("Expected 54 recording start facelets")
    return None, {face: facelets[i*9:i*9+9] for i, face in enumerate(TOP)}


def match_events(events, labeled, fps):
    """Match estimated onset once, in order, from 67 ms early to 300 ms late."""
    matched, missed, extra = [], [], []
    cursor = 0
    for event in events:
        found = False
        for i in range(cursor, len(labeled)):
            offset = 1000*(event["frame"] - labeled[i]["frame"])/fps
            if offset < -67:
                break
            if event["move"] == labeled[i]["move"] and offset <= 300:
                missed.extend(range(cursor, i))
                matched.append((event, labeled[i]["frame"]))
                found = True
                cursor = i + 1
                break
        if not found:
            extra.append(event)
    missed.extend(range(cursor, len(labeled)))
    return matched, missed, extra


def check_prefixes(events, actual):
    """Check each decision against ordered reference prefixes, ignoring grouping."""
    prefixes = [normalized(actual[:i]) for i in range(len(actual)+1)]
    cursor = 0
    moves, unmatched = [], []
    for i, event in enumerate(events):
        moves.append(event["move"])
        if i+1 < len(events) and events[i+1]["confirmed_at"] == event["confirmed_at"]:
            continue
        try:
            cursor = prefixes.index(normalized(moves), cursor+1)
        except ValueError:
            unmatched.append(event["confirmed_at"])
    return dict(reference_prefix=cursor, unmatched_decision_frames=unmatched)


def confirmation_score(result, actual, labeled, timed):
    events = result["confirmed"]
    moves = [e["move"] for e in events]
    timeline = result["timeline"]
    report = dict(count=len(events), sequence_edits=distance(moves, actual),
                  reduced_edits=distance(normalized(moves), normalized(actual)),
                  decisions=dict(Counter(s["decision"] for s in timeline)),
                  first_rescan=next((s["frame"] for s in timeline if s["decision"] == "rescan"), None))
    report.update(check_prefixes(events, actual))
    if timed:
        fps = result["source"]["fps"]
        matched, missed, extra = match_events(events, labeled, fps)
        delays = [1000*(event["confirmed_at"] - frame)/fps for event, frame in matched]
        report.update(matches=len(delays), missed=len(missed), extras=len(extra))
        if delays:
            report.update(median_ms=round(median(delays), 1),
                          p95_ms=round(sorted(delays)[(95*len(delays)-1)//100], 1),
                          max_ms=round(max(delays), 1))
    return report


def reference_moves(result, reference):
    """Validate the reference and apply one cutoff to both offline decoders."""
    header = result["source"]
    fps = header["fps"]
    labeled = reference["moves"]
    timed = "clip" in reference
    if timed:
        if (reference["clip"]["frame_count"] != header["frames"] or
                reference["clip"]["sha256"] != header["sha256"]):
            raise ValueError("Recording does not match the frame-indexed reference")
    else:
        # Session and video clocks may have different origins. Only compare
        # sequence order here and exclude the known unfilmed suffix.
        labeled = [row for row in labeled if row["t_ms"] < 1000*header["frames"]/fps]
    if reference.get("start_state_source", "").startswith("solved_on_camera_attested"):
        expected = []
    elif timed:
        expected = reference.get("solve", {}).get("scramble")
        expected = expected.split() if expected is not None else None
    else:
        expected = reference["scramble"].split()
    if expected is not None and starting_cube(expected) != starting_cube(
            result["scramble"], result.get("scan")):
        raise ValueError("Wrong starting state for reference")
    return labeled


def evaluate(result, reference):
    """Only this step scores sensor labels. Never feed scores back into tracking."""
    fps = result["source"]["fps"]
    predicted = result["turns"]
    labeled = reference_moves(result, reference)
    timed = "clip" in reference
    actual = [row["move"] for row in labeled]
    guesses = [row["move"] for row in predicted]
    report = dict(predicted=len(guesses), reference=len(actual),
                  sequence_edits=distance(guesses, actual),
                  reduced_edits=distance(normalized(guesses), normalized(actual)),
                  revisions=result["revisions"],
                  status_counts=dict(Counter(r["status"] for r in result["timeline"])))
    if "confirmed" in result:
        report["confirmed"] = confirmation_score(result, actual, labeled, timed)
    if not timed:
        report["clock"] = "Approximate session cutoff. No per-turn time comparison."
        return report

    matched, misses, extra = match_events(predicted, labeled, fps)
    delays = [1000*(event["frame"] - frame)/fps for event, frame in matched]
    report.update(matches=len(delays), missed_indices=misses, extra=extra,
                  median_offset_ms=round(median(delays), 1) if delays else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    grids = commands.add_parser("grids", help="Read visible stickers from a recording")
    grids.add_argument("video", type=Path)
    grids.add_argument("output", type=Path)
    grids.add_argument("--stride", type=int, default=4)
    grids.add_argument("--mirrored", action="store_true")
    grids.add_argument("--cuda", action="store_true")
    profile = grids.add_mutually_exclusive_group()
    profile.add_argument("--profile", choices=["standard", "cool", "auto"], default="auto")
    profile.add_argument("--cool-light", dest="profile", action="store_const", const="cool",
                       help="Recheck visible cells for a cool cast that makes yellow look lime")
    run = commands.add_parser("track", help="Estimate camera orientation and reconstruct moves")
    run.add_argument("grids", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--retry-alignment", type=Path, metavar="VIDEO",
                     help="Compare a second pass using the alignment model (offline output only)")
    start = run.add_mutually_exclusive_group(required=True)
    start.add_argument("--scramble", help="Quoted move sequence, empty for solved")
    start.add_argument("--start-file", type=Path, help="Cubed Data V1 scramble.json")
    start.add_argument("--scan", type=Path, help="Six oriented face grids in JSON")
    score = commands.add_parser("score", help="Compare a saved prediction with a separate move log")
    score.add_argument("result", type=Path)
    score.add_argument("reference", type=Path)
    movie = commands.add_parser("movie", help="Render the offline camera reconstruction")
    movie.add_argument("--confirmed", action="store_true", help="Show only decisions made by each frame")
    for name in ("video", "grids", "result", "output"):
        movie.add_argument(name, type=Path)
    try:
        args = parser.parse_args()
        if args.command == "grids":
            extract(args.video, args.output, args.stride, args.mirrored, profile=args.profile, cuda=args.cuda)
        elif args.command == "track":
            scan = json.loads(args.scan.read_text()) if args.scan else None
            scramble = args.scramble.split() if args.scramble is not None else None
            if args.start_file:
                scramble, scan = recording_start(json.loads(args.start_file.read_text()))
            if args.scan and scan is None:
                raise ValueError("Expected six faces in the scan file")
            header, rows = load_grids(args.grids)
            result = decode(header, rows, scramble, scan)
            if args.retry_alignment:
                from .alignment import retry, scores
                result = retry(result, rows, scores(args.retry_alignment, header))
                print(json.dumps(result["alignment_retry"]))
            with args.output.open("x") as dest:
                json.dump(result, dest)
            print(" ".join(event["move"] for event in result["turns"]))
        elif args.command == "score":
            print(json.dumps(evaluate(json.loads(args.result.read_text()),
                                      json.loads(args.reference.read_text())), indent=2))
        else:
            from .film import movie
            header, rows = load_grids(args.grids)
            result = json.loads(args.result.read_text())
            with args.video.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if header != result["source"] or header["sha256"] != digest:
                raise ValueError("Use matching video, grids and tracking output")
            movie(args.video, rows, result, args.output, confirmed=args.confirmed)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
