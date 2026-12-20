"""Extract camera evidence, reconstruct turns, evaluate or export independently."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from .faces import extract
from .tracking import decode, load_grids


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
    reduced = []
    for token in moves:
        angle = {"": 1, "2": 2, "'": 3}[token[1:]]
        if reduced and reduced[-1][0] == token[0]:
            angle = (angle + reduced.pop()[1]) % 4
        if angle:
            reduced.append((token[0], angle))
    return reduced


def evaluate(result, reference):
    """Only this step opens sensor labels. Never feed scores back into tracking."""
    header = result["source"]
    fps = header["fps"]
    predicted = result["turns"]
    labeled = reference["moves"]
    timed = "clip" in reference
    if timed:
        if (reference["clip"]["frame_count"] != header["frames"] or
                reference["clip"]["sha256"] != header["sha256"]):
            raise ValueError("Recording does not match the frame-indexed reference")
    else:
        if reference["scramble"].split() != result["scramble"]:
            raise ValueError("Wrong starting scramble for reference")
        # Session and video clocks may have different origins. Only compare
        # sequence order here and exclude the known unfilmed suffix.
        labeled = [row for row in labeled if row["t_ms"] < 1000*header["frames"]/fps]
    actual = [row["move"] for row in labeled]
    guesses = [row["move"] for row in predicted]
    report = dict(predicted=len(guesses), reference=len(actual),
                  sequence_edits=distance(guesses, actual),
                  reduced_edits=distance(normalized(guesses), normalized(actual)),
                  revisions=result["revisions"],
                  status_counts=dict(Counter(r["status"] for r in result["timeline"])))
    if not timed:
        report["clock"] = "Approximate session cutoff. No per-turn time comparison."
        return report

    # A match is one identical token, in order, between 67 ms before and
    # 300 ms after estimated onset. Report extras, misses and timing offset.
    delays, misses, extra = [], [], []
    cursor = 0
    for event in predicted:
        found = False
        for i in range(cursor, len(labeled)):
            delay = 1000*(event["frame"] - labeled[i]["frame"])/fps
            if delay < -67:
                break
            if event["move"] == actual[i] and delay <= 300:
                misses.extend(range(cursor, i))
                delays.append(delay)
                cursor = i + 1
                found = True
                break
        if not found:
            extra.append(event)
    misses.extend(range(cursor, len(labeled)))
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
    grids.add_argument("--cool-light", action="store_true",
                       help="Recheck visible cells for a cool cast that makes yellow look lime")
    run = commands.add_parser("track", help="Estimate camera orientation and reconstruct moves")
    run.add_argument("grids", type=Path)
    run.add_argument("output", type=Path)
    start = run.add_mutually_exclusive_group(required=True)
    start.add_argument("--scramble", help="Quoted move sequence, empty for solved")
    start.add_argument("--start-file", type=Path, help="Cubed Data V1 scramble.json")
    score = commands.add_parser("score", help="Compare a saved prediction with a separate move log")
    score.add_argument("result", type=Path)
    score.add_argument("reference", type=Path)
    movie = commands.add_parser("movie", help="Render the offline camera reconstruction")
    for name in ("video", "grids", "result", "output"):
        movie.add_argument(name, type=Path)
    try:
        args = parser.parse_args()
        if args.command == "grids":
            extract(args.video, args.output, args.stride, args.mirrored, cool=args.cool_light)
        elif args.command == "track":
            scramble = (json.loads(args.start_file.read_text())["scramble"]["moves"]
                        if args.start_file else args.scramble.split())
            header, rows = load_grids(args.grids)
            result = decode(header, rows, scramble)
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
            movie(args.video, rows, result, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
