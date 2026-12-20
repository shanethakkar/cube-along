"""Score offline Cubed Core and CubeAlong results on one public recording."""

import argparse
import json
from pathlib import Path

from .batch import distance, evaluate, normalized, recording_start, reference_moves
from .geometry import SOLVED, TURNS, moved
from .tracking import starting_cube


def validate(ours, core):
    header = ours["source"]
    videos = [item["sha256"] for item in core["inputs"] if item["id"] == "video"]
    if (core["schema"] != "cubed-core/decode-result" or core["schema_version"] != 1
            or videos != [header["sha256"]] or core["profile"] != "local_camera_v1"):
        raise ValueError("Expected the camera-only result for this video")
    status = core["status"]
    moves = core["moves"]
    if (status not in ("completed", "abstained") or not isinstance(moves, list)
            or any(not isinstance(move, str) or move not in TURNS for move in moves)):
        raise ValueError("Unsupported Cubed Core result")
    if status == "abstained" and moves:
        raise ValueError("An abstention cannot supply moves")
    if status == "completed" and not solved(ours, moves):
        raise ValueError("Cubed Core output disagrees with its endpoint status")


def solved(result, moves):
    state = starting_cube(result["scramble"], result.get("scan"))
    for move in moves:
        state = moved(state, move)
    return state == SOLVED


def offline_moves(ours, core):
    """Prefer Core for completed solves when our camera tracking broke down.

    Selection uses no reference log. A solved endpoint alone cannot certify
    an exact path. No timestamps or live confirmations are manufactured.
    """
    validate(ours, core)
    path = [event["move"] for event in ours["turns"]]
    paused = any(t.get("decision") == "rescan" for t in ours["timeline"])
    replayed = solved(ours, path)
    available = core["status"] == "completed"
    agree = normalized(path) == normalized(core["moves"]) if available else None
    use_core = available and (not replayed or (paused and not agree))
    return dict(source="cubed_core" if use_core else "cubealong",
                moves=core["moves"] if use_core else path,
                solved=use_core or replayed, reduced_agreement=agree)


def compare(ours, core, reference):
    validate(ours, core)
    status, moves = core["status"], core["moves"]
    report = evaluate(ours, reference)
    # Reuse the same cutoff even for truncated session logs. An abstention
    # supplies no sequence to score, so leave both distances absent.
    expected = [row["move"] for row in reference_moves(ours, reference)]
    other = dict(status=status)
    if status == "completed":
        other.update(predicted=len(moves), sequence_edits=distance(moves, expected),
                     reduced_edits=distance(normalized(moves), normalized(expected)))
    return dict(cubealong=report, cubed_core=other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("ours", type=Path)
    parser.add_argument("core", type=Path)
    parser.add_argument("--moves-only", action="store_true",
                        help="Select an offline sequence without opening a reference log")
    args = parser.parse_args()
    try:
        ours = json.loads(args.ours.read_text())
        core = json.loads(args.core.read_text())
        start = recording_start(json.loads((args.capture/"scramble.json").read_text()))
        if (args.capture.name != core["recording_id"] or
                starting_cube(*start) != starting_cube(ours["scramble"], ours.get("scan"))):
            raise ValueError("Check the capture directory and starting state")
        if args.moves_only:
            print(json.dumps(offline_moves(ours, core), indent=2))
            return
        log = args.capture/"clip_ble_ground_truth.json"
        if not log.exists():
            log = args.capture/"cube_session.json"
        print(json.dumps(compare(ours, core, json.loads(log.read_text())), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
