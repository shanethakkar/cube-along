"""Compare complete, paired offline replays against independent smart-cube logs."""

import argparse
import json
from pathlib import Path

from check_stream import check
from cubealong.settled import observation
from cubealong.tracking import load_grids, measured_faces


def pairs(root, baseline, candidate):
    keys = {p.stem for p in baseline.glob("*.jsonl")}
    if not keys or keys != {p.stem for p in candidate.glob("*.jsonl")}:
        raise ValueError("Use matching, nonempty directories of clip-prefix.jsonl files")
    seen = set()
    for key in sorted(keys):
        matches = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(key)]
        if len(matches) != 1 or matches[0] in seen:
            raise ValueError(f"Expected one unique capture for {key}")
        seen.add(matches[0])
        yield matches[0], baseline/(key+".jsonl"), candidate/(key+".jsonl")


def coverage(path):
    header, rows = load_grids(path)
    signature = tuple(header[k] for k in ("sha256", "frames", "stride", "fps"))
    direct = carried = stickers = registered = 0
    for row in rows:
        faces = row["faces"]
        direct += sum(not f.get("projected") for f in faces) >= 2
        projected = any(f.get("projected") for f in faces)
        carried += projected
        if len(faces) >= 2 and not projected:
            sample, _, fits = observation(measured_faces(row))
            registered += len(fits) == 1 and sample["visible"] >= 10
        stickers += sum(9-f["stickers"].count("?") for f in faces)
    return signature, dict(frames=len(rows), two_direct=direct, registered=int(registered),
                           projected=carried, labels=stickers)


def score(clip, path, counts, paths):
    result = check(clip, path, estimate=True, paths=paths, quiet=True)
    return dict(counts, logged=result["logged"], locked=int(result["grip_frame"] is not None),
                rescans=int(result["rescan_frame"] is not None),
                updates=result["updates"], verified=result["matched_updates"],
                failed_clips=int(result["first_unmatched_frame"] is not None),
                through=result["through_turn"], exact_prefix=result["exact_prefix"],
                gaps=len(result["layout_recoveries"]), recovered_paths=result["recovered_paths"])


def compare(root, baseline, candidate, *, same_tracker=False):
    reports = {}
    for clip, before, after in pairs(root, baseline, candidate):
        sig, counts = coverage(before)
        other, current = coverage(after)
        if sig != other:
            raise ValueError("Expected identical video, length, stride and frame rate")
        a = score(clip, before, counts, same_tracker)
        b = score(clip, after, current, True)
        reports[clip.name] = dict(baseline=a, candidate=b)
    totals = {}
    for key in ("baseline", "candidate"):
        rows = [r[key] for r in reports.values()]
        totals[key] = {k: sum(row[k] for row in rows) for k in rows[0]}
    return dict(clips=reports, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local-data/cubed-v1/captures"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="Fail on any unmatched candidate update")
    parser.add_argument("--same-tracker", action="store_true", help="Use current move checks in both runs")
    args = parser.parse_args()
    report = compare(args.root, args.baseline, args.candidate, same_tracker=args.same_tracker)
    if args.output:
        with args.output.open("x") as dest:
            json.dump(report, dest, indent=2)
    print(json.dumps(report["totals"], indent=2))
    if args.strict and report["totals"]["candidate"]["failed_clips"]:
        raise SystemExit(1)
