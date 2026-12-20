"""Command line interface for offline CubeAlong experiments."""

import argparse
import json
import subprocess
import sys

from .demo import generate
from .evaluate import evaluate, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Generate and evaluate four local clips")
    run = commands.add_parser("replay", help="Evaluate a labeled JSON manifest")
    run.add_argument("manifest")
    for p in (demo, run):
        p.add_argument("--json", action="store_true", help="Print full report to stdout")
    inspect = commands.add_parser("inspect", help="Check timing of an unlabeled video")
    inspect.add_argument("video")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            print(json.dumps(replay(args.video)[0], indent=2))
            return
        if args.command == "demo":
            manifest = generate()
            print(f"Demo saved in {manifest}", file=sys.stderr)
        else:
            manifest = args.manifest
        report = evaluate(manifest)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"{'Angle':16} Clips  Hits  Misses  Extra  Pauses  Recoveries  Median delay")
    for name, data in [*report["angles"].items(), ("All", report["total"])]:
        delay = data["median_delay_ms"]
        label = "n/a" if delay is None else f"{delay:g} ms"
        print(f"{name:16} {data['clips']:5} {data['matched']:5} {data['missed']:7} "
              f"{data['extra']:6} {data['pauses']:7} {data['recoveries']:11} {label:>13}")


if __name__ == "__main__":
    main()
