"""Benchmarks train only on other vessels. Replay needs no model or training."""
import argparse
import json
from pathlib import Path
import sys

from src.ais_query import AISQuery
from ..multitool.data import load_tasks
from .benchmark import BUDGETS, Config, report, run, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("benchmark", help="train, evaluate and write local traces")
    train.add_argument("--goals", nargs="+", choices=tuple(BUDGETS), default=tuple(BUDGETS))
    train.add_argument("--splits", nargs="+", choices=("grouped", "2020"), default=("grouped", "2020"))
    train.add_argument("--seeds", nargs="+", type=int, default=tuple(range(5)))
    train.add_argument("--short-episodes", type=int, default=2000)
    train.add_argument("--long-episodes", type=int, default=500)
    train.add_argument("--tape-seed", type=int, default=17)
    train.add_argument("--failure", type=float, default=0.2)
    train.add_argument("--output", type=Path, required=True, help="new directory for this run")
    commands.add_parser("replay", help="verify a run").add_argument("output", type=Path)
    args = parser.parse_args(argv)
    path = args.output / "traces.jsonl"
    try:
        if args.command == "replay":
            config = Config(**json.loads((args.output / "config.json").read_text(encoding="utf-8")))
            with path.open(encoding="utf-8") as stream:
                count = verify((json.loads(line) for line in stream), load_tasks(), config)
            print(f"Verified {count} traces")
            return
        config = Config(tuple(args.goals), tuple(args.splits), tuple(args.seeds),
                        args.short_episodes, args.long_episodes, args.tape_seed, args.failure)
        args.output.mkdir(parents=True, exist_ok=False)
        rows, previous = [], None
        with path.open("x", encoding="utf-8") as stream:
            for row in run(AISQuery().load(), config):
                key = row["split"], row["goal"], row["budget"], row["fold"]
                if key != previous:
                    print(*key, file=sys.stderr, flush=True)
                    previous = key
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                rows.append(row)
        report(rows, args.output, config)
        print(f"Saved {len(rows)} question evaluations to {args.output}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
