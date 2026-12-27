"""Run the frozen NOAA comparison. Only aggregate tables are checked in."""
import argparse
import json
from pathlib import Path

from . import benchmark as b
from .data import HELD_OUT, load


def settings(budget, smoke=False):
    seeds, episodes, paths = b.SEEDS, 500, 4
    splits, tapes = ("validation", *HELD_OUT), b.TEST_TAPES
    if smoke:
        splits, tapes = ("validation",), tapes[:1]
        seeds, episodes, paths = (0,), 10, 1
    return dict(budget=budget, seeds=seeds, episodes=episodes, paths=paths, tapes=tapes,
                splits=splits, smoke=smoke, training_failure=b.FAILURE, training_tape=b.TRAIN_TAPE)


def run(directory, budget, smoke=False):
    data = load()
    if smoke:
        data = {k: pairs[:15] for k, pairs in data.items()}
    config = settings(budget, smoke)
    seeds, episodes, paths = config["seeds"], config["episodes"], config["paths"]
    splits, tapes = config["splits"], config["tapes"]
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("Training staged baselines", budget, flush=True)
    previous = b.staged_baseline(data, seeds, episodes)
    print("Training joint policies, workers and managers", budget, flush=True)
    models = b.train(data, budget, seeds, paths)
    with (directory / "traces.jsonl").open("x", encoding="utf-8") as stream:
        for split in splits:
            print("Evaluating", split, budget, flush=True)
            for row in b.evaluate(data[split], split, budget, models, previous, seeds, tapes):
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
    print("Saved", directory, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=b.BUDGETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="exercise validation on a tiny training subset")
    args = parser.parse_args(argv)
    run(args.output, args.budget, args.smoke)


if __name__ == "__main__":
    main()
