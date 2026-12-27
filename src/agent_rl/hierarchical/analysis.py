"""Describe variation across policy fits and failure schedules and select UI examples."""
from collections import defaultdict
import csv
import json
from pathlib import Path

from ..hybrid.metrics import write_csv


def stability(records):
    """Count paired directions before pooling. These are not independent samples."""
    blocks = defaultdict(dict)
    for row in records:
        if row["tape"] != "pooled":
            keys = tuple(row[k] for k in ("split", "budget", "failure", "seed", "tape"))
            blocks[keys][row["policy"]] = float(row["certified"])
    deltas = defaultdict(list)
    for (split, budget, probability, _, _), scores in blocks.items():
        for method, count in scores.items():
            if method != "hrl":
                deltas[split, budget, probability, method].append(scores["hrl"] - count)
    for (split, budget, probability, method), differences in sorted(deltas.items()):
        yield dict(split=split, budget=budget, failure=probability, baseline=method,
                   runs=len(differences), wins=sum(d > 0 for d in differences),
                   losses=sum(d < 0 for d in differences), ties=differences.count(0),
                   min_delta=min(differences), max_delta=max(differences))


def select(directories):
    """Pick contrasting trajectories after evaluation, never average these as a test set."""
    pairs = defaultdict(dict)
    for path in directories:
        with (Path(path) / "traces.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if (row["split"] in ("summer", "winter", "pacific") and row["seed"] == 0
                        and row["tape"] == 29 and row["failure"] == 0.2
                        and row["policy"] in ("hrl", "manager_sl")):
                    pairs[row["budget"], row["vessel"]][row["policy"]] = row
    selected, seen = [], set()
    for direction in (1, -1, 0):
        choices = []
        for (budget, vessel), pair in pairs.items():
            a, b = pair["hrl"], pair["manager_sl"]
            if vessel in seen or a["certified"] - b["certified"] != direction:
                continue
            route = a["route"]
            labels = {o[0] for o in route}
            score = (a["split"] == "summer", budget, len(labels), len({o[1] for o in route}),
                     a["certified"], -int(vessel))
            choices.append((score, a, b))
        if choices:
            _, a, b = max(choices, key=lambda x: x[0])
            selected.extend([a, b])
            seen.add(a["vessel"])
    return selected


def export(directories, destination):
    with (destination / "seeds.csv").open(encoding="utf-8", newline="") as stream:
        comparisons = list(stability(csv.DictReader(stream)))
    with (destination / "stability.csv").open("x", encoding="utf-8", newline="") as stream:
        write_csv(stream, comparisons)
    examples = select(directories)
    with (destination / "examples.json").open("x", encoding="utf-8") as stream:
        json.dump(examples, stream, indent=2)
        stream.write("\n")
