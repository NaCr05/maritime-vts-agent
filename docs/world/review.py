"""Recompute descriptive aggregates from the published tables without retraining."""
import argparse
from collections import Counter
import csv
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def groups(filename, key, task):
    result = {}
    with (ROOT / filename).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["profile"] == "open" or (task and row["task"] != task):
                continue
            result.setdefault(row[key], []).append(row)
    return result


def report(task=None):
    print("\n", task or "both", "equal weight per date, task and limited profile")
    cols = ("loss", "fnr", "fpr", "delay_minutes", "queries", "query_cost")
    print("policy", *cols, "feasible_panels feasible_runs")
    for name, rows in groups("summary.csv", "policy", task).items():
        avg = [mean(float(r[k]) for r in rows) for k in cols]
        print(name, *(f"{x:.6f}" for x in avg),
              sum(int(r["feasible"]) for r in rows), sum(int(r["feasible_runs"]) for r in rows))

    print("baseline lower_loss lower_fnr both_positive_bounds all_joint stable joint_runs")
    for name, rows in groups("paired.csv", "baseline", task).items():
        bounds = [min(float(r["loss_lo"]), float(r["fnr_lo"])) > 0 for r in rows]
        joint = [int(r["joint_wins"]) == int(r["runs"]) for r in rows]
        print(name, sum(float(r["delta_loss"]) > 0 for r in rows),
              sum(float(r["delta_fnr"]) > 0 for r in rows), sum(bounds), sum(joint),
              sum(a and b for a, b in zip(bounds, joint)), sum(int(r["joint_wins"]) for r in rows))

    rows = groups("forecast.csv", "policy", task)["world_crl"]
    events = sum(int(r["events"]) for r in rows)
    print(events, "paired forecast opportunities")
    if events:
        for key in ("action_brier", "pooled_brier", "action_mae", "pooled_mae"):
            print(key, sum(int(r["events"]) * float(r[key]) for r in rows if int(r["events"])) / events)


def changes(path):
    """Count matched policy changes in the optional local trajectory log."""
    comparisons = ("myopic", "exogenous")
    counts = {k: Counter() for k in comparisons}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        indexes = itemgetter(*(header.index(k) for k in ("path", "queries", "alert", "tick")))
        for key, run in groupby(rows, itemgetter(0, 1, 2, 4, 5)):
            if key[2] == "open":
                continue
            panel = {name: {r[7]: indexes(r) for r in group}
                     for name, group in groupby(run, itemgetter(3))
                     if name in (*comparisons, "world_crl")}
            for name, count in counts.items():
                if panel[name].keys() != panel["world_crl"].keys():
                    raise ValueError("Mismatched vessel IDs")
                for vessel, actions in panel[name].items():
                    count["pairs"] += 1
                    for label, a, b in zip(("path", "queries", "alert", "tick"), actions,
                                           panel["world_crl"][vessel]):
                        count[label] += int(a != b)
    for name, count in counts.items():
        print(name, "vs world_crl", dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    args = parser.parse_args()
    for selection in (None, "slow", "sparse"):
        report(selection)
    if args.paths:
        changes(args.paths)
