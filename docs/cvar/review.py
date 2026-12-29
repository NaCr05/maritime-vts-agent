"""Summarize the limited-budget panels, with one vote per day/task/profile."""
import argparse
from collections import Counter, defaultdict
import csv
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def groups(folder, name, column, task):
    by = defaultdict(list)
    with (folder / name).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["profile"] != "open" and (task is None or row["task"] == task):
                by[row[column]].append(row)
    return by


def panels(folder, task):
    print("\n", task or "both", "equal weight per limited panel")
    costs = ("loss", "fnr", "fpr", "delay_minutes", "queries", "query_cost", "cvar")
    counts = ("feasible", "guard", "safe", "feasible_runs", "guard_runs", "safe_runs")
    print("policy", *costs, *counts)
    block = groups(folder, "summary.csv", "policy", task)
    for policy, rows in block.items():
        print(policy, *(f"{mean(float(r[k]) for r in rows):.6f}" for k in costs),
              *(sum(int(r[k]) for r in rows) for k in counts))
    ref = {(r["day"], r["task"], r["profile"]): r for r in block["residual"]}
    excess = Counter()
    for row in block["task_cvar"]:
        other = ref[row["day"], row["task"], row["profile"]]
        for key, cap in zip(("fpr", "delay_minutes", "queries"), ("fpr_cap", "delay_cap", "query_cap")):
            excess[key] += int(float(row[key]) > float(row[cap]))
        excess["fnr"] += int(not int(row["guard"]))
        excess["cvar"] += int(float(row["cvar"]) > float(other["cvar"]))
    print("Overlapping excess counts at published precision", dict(excess))

    print("baseline lower_loss lower_fnr lower_delay lower_fnr_and_delay "
          "lower_all all_intervals_positive joint_runs passed")
    for name, rows in groups(folder, "paired.csv", "baseline", task).items():
        signs = [[float(r["delta_" + k]) > 0 for k in ("loss", "fnr", "delay_minutes")] for r in rows]
        bounds = [all(float(r[k + "_lo"]) > 0 for k in ("loss", "fnr", "delay")) for r in rows]
        joint = [int(r["joint_wins"]) for r in rows]
        stable = sum(x and y == 15 for x, y in zip(bounds, joint))
        print(name, *map(sum, zip(*signs)), sum(all(s[1:]) for s in signs),
              sum(map(all, signs)), sum(bounds), sum(joint), stable)


def prediction(folder, task):
    rows = [r for values in groups(folder, "returns.csv", "profile", task).values() for r in values]
    n = sum(int(r["events"]) for r in rows)
    print(n, "paired training-objective grant probes")
    if n:
        for head in ("raw", "task"):
            mae, mse, sign = [sum(int(r["events"]) * float(r[head + "_" + k])
                                  for r in rows if int(r["events"])) / n
                              for k in ("mae", "mse", "sign")]
            print(head, f"MAE={mae:.6f} RMSE={sqrt(mse):.6f} sign={sign:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    for task in (None, "slow", "sparse"):
        panels(args.folder, task)
        prediction(args.folder, task)
