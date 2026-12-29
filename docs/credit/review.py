"""Report panel means and pooled counterfactual diagnostics from the release CSVs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def average(rows, key):
    return mean(float(r[key]) for r in rows)


def weighted(rows, key):
    """Sensitivity to different panel sizes, with class-specific denominators."""
    def count(r):
        n, pos = int(r["cases"]), int(r["positives"])
        return pos if key == "fnr" else n - pos if key == "fpr" else n

    return sum(float(r[key]) * count(r) for r in rows) / sum(map(count, rows))


def aggregate(rows):
    fields = ("loss", "fnr", "fpr", "delay_minutes", "queries", "query_cost", "cvar")
    values = " ".join(f"{average(rows, k):.6f}" for k in fields)
    counts = [sum(int(row[k]) for row in rows)
              for k in ("feasible", "guard", "safe", "feasible_runs", "guard_runs", "safe_runs")]
    return values, counts


def stable(r):
    return (int(r["joint_wins"]) == int(r["runs"]) == 15
            and min(float(r[k + "_lo"]) for k in ("loss", "delay", "query")) >= 0
            and min(float(r[k + "_lo"]) for k in ("fnr", "fpr")) > 0)


def diagnostics(rows):
    n = sum(int(r["events"]) for r in rows)
    result = dict(events=n)
    for k in ("peer_changes", "future_changes"):
        result[k] = sum(int(r[k]) for r in rows)
    for k in rows[0]:
        if k.endswith("_mae"):
            result[k] = round(sum(int(r["events"]) * float(r[k]) for r in rows) / n, 6)
    return result


def gains(rows):
    a = [r for r in rows if float(r["delta_fnr"]) > 0 and float(r["delta_fpr"]) > 0]
    b = [r for r in a if min(float(r["delta_" + k]) for k in ("delay_minutes", "queries")) >= 0]
    c = [r for r in b if float(r["delta_loss"]) >= 0]
    return [len(a), len(b), len(c), sum(int(r["joint_wins"]) for r in rows), sum(map(stable, rows))]


def main(folder):
    spec = json.loads((ROOT / "lock.json").read_text(encoding="utf-8"))
    summary = [r for r in read(folder, "summary") if r["profile"] != "open"]
    paired = [r for r in read(folder, "paired") if r["profile"] != "open"]
    probes = read(folder, "effects")
    print("Loss FNR FPR delay queries fees CVaR90 [feasible guard safe, panels then runs]")
    for task in ("both", *spec["tasks"]):
        print(task)
        for name in spec["policies"]:
            rows = [r for r in summary if r["policy"] == name and task in ("both", r["task"])]
            print(name, *aggregate(rows))
        print("Probes", diagnostics([r for r in probes if task in ("both", r["task"])]))

    print("Panel gains and positive lower bounds in loss/FNR/FPR/delay/query order")
    print("Final counts: both rates lower, also resources preserved, also loss preserved, "
          "joint wins in 300 runs, stable panels")
    for name in spec["policies"][:-1]:
        rows = [r for r in paired if r["baseline"] == name]
        wins = [sum(float(r["delta_" + k]) > 0 for r in rows)
                for k in ("loss", "fnr", "fpr", "delay_minutes", "queries")]
        bounds = [sum(float(r[k + "_lo"]) > 0 for r in rows)
                  for k in ("loss", "fnr", "fpr", "delay", "query")]
        print(name, wins, bounds, gains(rows))
    primary = [r for r in paired if r["baseline"] in spec["primary"]]
    print("Primary", sum(map(stable, primary)), "/", len(primary))
    print("Window-weighted loss, FNR, FPR, delay and query frequency")
    for name in ("deadline", "one_stage", "myopic", "joint"):
        rows = [r for r in summary if r["policy"] == name]
        print(name, *[round(weighted(rows, k), 6)
                      for k in ("loss", "fnr", "fpr", "delay_minutes", "queries")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    main(parser.parse_args().folder)
