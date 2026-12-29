"""Review exchange results with the standard library, without training or AIS inputs."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PROFILES = ("tight", "medium")
FIELDS = ("loss", "fnr", "fpr", "delay_minutes", "queries")
RUNS = 15
INITIAL = ("2026-07-05", "2026-07-11", "2026-07-16", "2026-07-27",
           "2026-08-04", "2026-08-09", "2026-08-15", "2026-08-26",
           "2026-09-04", "2026-09-06", "2026-09-15", "2026-09-26")
APPENDED = ("2026-09-27", "2026-09-28", "2026-09-30")
SPLIT_CONTROLS = ("joint", "myopic", "risk_sl")


def read(folder, name, dimensions, names):
    key = "policy" if name == "summary" else "baseline"
    expected = set(product(*dimensions, names))
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        entry = row["day"], row["task"], row["profile"], row[key]
        if entry not in expected:
            raise ValueError(f"Unexpected or duplicate {name} row {entry}")
        expected.remove(entry)
    if expected:
        raise ValueError(f"Incomplete {name} table")
    return rows


def weighted(rows, key):
    """Pool windows across panels with the relevant denominator for each rate."""
    def count(r):
        n, positives = int(r["cases"]), int(r["positives"])
        return positives if key == "fnr" else n - positives if key == "fpr" else n

    return sum(float(r[key]) * count(r) for r in rows) / sum(map(count, rows))


def stable(row):
    """Require paired gains for both error rates and preservation of all three costs."""
    return (row["profile"] != "open" and int(row["joint_wins"]) == int(row["runs"]) == RUNS
            and min(float(row[k + "_lo"]) for k in ("fnr", "fpr")) > 0
            and min(float(row[k + "_lo"]) for k in ("loss", "delay", "query")) >= 0)


def rate(wins, total):
    return f"{wins}/{total} ({wins / total:.1%})"


def averages(rows, fields, prefix=""):
    return " ".join(f"{mean(float(r[prefix + key]) for r in rows):.6f}" for key in fields)


def aggregate(rows):
    safe = sum(int(r["safe"]) for r in rows)
    safe_runs = sum(int(r["safe_runs"]) for r in rows)
    return (averages(rows, (*FIELDS, "query_cost", "cvar")), rate(safe, len(rows)),
            rate(safe_runs, RUNS * len(rows)))


def comparison(rows):
    # A panel can have lower mean error rates without winning the same matched runs.
    lower = sum(float(r["delta_fnr"]) > 0 and float(r["delta_fpr"]) > 0 for r in rows)
    wins = sum(int(r["joint_wins"]) for r in rows)
    strict = sum(map(stable, rows))
    return (f"{averages(rows, FIELDS, 'delta_')}  both lower {lower}/{len(rows)}  "
            f"joint runs {rate(wins, RUNS * len(rows))}  strict panels {rate(strict, len(rows))}")


def primary_counts(rows, days, primary):
    selected = [r for r in rows if r["baseline"] in primary]
    passed = sum(map(stable, selected))
    passed_days = sum(all(stable(r) for r in selected if r["day"] == day) for day in days)
    print("Primary strict comparisons", rate(passed, len(selected)))
    print("Days passing every primary comparison", rate(passed_days, len(days)))
    return passed == len(selected)


def split_review(paired, primary):
    """Show both chronological cohorts. Membership never depends on scores."""
    print("Three dates were appended before evaluation to increase the sample after vessel deduplication.")
    print("Keep all 15 dates regardless of the outcomes. The split reports are descriptive.")
    for label, days in (("Initial 12 dates", INITIAL), ("Appended 3 dates", APPENDED)):
        print(label, *days)
        rows = [r for r in paired if r["day"] in days]
        for name in SPLIT_CONTROLS:
            print(name, comparison([r for r in rows if r["baseline"] == name]))
        primary_counts(rows, days, primary)


def main(folder, daily=False):
    lock = folder / "lock.json"
    spec = json.loads((lock if lock.is_file() else ROOT / "lock.json").read_text(encoding="utf-8"))
    days, tasks, policies = spec["dates"], spec["tasks"], spec["policies"]
    if tuple(days) != INITIAL + APPENDED:
        raise ValueError("Expected the original twelve dates followed by the three appended dates")
    controls, focal = policies[:-1], policies[-1]
    primary = set(spec["primary"])
    if (not primary or not primary.issubset(controls) or focal != "exchange"
            or not set(SPLIT_CONTROLS).issubset(controls)):
        raise ValueError("Invalid primary comparisons")
    dimensions = days, tasks, (*PROFILES, "open")
    summary = read(folder, "summary", dimensions, policies)
    paired = read(folder, "paired", dimensions, controls)
    for row in paired:
        if row["policy"] != focal or int(row["runs"]) != RUNS:
            raise ValueError("Unexpected focal policy or run count")
        if row["profile"] == "open" and (row["joint_wins"] or int(row["ties"]) != RUNS
                                       or any(float(row["delta_" + k]) for k in FIELDS)):
            raise ValueError("Mismatched open replay")
    summary = [r for r in summary if r["profile"] != "open"]
    paired = [r for r in paired if r["profile"] != "open"]
    print(f"{len(days)} dates, {len(summary) // len(policies)} limited panels, "
          "equal weight per date, task and profile. Open ties excluded.")
    print("Loss FNR FPR delay_minutes queries query_cost CVaR90   safe panels   safe runs")
    for name in policies:
        rows = [r for r in summary if r["policy"] == name]
        print(name, *aggregate(rows))
    print("Window-weighted loss FNR FPR delay_minutes queries")
    for name in policies:
        rows = [r for r in summary if r["policy"] == name]
        print(name, " ".join(f"{weighted(rows, key):.6f}" for key in FIELDS))

    print("Control minus exchange, positive means lower loss FNR FPR delay_minutes queries.")
    print("Strict panels require 15/15 joint wins and the five lower-bound checks.")
    print("All limited panels")
    for name in controls:
        print(name, comparison([r for r in paired if r["baseline"] == name]))
    print("Daily strict pass (+) or fail (-) in order", *days)
    for task, profile in product(tasks, PROFILES):
        print(task, profile)
        current = [r for r in summary if (r["task"], r["profile"], r["policy"]) == (task, profile, focal)]
        print(focal, "absolute means and safety", *aggregate(current))
        block = [r for r in paired if r["task"] == task and r["profile"] == profile]
        for name in controls:
            by_day = {r["day"]: r for r in block if r["baseline"] == name}
            rows = [by_day[day] for day in days]
            print(name, comparison(rows), "".join("+" if stable(r) else "-" for r in rows))
            if daily:
                for r in rows:
                    print(" ", r["day"], comparison([r]))

    split_review(paired, primary)
    print("All 15 dates")
    passed = primary_counts(paired, days, primary)
    print("Overall stable advantage", "yes" if passed else "no")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT, help="Directory with summary.csv and paired.csv")
    parser.add_argument("--daily", action="store_true", help="Print per-date contrasts as well as block means")
    args = parser.parse_args()
    main(args.folder, args.daily)
