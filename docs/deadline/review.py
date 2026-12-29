"""Summarize the locked primary comparisons without pooling tapes as new ships."""
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def aggregate(rows):
    def avg(key):
        return mean(float(row[key]) for row in rows)
    columns = ("loss", "fnr", "fpr", "delay_minutes", "queries", "query_cost", "cvar")
    scores = " ".join(f"{avg(key):.6f}" for key in columns)
    counts = [sum(int(row[k]) for row in rows)
              for k in ("feasible", "guard", "safe", "feasible_runs", "guard_runs", "safe_runs")]
    return scores, counts


def stable(pair):
    return (int(pair["joint_wins"]) == int(pair["runs"])
            and all(float(pair[k]) >= 0 for k in ("loss_lo", "fnr_lo"))
            and all(float(pair[k]) > 0 for k in ("delay_lo", "query_lo")))


def diagnostic(rows):
    def total(k):
        return sum(int(x[k]) for x in rows)

    def weighted(k, power=1):
        return sum(int(x["events"]) * float(x[k])**power for x in rows) / total("events")

    n, pos, bids, hits = map(total, ("events", "positive", "offers", "useful"))
    return dict(events=n, positive=pos, offers=bids, useful=hits,
                precision=hits / bids if bids else None, recall=hits / pos if pos else None,
                mae=weighted("mae"), rmse=sqrt(weighted("rmse", 2)),
                brier=weighted("brier") if rows[0]["brier"] else None,
                net_per_probe=sum(float(x["net"]) for x in rows) / n)


def main():
    spec = json.loads((ROOT / "lock.json").read_text(encoding="utf-8"))
    summary = [r for r in read("summary") if r["profile"] != "open"]
    paired = [r for r in read("paired") if r["profile"] != "open"]
    probes = read("gain")
    print("Loss FNR FPR delay queries fees CVaR90 [feasible guard safe, panels then runs]")
    for task in ("both", *spec["tasks"]):
        print(task)
        for name in spec["policies"]:
            rows = [r for r in summary if r["policy"] == name and task in ("both", r["task"])]
            print(name, *aggregate(rows))
        for name in ("direct", "two_stage"):
            rows = [r for r in probes if r["head"] == name and task in ("both", r["task"])]
            print(name, diagnostic(rows))

    print("Panel wins, positive lower bounds and paired-run wins in loss/FNR/delay/query order")
    for name in spec["policies"][:-1]:
        rows = [r for r in paired if r["baseline"] == name]
        wins = [sum(float(r["delta_" + k]) > 0 for r in rows)
                for k in ("loss", "fnr", "delay_minutes", "queries")]
        bounds = [sum(float(r[k + "_lo"]) > 0 for r in rows)
                  for k in ("loss", "fnr", "delay", "query")]
        runs = [sum(int(r[k + "_wins"]) for r in rows)
                for k in ("loss", "fnr", "delay", "query", "joint")]
        print(name, wins, bounds, runs, "stable", sum(map(stable, rows)), "/", len(rows))
    primary = [r for r in paired if r["baseline"] in spec["primary"]]
    print("Primary", sum(map(stable, primary)), "/", len(primary))
    for task in spec["tasks"]:
        for profile in ("tight", "medium"):
            fits = [f for f in spec["fits"] if f["task"] == task]
            print(task, profile, "selected", dict(Counter(f["selected"][profile] for f in fits)))


if __name__ == "__main__":
    main()
