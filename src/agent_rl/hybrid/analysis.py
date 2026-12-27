"""Compare paired joint tasks and export the four documented replay examples."""
import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import bootstrap, score, write_csv

# Illustrations chosen after evaluation, including both a win and a loss.
EXAMPLES = (
    ("staged", "joint", 10, 18419, "2019-03"),
    ("staged", "joint", 10, 18418, "2018-12"),
    ("joint", "joint", 12, 18344, "2016-11"),
    ("repeat", "anomaly", 8, 18352, "2020-10"),
)


def compare(rows, draws=10000):
    """Compare within policy. Do not treat two views of the same case as new data."""
    pairs = {}
    for row in rows:
        if row["goal"] in ("joint", "staged"):
            key = row["split"], row["budget"], tuple(row["vessels"]), row["month"]
            pair = pairs.setdefault(key, {})
            if row["goal"] in pair:
                raise ValueError("Duplicate joint case")
            pair[row["goal"]] = row
    buckets = {}
    for (split, budget, _, _), pair in pairs.items():
        if set(pair) != {"joint", "staged"}:
            raise ValueError("Missing joint or staged trace")
        a, b = pair["joint"], pair["staged"]
        if any(a[k] != b[k] for k in ("diagnostics", "fold", "group")):
            raise ValueError("Mismatched scope or evidence limits")
        for policy in a["traces"]:
            stages = [np.mean([score(t)[:2] for t in view["traces"][policy]], axis=0)
                      for view in (a, b)]
            buckets.setdefault((split, budget, policy), []).append((a["group"], *stages))
    results = []
    for (split, budget, policy), data in sorted(buckets.items()):
        groups = [g for g, _, _ in data]
        joint = np.array([a for _, a, _ in data])
        staged = np.array([b for _, _, b in data])
        delta = staged - joint
        lo, hi = bootstrap(groups, delta, draws)
        stats = {}
        for i, metric in enumerate(("coverage", "return")):
            stats["delta_" + metric] = round(float(delta[:, i].mean()), 6)
            stats[metric + "_lo"] = round(float(lo[i]), 6)
            stats[metric + "_hi"] = round(float(hi[i]), 6)
        results.append(dict(split=split, budget=budget, policy=policy, cases=len(data),
                            groups=len(set(groups)), joint=round(float(joint[:, 0].sum()), 4),
                            staged=round(float(staged[:, 0].sum()), 4), **stats))
    return results


def examples(rows):
    lookup = {(x["goal"], x["kind"], x["budget"], x["vessels"][0], x["month"]): x
              for x in rows if x["split"] == "grouped" and x["goal"] != "short"}
    result = []
    for key in EXAMPLES:
        row = lookup[key]
        result.append(dict(goal=row["goal"], kind=row["kind"], budget=row["budget"],
                           vessel=row["vessels"][0], month=row["month"],
                           policies={m: series[0] for m, series in row["traces"].items()}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of a complete default run")
    path = parser.parse_args().directory
    with (path / "traces.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    selected = examples(rows)
    comparisons = compare(rows)
    with (path / "decomposition.csv").open("x", encoding="utf-8", newline="") as stream:
        write_csv(stream, comparisons)
    with (path / "examples.json").open("x", encoding="utf-8") as stream:
        # Keep each action on its own line for readable diffs.
        text = json.dumps(selected, separators=(",", ":"))
        stream.write(text.replace('{"expert"', '\n{"expert"') + "\n")


if __name__ == "__main__":
    main()
