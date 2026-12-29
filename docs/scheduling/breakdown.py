"""Descriptive four-setting means and per-month/seed sensitivity on frozen rows."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from docs.scheduling.verify import records
from src.agent_rl.scheduling import benchmark as b, data, metrics as m, train as t


def settings(rows):
    """Sum each denominator before dividing inside a task and budget pair."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["task"], row["profile"], row["policy"]].append(m.fraction(row))
    result = {}
    for policy in t.POLICIES:
        panels = []
        for task in t.TASKS:
            for profile in t.PROFILES:
                num, den = np.sum(buckets[task, profile, policy], axis=0)
                panels.append(num / den)
        result[policy] = m.fields(np.mean(panels, axis=0))
    return result


def changes(rows):
    summary = settings(rows)
    reference = summary["supervised"]
    return {p: {k: a[k] - reference[k] for k in reference}
            for p, a in summary.items() if p in ("safe", "robust", "mean", "myopic")}


def nested_checks(rows):
    """Post-hoc counts, progressively adding matched background protections."""
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("day", "task", "profile", "seed", "tape"))
        groups[key][row["policy"]] = row
    both = errors = delay = 0
    for policies in groups.values():
        x, y = policies["robust"], policies["supervised"]
        if x["ticks"] < y["ticks"] and x["roc_fp"] < y["roc_fp"] - 1e-10:
            both += 1
            if (x["roc_bg_fp"] <= y["roc_bg_fp"] + 1e-10
                    and x["roc_bg_tp"] >= y["roc_bg_tp"] - 1e-10):
                errors += 1
                if x["full_ticks"] - x["ticks"] <= y["full_ticks"] - y["ticks"]:
                    delay += 1
    return dict(groups=len(groups), fpr_and_delay=both, plus_background_errors=errors,
                plus_background_delay=delay)


def evaluate(folder=b.ROOT):
    rows = records(folder)
    locked = b.read_lock()[-1]
    report = m.summarize(rows, data.DAYS, t.SEEDS, t.TAPES, locked)
    summary = settings(rows)
    calls = {}
    for a in t.POLICIES:
        v = [r for r in rows if r["policy"] == a]
        spent = sum(r["queries"] for r in v)
        new = sum(r["scored_queries"] for r in v)
        calls[a] = dict(spent=spent, new=new, background=spent-new,
                        denied=sum(r["denied"] for r in v))
        for key, value in summary[a].items():
            expected = np.mean([p["summary"][a][key] for p in report["panels"]])
            assert np.isclose(value, expected, atol=1e-10, rtol=0)
    assert len({r["spent"] for r in calls.values()}) == 1
    monthly = {month: changes([r for r in rows if r["day"][:7] == month])
               for month in sorted(set(day[:7] for day in data.DAYS))}
    seeds = {str(s): changes([r for r in rows if r["seed"] == s]) for s in t.SEEDS}
    return dict(summary=summary, calls=calls, month=monthly, seed=seeds,
                diagnostic=nested_checks(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b.write(args.output, evaluate(args.results))
