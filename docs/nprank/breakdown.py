"""Additional path and subgroup diagnostics on the locked evaluation only."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from docs.nprank.verify import records
from src.agent_rl.nprank import benchmark as b, metrics as m
from src.agent_rl.scheduling.metrics import bootstrap, fields

KEYS = ("queries", "scored_queries", "shifted_queries", "earlier", "later", "full_earlier",
        "full_later", "denied", "ticks", "full_ticks", "n", "full_n", "failures")


def rates(rows):
    counts = defaultdict(list)
    for r in rows:
        counts[r["task"], r["profile"], r["policy"]].append(m.fraction(r))
    out = {}
    for policy in m.POLICIES:
        values = []
        for a, p in product(m.TASKS, m.PROFILES):
            num, den = np.sum(counts[a, p, policy], axis=0)
            values.append(num/den)
        out[policy] = fields(np.mean(values, axis=0))
    return out


def decomposition(rows, days, draws):
    """Share UTC-day multipliers across tasks, profiles and all four reruns."""
    weights = bootstrap(len(days), draws)
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["task"], r["profile"], r["policy"], r["day"]].append(m.fraction(r))

    def cells(arm):
        out = []
        for task, p in product(m.TASKS, m.PROFILES):
            totals = np.array([np.sum(by_cell[task, p, arm, d], axis=0) for d in days])
            out.append((weights @ totals[:,0]) / (weights @ totals[:,1]))
        return np.mean(out, axis=0)

    q, s, j, base = (cells(a) for a in ("query", "stop", "joint", "np"))
    values = rates(rows)

    def terms(q, s, j, base):
        return dict(query=((q-base)+(j-s))/2, stop=((s-base)+(j-q))/2,
                    interaction=j-q-s+base, joint=j-base)
    raw = terms(*(np.array([values[a][f] for f in m.FIELDS])
                  for a in ("query","stop","joint","np")))
    samples = terms(q,s,j,base)
    return {k: dict(delta=fields(v), ci95=fields(np.quantile(samples[k], [.025,.975], axis=0).T))
            for k,v in raw.items()}


def evaluate(folder=b.ROOT):
    rows = records(folder)
    _, choices = b.read_lock()
    report = m.summarize(rows, b.DAYS, b.SEEDS, b.TAPES, choices)
    summary = rates(rows)
    calls, groups = defaultdict(Counter), defaultdict(dict)
    for r in rows:
        calls[r["policy"]].update({k:r[k] for k in KEYS})
        key = tuple(r[k] for k in ("task","profile","day","seed","tape"))
        groups[key][r["policy"]] = r
    assert len({item["queries"] for item in calls.values()}) == 1
    for a in m.POLICIES:
        for k in m.FIELDS:
            assert abs(summary[a][k] - np.mean([p["summary"][a][k] for p in report["panels"]])) < 1e-9

    checks = {}
    for arm in ("query", "stop", "joint", "guard"):
        both = errors = delay = fixed = 0
        for g in groups.values():
            x, y = g[arm], g["np"]
            a, d = m.fraction(x)
            c, _ = m.fraction(y)
            delta = fields((a-c)/d)
            result = m.passes(delta)
            if result["fpr"] and result["delay"]:
                both += 1
                if delta["bg_fpr"] <= 1e-12 and delta["bg_fnr"] <= 1e-12:
                    errors += 1
                if result["background"]:
                    delay += 1
                if result["joint"]:
                    fixed += 1
        checks[arm] = dict(groups=len(groups), both=both, plus_background_errors=errors,
                           plus_background_delay=delay, full=fixed)
    return dict(summary=summary, counts=calls, diagnostic=checks,
                decomposition=decomposition(rows, b.DAYS, m.DRAWS),
                month={month: rates([r for r in rows if r["day"][:7] == month])
                       for month in sorted({d[:7] for d in b.DAYS})},
                seed={str(s): rates([r for r in rows if r["seed"] == s]) for s in b.SEEDS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b.write(args.output, evaluate(args.results))
