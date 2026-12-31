"""Paired macro contrasts, early misses and robustness slices. Descriptive only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from docs.belief.verify import records
from src.agent_rl.belief import benchmark as b, metrics as m
from src.agent_rl.scheduling.metrics import bootstrap, fields


def evaluate(folder=b.ROOT):
    rows = records(folder)
    seeds, tapes = b.SEEDS, b.TAPES
    report = b.read(folder / "report.json")
    weights = bootstrap(len(b.DAYS),m.DRAWS)
    results = {}
    for mode in m.MODES:
        items = [r for r in rows if r["mode"] == mode]
        idx = {(r["task"],r["profile"],r["policy"],r["day"],r["seed"],r["tape"]):m.fraction(r)
               for r in items}
        if len(idx) != len(items):
            raise ValueError("Duplicate row")
        panels = [v for v in report["panels"] if v["mode"] == mode]
        values, draws, detail, arrays = {}, {}, {}, {}
        for arm in m.POLICIES:
            a = np.array([[[[idx[t,p,arm,d,s,h] for h in tapes] for s in seeds] for d in b.DAYS]
                          for t,p in product(m.TASKS,m.PROFILES)])
            arrays[arm] = a
            daily = a.sum((2,3))
            totals = daily.sum(1)
            values[arm] = fields((totals[:,0]/totals[:,1]).mean(0))
            for f in m.FIELDS:
                assert abs(values[arm][f]-np.mean([p["summary"][arm][f] for p in panels])) < 1e-10
            draws[arm] = np.mean([(weights@v[:,0])/(weights@v[:,1]) for v in daily],axis=0)
            cell = [r for r in items if r["policy"] == arm]
            detail[arm] = {k: sum(r[k] for r in cell) for k in (
                "n","positive","full_n","full_positive","immediate","full_immediate",
                "immediate_miss","immediate_pos","queries","scored_queries","failures",
                "denied","information","ticks","full_ticks")}
        if len(set(v["queries"] for v in detail.values())) != 1:
            raise ValueError("Unequal spend")
        contrasts = []
        for arm, ref in m.PAIRS:
            delta = {f: values[arm][f]-values[ref][f] for f in m.FIELDS}
            ci = fields(np.quantile(draws[arm]-draws[ref],[.025,.975],axis=0).T)
            contrasts.append(dict(candidate=arm,control=ref,delta=delta,ci95=ci))

        def slice_summary(days, starts):
            subset = {}
            for arm in ("adaptive","rl"):
                cell = arrays[arm][:,days][:,:,starts].sum((1,2,3))
                subset[arm] = fields((cell[:,0]/cell[:,1]).mean(0))
            return subset

        months = {key: slice_summary([i for i,d in enumerate(b.DAYS) if d[:7]==key],slice(None))
                  for key in sorted(set(d[:7] for d in b.DAYS))}
        starts = {str(s): slice_summary(slice(None),[i]) for i,s in enumerate(seeds)}
        results[mode] = dict(summary=values, contrasts=contrasts, counts=detail, month=months,seed=starts)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    b.write(args.output,evaluate(args.results))
