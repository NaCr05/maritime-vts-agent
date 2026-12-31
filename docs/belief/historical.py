"""Repeat the old congestion failure as a diagnostic only, outside the new holdout."""
import argparse
from itertools import product
from pathlib import Path

from src.agent_rl.belief import benchmark as b, fit, metrics as m
from src.agent_rl.nprank import benchmark as legacy, data as history


def evaluate(auditor=None):
    models = b.read_lock()
    old = b.read(legacy.ROOT/"report.json")
    rows = []
    for d in legacy.DAYS:
        panel = fit.encoder.encode(fit.prior.prepare(history.load(d)), models[0])
        rows.extend(b.evaluate(panel,d,"rush",models,b.SEEDS,b.TAPES,auditor))
        print("Historical only",d,len(rows),flush=True)
    # These windows and flags were used to diagnose the original failure.
    # Different support from the new split. The previous numbers stay separate.
    summary = []
    for t,p in product(m.TASKS,m.PROFILES):
        subset = [r for r in rows if r["task"] == t and r["profile"] == p]
        ref = next(item for item in old["panels"] if (item["task"],item["profile"]) == (t,p))
        result = {}
        for name in m.POLICIES:
            cell = [r for r in subset if r["policy"] == name]
            assert len(cell) == len(legacy.DAYS)*len(b.SEEDS)*len(b.TAPES)
            support = {(r["day"],r["full_n"],r["n"],r["positive"],r["quota"]) for r in cell}
            assert support == {(r["day"],r["full_n"],r["n"],r["positive"],r["quota"]) for r in ref["daily"]}
            num, den = sum(m.fraction(r) for r in cell)
            result[name] = m.prior.fields(num/den)
        summary.append(dict(task=t,profile=p,old=ref["summary"]["np"],
                            old_rl=ref["summary"]["joint"], current=result))
    return dict(previous_sha256=b.digest(legacy.ROOT/"report.json"),
                source_sha256=b.digest(legacy.ROOT/"cases/blind.json"),
                freeze=b.digest(b.ROOT/"lock.json"),dates=list(legacy.DAYS),
                runs=len(rows),panels=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    audit = b.Audit() if args.audit else None
    b.write(args.output,evaluate(audit))
    if audit:
        print("Audited",audit.count,"historical schedules")
