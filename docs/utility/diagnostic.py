"""Repeat the last known all-alert failure separately from the new evaluation."""
import argparse
from pathlib import Path

import numpy as np

from docs.preference.verify import compare
from src.agent_rl.utility import benchmark as b, calibrate as c, metrics as m

SCENARIO = ("rush","sparse","tight")


def historical():
    models = b.check_lock()
    prior = b.previous
    old = prior.read_rows(prior.ROOT / "runs-rush-sparse-tight.csv")
    index = {(r["day"],r["seed"],r["tape"],r["policy"]):r for r in old}
    rows = []
    auditor = b.Audit()
    z,t,p = SCENARIO
    for date in prior.DAYS:
        records = prior.data.load(date,z)
        day = c.traffic.prepare(records)
        base = c.encoder.encode(day,models[0][0])
        group = c.Panel(base,
                        dict(dual=c.temporal.predict(records,day,models[0][-1]),
                             plain=c.temporal.predict(records,day,models[0][-1],zone=False),
                             gru=base.forecasts[:,:,:2].round(7)))
        for row in b.evaluate(group,date,z,models,b.SEEDS,b.TAPES,auditor):
            if (row["task"],row["profile"]) != (t,p):
                continue
            if row["policy"] in ("erm","adaptive","prior_rl"):
                key = "rl" if row["policy"] == "prior_rl" else row["policy"]
                compare(index[date,row["seed"],row["tape"],key],dict(row,policy=key))
            rows.append(row)
        print("Previously examined",date,len(rows),flush=True)
    summary = {}
    for a in m.POLICIES:
        cell = [r for r in rows if r["policy"] == a]
        num,den = np.sum([m.fraction(r) for r in cell],axis=0)
        summary[a] = m.prior.fields(num/den)
    return dict(dates=list(prior.DAYS),mode=z,task=t,profile=p,summary=summary,
                prior_report=b.digest(prior.ROOT/"report.json"),freeze=b.digest(b.ROOT/"lock.json"),
                distinct_schedules_all_scenarios=auditor.count,selected_runs=len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    b.write(args.output,historical())
