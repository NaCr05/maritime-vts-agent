"""Verify raw denominators, actual costs and dated comparisons offline."""
import argparse
from itertools import product
from pathlib import Path

from docs.preference.verify import compare
from docs.utility import breakdown
from src.agent_rl.stream.env import target
from src.agent_rl.utility import benchmark as b, calibrate as c, data, metrics as m


def records(folder=b.ROOT):
    rows = []
    for z,t,p in product(m.MODES,m.TASKS,m.PROFILES):
        batch = b.previous.read_rows(folder/f"runs-{z}-{t}-{p}.csv")
        if any((r["mode"],r["task"],r["profile"]) != (z,t,p) for r in batch):
            raise ValueError("Invalid scenario partition")
        rows.extend(batch)
    return rows


def population(rows,days):
    support = {}
    totals = {}
    for date,mode in product(days,m.MODES):
        arrivals = data.load(date,mode)
        n = sum(a.scored for a in arrivals)
        for t in m.TASKS:
            y = [r for r in arrivals if target(r.minutes,t)]
            support[date,mode,t] = (len(arrivals), n, len(y), sum(r.scored for r in y))
        a,v = totals.get(mode,(0,0))
        totals[mode] = a+len(arrivals),v+n
    for r in rows:
        key = r["day"], r["mode"], r["task"]
        assert tuple(r[k] for k in ("full_n","n","full_positive","positive")) == support[key]
        assert r["quota"] == r["queries"] == r["full_n"] // m.PROFILES[r["profile"]]
        assert 0 <= r["failures"] <= r["queries"] and 0 <= r["scored_queries"] <= r["queries"]
        assert 0 <= r["immediate_miss"] <= min(r["immediate_pos"],r["miss"])
        assert 0 <= r["immediate_pos"] <= min(r["positive"],r["immediate"])
        assert r["immediate"] <= min(r["n"],r["full_immediate"])
        assert 0 <= r["roc_threshold"] <= 1 and 0 <= r["roc_tie"] <= 1
    return totals


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    fitted = b.check_lock()
    compare(fitted[1],c.fit(fitted[0]))
    audit = b.Audit() if paths else None
    for validation in (True, False):
        if validation:
            days,seeds,tapes = b.split.VALID,b.SEEDS,b.VALID_TAPES
            rows = b.previous.read_rows(b.ROOT/"validation.csv")
            report = b.ROOT/"validation.json"
            draws = m.DRAWS
        else:
            days,seeds,tapes = ((b.split.VALID[:2],b.SEEDS[:1],b.TAPES[:2]) if smoke else
                                (b.DAYS,b.SEEDS,b.TAPES))
            rows = records(folder)
            report = folder/"report.json"
            draws = 100 if smoke else m.DRAWS
        totals = population(rows,days)
        compare(b._read(report),m.summarize(rows,days,seeds,tapes,draws))
        if not validation:
            compare(b._read(folder/"breakdown.json"),breakdown.evaluate(rows,days,seeds,tapes,draws))
        if paths:
            keys = ("mode","day","task","profile","seed","tape","policy")
            expected = {tuple(r[k] for k in keys):r for r in rows}
            for d,z in product(days,m.MODES):
                group = c.panel(d,z,fitted[0])
                for r in b.evaluate(group,d,z,fitted,seeds,tapes,audit):
                    compare(expected.pop(tuple(r[k] for k in keys)),r)
                print("Verified paths",d,z,audit.count,flush=True)
            assert not expected
    return totals,len(rows)//len(m.POLICIES),len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--paths",action="store_true")
    a = parser.parse_args()
    print("Verified",verify(a.results,smoke=a.smoke,paths=a.paths))
