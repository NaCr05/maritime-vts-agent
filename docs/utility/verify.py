"""Verify raw denominators, actual costs and dated comparisons offline."""
import argparse
from itertools import product
from pathlib import Path

from docs.preference.verify import compare
from docs.utility import blocks, breakdown, precision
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
        if "roc_threshold" in r:
            assert 0 <= r["roc_threshold"] <= 1 and 0 <= r["roc_tie"] <= 1
    return totals


def key(row):
    return tuple(row[k] for k in blocks.KEYS)


def unpack(rows, daily):
    """Check separate daily ledgers against every two-date summary."""
    remaining = {key(r):r for r in daily}
    assert len(remaining) == len(daily)
    for r in rows:
        if r["mode"] == "rush":
            parts = [remaining.pop(key(dict(r,day=date))) for date in r["day"].split("+")]
            counts = blocks.combine(*parts)
            compare(counts, {k:v for k,v in r.items() if not k.startswith("roc_")})
    assert not remaining
    return [r for r in rows if r["mode"] == "day"] + daily


def verify_revision():
    """Only the stress reporting accommodation changed after first decode."""
    original = b.ROOT/"lock-predecode.json"
    assert b.digest(original) == "a1275fe1d35bf5061bdf23632d0a7503d06ddbf06df1aac2665ff09e81964cb1"
    before, after = b._read(original), b._read(b.ROOT/"lock.json")
    for group,names in (("sources",("metrics.py","benchmark.py")),
                        ("audits",("blocks.py","breakdown.py"))):
        for name in names:
            before[group][name] = after[group][name]
    assert before == after


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    verify_revision()
    fitted = b.check_lock()
    proof = b.ROOT/"rounding.json"
    assert b.digest(proof) == "fbde353a5de78f00b620f9f9a28b563918be3018574df93b6ed4e21ae83e051b"
    native = precision.calibration(fitted[0],fitted[1],b._read(proof))
    compare(native,c.fit(fitted[0]))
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
        pooled = not (validation or smoke)
        if pooled:
            daily = b.previous.read_rows(folder/"rush-daily.csv")
            raw = unpack(rows,daily)
            summary, detail = blocks.summarize(rows,seeds,tapes)
        else:
            raw = rows
            summary = m.summarize(rows,days,seeds,tapes,draws)
            if not validation:
                detail = breakdown.evaluate(rows,days,seeds,tapes,draws)
        totals = population(raw,days)
        compare(b._read(report),summary)
        if not validation:
            compare(b._read(folder/"breakdown.json"),detail)
        if paths:
            expected = {key(r):r for r in rows}
            for d,z in product(days,("day",) if pooled else m.MODES):
                group = c.panel(d,z,fitted[0])
                for r in b.evaluate(group,d,z,fitted,seeds,tapes,audit):
                    compare(expected.pop(key(r)),r)
                print("Verified paths",d,z,audit.count,flush=True)
            if pooled:
                unpaired = {key(r):r for r in daily}
                for pair in blocks.PAIRS:
                    events,count,actual = blocks.batch((pair,fitted,True))
                    assert count == 2*len(m.TASKS)*len(m.PROFILES)*len(tapes)*(2+2*len(seeds))
                    for r in events:
                        compare(expected.pop(key(r)),r)
                    for r in actual:
                        compare(unpaired.pop(key(r)),r)
                assert not unpaired
            assert not expected
    return totals,len(raw)//len(m.POLICIES),len(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--paths",action="store_true")
    a = parser.parse_args()
    print("Verified",verify(a.results,smoke=a.smoke,paths=a.paths))
