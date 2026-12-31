"""Recount fleet labels, rebuild calibration, restore updates and verify paired summaries."""
import argparse
from itertools import product
from pathlib import Path

from docs.preference.verify import compare
from src.agent_rl.coverage import benchmark as b, data, metrics as m
from src.agent_rl.stream.env import target


def records(folder=b.ROOT):
    rows = []
    for task,profile in product(m.TASKS,m.PROFILES):
        part = b.read_rows(folder/f"runs-{task}-{profile}.csv")
        if any((r["task"],r["profile"]) != (task,profile) for r in part):
            raise ValueError("Wrong result partition")
        rows.extend(part)
    return rows


def check_population(rows, days):
    data.signature(days)
    support = {}
    full = new = 0
    for day in days:
        cases = data.load(day)
        n = sum(r.scored for r in cases)
        full += len(cases)
        new += n
        for t in m.TASKS:
            pos = [r for r in cases if target(r.minutes,t)]
            support[day,t] = len(cases),n,len(pos),sum(r.scored for r in pos)
    for r in rows:
        assert tuple(r[k] for k in ("full_n","n","full_positive","positive")) == support[r["day"],r["task"]]
        assert r["queries"] == r["quota"] == r["full_n"]//m.PROFILES[r["profile"]]
        assert 0 <= r["failures"] <= r["queries"] and 0 <= r["scored_queries"] <= r["queries"]
        assert 0 <= r["immediate"] <= min(r["n"],r["full_immediate"])
        assert 0 <= r["immediate_miss"] <= min(r["miss"],r["immediate_pos"])
        assert 0 <= r["immediate_pos"] <= min(r["positive"],r["immediate"])
    return full,new


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    fit = b.check_lock()
    compare(fit[1],b.c.fit(fit[0]))
    for validation in (True, False):
        if validation:
            rows = b.read_rows(b.ROOT/"validation.csv")
            days,seeds,tapes = data.VALID,b.SEEDS,b.VALID_TAPES
            report,draws = b.ROOT/"validation.json",m.DRAWS
        else:
            rows = records(folder)
            days,seeds,tapes = ((data.VALID,b.SEEDS[:1],b.TAPES[:2]) if smoke else
                                (b.DAYS,b.SEEDS,b.TAPES))
            report,draws = folder/"report.json",100 if smoke else m.DRAWS
        total = check_population(rows,days)
        compare(b._read(report),m.summarize(rows,days,seeds,tapes,draws))
        if paths:
            def key(row):
                return tuple(row[k] for k in m.KEYS)
            expected = {key(r):r for r in rows}
            for day in days:
                for row in b.batch((day,fit,seeds,tapes)):
                    compare(expected.pop(key(row)),row)
            assert not expected
    if not smoke:
        subset = b.sensitivity(rows)
        path = folder/"complete.json"
        assert path.exists() == (subset is not None)
        if subset:
            compare(b._read(path),subset)
    return total,len(rows)//len(m.POLICIES),len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--paths",action="store_true")
    args = parser.parse_args()
    print("Verified",verify(args.results,smoke=args.smoke,paths=args.paths))
