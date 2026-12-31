"""Rebuild the locked classifier rules, accounting, matched arms and uncertainty offline."""
import argparse
from itertools import product
from pathlib import Path

from docs.preference.verify import compare
from docs.spatial import sensitivity
from src.agent_rl.spatial import benchmark as b, data, metrics as m
from src.agent_rl.stream.env import target


def records(folder=b.ROOT):
    rows = []
    for t,p in product(m.TASKS,m.PROFILES):
        part = b.read_rows(folder/f"runs-{t}-{p}.csv")
        if any((r["task"],r["profile"]) != (t,p) for r in part):
            raise ValueError("Wrong result partition")
        rows.extend(part)
    return rows


def check_population(rows,days):
    support = {}
    full,new = 0,0
    for d in days:
        records = data.load(d)
        n = sum(r.scored for r in records)
        full += len(records)
        new += n
        for t in m.TASKS:
            pos = [r for r in records if target(r.minutes,t)]
            support[d,t] = (len(records),n,len(pos),sum(r.scored for r in pos))
    for r in rows:
        assert tuple(r[k] for k in ("full_n","n","full_positive","positive")) == support[r["day"],r["task"]]
        assert r["queries"] == r["quota"] == r["full_n"]//m.PROFILES[r["profile"]]
        assert 0 <= r["failures"] <= r["queries"] and 0 <= r["scored_queries"] <= r["queries"]
        assert 0 <= r["immediate"] <= min(r["n"],r["full_immediate"])
        assert 0 <= r["immediate_miss"] <= min(r["miss"],r["immediate_pos"])
        assert 0 <= r["immediate_pos"] <= min(r["positive"],r["immediate"])
    return full,new


def key(r):
    return tuple(r[k] for k in m.KEYS)


def check_baselines(rows):
    """Use the previous release's already-frozen day results as external controls."""
    mapping = {"prior":"dual", "prior_rl":"rl"}
    ref = {key(r):r for r in b.read_rows(b.prior.ROOT/"validation.csv")
           if r["mode"] == "day" and r["policy"] in mapping.values()}
    for r in rows:
        if r["policy"] in mapping:
            old = dict(r,policy=mapping[r["policy"]])
            compare(ref.pop(key(old)),old)
    assert not ref


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    fit = b.check_lock()
    original = b.ROOT/"lock-predecode.json"
    assert b.digest(original) == "5c8ca4bcd54b13d96a7a67c7b30331d7b11c0eb261ac458b3f48ffa4c3f90af8"
    before,after = b._read(original),b._read(b.ROOT/"lock.json")
    before["sources"]["data.py"] = after["sources"]["data.py"]
    assert before == after
    compare(fit[1], b.c.fit(fit[0]))
    for validation in (True,False):
        if validation:
            rows = b.read_rows(b.ROOT/"validation.csv")
            check_baselines(rows)
            days,seeds,tapes = b.split.VALID,b.SEEDS,b.VALID_TAPES
            report,draws = b.ROOT/"validation.json",m.DRAWS
        else:
            rows = records(folder)
            days,seeds,tapes = ((b.split.VALID[:2],b.SEEDS[:1],b.TAPES[:2]) if smoke else
                                (b.DAYS,b.SEEDS,b.TAPES))
            report,draws = folder/"report.json",100 if smoke else m.DRAWS
        total = check_population(rows,days)
        compare(b._read(report),m.summarize(rows,days,seeds,tapes,draws))
        if paths:
            expected = {key(r):r for r in rows}
            for date in days:
                for r in b.batch((date,fit,seeds,tapes)):
                    compare(expected.pop(key(r)),r)
            assert not expected
    if not smoke:
        compare(b._read(folder/"sensitivity.json"),sensitivity.analyze(rows))
    return total,len(rows)//len(m.POLICIES),len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--paths",action="store_true")
    a = parser.parse_args()
    print("Verified",verify(a.results,smoke=a.smoke,paths=a.paths))
