"""Reconstruct calibration, daily populations and publication totals without raw identities."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from docs.preference.verify import compare
from src.agent_rl.belief import benchmark as b, fit, metrics as m, split
from src.agent_rl.stream.env import target


def records(folder):
    rows = []
    for z,t,p in product(m.MODES,m.TASKS,m.PROFILES):
        batch = b.read_rows(folder / f"runs-{z}-{t}-{p}.csv")
        if any((r["mode"], r["task"], r["profile"]) != (z,t,p) for r in batch):
            raise ValueError("Incorrect grouping")
        rows.extend(batch)
    return rows


def calibration(models):
    shared, tables, laws, heads, _ = models
    panels = {(d,z): fit.panel(d,z,shared) for d,z in product(split.CAL, m.MODES)}
    for t,p in product(m.TASKS,m.PROFILES):
        values = fit.inputs(panels,split.CAL,t,p,tables[t],laws[t],1024)
        spec = heads[t,p]
        estimators = {k: spec[k]["model"] for k in ("legacy", "erm", "dro")}
        derived = fit.calibrate(values,estimators)
        compare(spec, derived)
        assert spec["erm"]["model"]["group_size"] == spec["dro"]["model"]["group_size"]
        for key in ("erm","dro"):
            mass = np.asarray(spec[key]["model"]["mass"])
            assert np.all(mass > 0) and np.isclose(mass.sum(),1.)
        assert all(cell["n"] == sum(v["n"] for v in cell["limits"])
                   for cell in spec["adaptive"])


def populations(rows, dates):
    totals = {}
    for d,z in product(dates, m.MODES):
        entries = b.data.load(d,z)
        unseen = sum(r.scored for r in entries)
        for t in m.TASKS:
            positive = [r for r in entries if target(r.minutes,t)]
            totals[d,z,t] = (len(entries),unseen,len(positive),sum(r.scored for r in positive))
    reference = {}
    for r in rows:
        key = r["day"], r["mode"], r["task"]
        assert totals[key] == tuple(r[k] for k in ("full_n","n","full_positive","positive"))
        assert r["queries"] == r["quota"] == r["full_n"]//m.PROFILES[r["profile"]]
        assert 0 <= r["full_immediate"] <= r["full_n"]
        assert 0 <= r["immediate_miss"] <= min(r["immediate_pos"],r["miss"])
        assert 0 <= r["immediate_pos"] <= min(r["positive"],r["immediate"])
        assert 0 <= r["immediate"] <= min(r["full_immediate"],r["n"])
        assert 0 <= r["failures"] <= r["quota"] and 0 <= r["scored_queries"] <= r["quota"]
        assert 0 <= r["information"] <= .85*r["quota"]*np.log(2) + 1e-8
        assert 0 <= r["roc_tie"] <= 1 and 0 <= r["roc_threshold"] <= 1
        if r["policy"] in ("legacy","erm","dro","adaptive"):
            key += (r["profile"],r["tape"])
            values = tuple(r[k] for k in ("ticks","full_ticks","queries","scored_queries",
                                          "information","immediate","full_immediate","failures","denied"))
            assert reference.setdefault(key,values) == values
    return {z: [sum(totals[d,z,m.TASKS[0]][k] for d in dates) for k in range(2)] for z in m.MODES}


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    models = b.read_lock()
    calibration(models)
    audit = b.Audit() if paths else None
    for gate in (True,False):
        if gate:
            dates,seeds,tapes = split.VALID,b.SEEDS,b.VALID_TAPES
            rows = b.read_rows(b.ROOT / "validation.csv")
            path = b.ROOT / "validation.json"
        else:
            dates,seeds,tapes = (split.VALID[:2], b.SEEDS[:1], b.TAPES[:1]) if smoke else (
                b.DAYS,b.SEEDS,b.TAPES)
            rows = records(folder)
            path = folder / "report.json"
        counts = populations(rows,dates)
        summary = m.summarize(rows, dates, seeds, tapes, 100 if smoke and not gate else m.DRAWS)
        compare(b.read(path),summary)
        if paths:
            keys = ("mode","task","profile","day","seed","tape","policy")
            index = {tuple(r[k] for k in keys):r for r in rows}
            for d,z in product(dates,m.MODES):
                panel = fit.panel(d,z,models[0])
                for r in b.evaluate(panel,d,z,models,seeds,tapes,audit):
                    compare(index.pop(tuple(r[k] for k in keys)),r)
                print("Verified paths",d,z,audit.count,flush=True)
            assert not index
    return counts, len(rows)//len(m.POLICIES), len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=b.ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--paths",action="store_true")
    args = parser.parse_args()
    populations_,groups,runs = verify(args.results,smoke=args.smoke,paths=args.paths)
    print("Verified",populations_,groups,"groups and",runs,"runs")
