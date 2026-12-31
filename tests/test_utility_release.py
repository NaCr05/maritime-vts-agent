"""Reconstruct the release with NumPy and the committed anonymous records only."""
from itertools import product

import numpy as np
import pytest

from docs.preference.verify import compare
from docs.utility import verify
from src.agent_rl.utility import benchmark as b, calibrate as c, data, metrics as m
from ui import utility_page as page


def test_calibration_inputs_and_policy_trace():
    models,rules,values,actors = b.check_lock()
    assert len(actors) == 20 and len(values) == 4
    assert models[-1]["n"] == 86366
    assert all(np.any(actor[0]) and np.any(actor[1]) for actor in actors.values())
    for t,p in product(m.TASKS,m.PROFILES):
        for name,v in rules[t+"-"+p].items():
            assert (0 < v["threshold"] < 1 and v["candidates"] > 1)
            assert v["feasible"] == all(
                r["fnr"] <= .1+1e-12 and r["fpr"] <= m.FPR_CAP+1e-12
                for r in v["support"].values())
            if name == "dual":
                assert v["feasible"] == (t == "slow")
                assert v["threshold"] == values[t,p].cut


def test_new_roster_and_calendar():
    audit = data.manifest()
    assert audit["excluded_ids"] == 25865 and audit["distinct_ids"] > 25865
    assert len(audit["panels"]) == 8
    for mode in m.MODES:
        assert {p.stem for p in (data.DATA/mode).glob("*.csv")} == set(b.DAYS)
    for d,r in audit["panels"].items():
        assert r["coverage"]["minute_min"] == min(r["coverage"]["hourly_min"]) >= 1
        assert r["day"]["candidates"]+r["rush"]["candidates"]-r["overlap"] == r["union"]
        assert r["day"]["scored"]+r["rush"]["scored"]-r["new_overlap"] == r["new_ids"]
        for z in m.MODES:
            assert r[z]["source_sha256"] == data.PINS[d][0]


def test_rebuild_both_reports():
    totals,groups,rows = verify.verify()
    assert (groups,rows) == (960,7680)
    for z in m.MODES:
        assert totals[z] == tuple(sum(r[z][k] for r in data.manifest()["panels"].values())
                                  for k in ("candidates","scored"))


@pytest.mark.parametrize("mode",m.MODES)
def test_one_heldout_day_has_each_frozen_action_and_cost(mode):
    fitted = b.check_lock()
    d,s,h = b.DAYS[0],b.SEEDS[0],b.TAPES[0]
    group = c.panel(d,mode,fitted[0])
    raw = (verify.records() if mode == "day" else b.previous.read_rows(b.ROOT/"rush-daily.csv"))
    index = {(r["task"],r["profile"],r["policy"]):r for r in raw
             if (r["day"],r["mode"],r["seed"],r["tape"]) == (d,mode,s,h)}
    audit = b.Audit()
    for r in b.evaluate(group,d,mode,fitted,[s],[h],audit):
        if mode == "rush":
            r = {k:v for k,v in r.items() if not k.startswith("roc_")}
        compare(index.pop((r["task"],r["profile"],r["policy"])),r)
    assert audit.count == 16 and not index


def test_dashboard_and_stability_flags():
    panels,draws = page._load()
    assert draws == 10000 and len(panels) == 8
    for cell in panels.values():
        n = 8 if cell["mode"] == "day" else 4
        assert cell["groups"] == 15*n and len(cell["daily"]) == n
        assert all(not r["stable_constrained"] or r["stable_actual"] for r in cell["comparisons"])
        assert cell["comparisons"][0]["candidate"] == "rl"
        assert cell["comparisons"][0]["control"] == "dual"


def test_historical_fault_never_enters_holdout():
    ref = b._read(b.ROOT/"diagnostic.json")
    assert set(ref["dates"]) == set(b.previous.DAYS)
    assert set(ref["dates"]).isdisjoint(b.DAYS)
    assert ref["freeze"] == b.digest(b.ROOT/"lock.json")
    assert ref["prior_report"] == b.digest(b.previous.ROOT/"report.json")
    assert ref["selected_runs"] == 960
    assert ref["summary"]["prior_rl"]["fixed_fpr"] == 1
    assert ref["summary"]["prior_rl"]["fixed_fnr"] == 0


def test_unsupported_recall_retains_daily_billing():
    daily = b.previous.read_rows(b.ROOT/"rush-daily.csv")
    assert len(daily) == 3840
    unsupported = [r for r in daily if r["day"] == "2026-03-18" and r["task"] == "slow"]
    assert len(unsupported) == 240
    assert all(r["n"] == 17 and r["positive"] == r["miss"] == 0
               and not any(k.startswith("roc_") for k in r) for r in unsupported)
    rows = verify.records()
    assert len(rows) == 5760
    assert len(verify.unpack(rows,daily)) == 7680
    unsupported[0]["queries"] -= 1
    with pytest.raises(ValueError,match="billed separately"):
        verify.unpack(rows,daily)


def test_aggregate_cannot_replace_per_day_flooring():
    rows = [r for r in verify.records() if r["mode"] == "rush"]
    x = next(r for r in rows if r["quota"] < r["full_n"] // m.PROFILES[r["profile"]])
    for r in rows:
        if (r["day"],r["task"],r["profile"]) == (x["day"],x["task"],x["profile"]):
            r["queries"] = r["quota"] = r["full_n"] // m.PROFILES[r["profile"]]
    with pytest.raises(ValueError,match="service quota"):
        m.validated(rows,b.blocks.DATES,b.SEEDS,b.TAPES,10,("rush",))


def test_calibration_replay_certifies_ties_but_rejects_non_tie_drift():
    from docs.utility import precision

    y = np.array([True, False, True, False, True, False])
    mask = np.array([True, True, False, False, False, False])
    # The last negative can join a tied block or split off by one micro-unit.
    raw = np.array([.84, .12, .77, .55, .81, .1200005])
    other = raw.copy()
    raw[-1] -= 2e-16
    other[-1] += 2e-16
    old = c.solve(raw.round(6), y, mask)
    proof = precision.witness(raw,raw.round(6))
    new = precision.check(other,other.round(6),y,mask,old,proof)
    assert new["candidates"] == old["candidates"] + 1 and new["threshold"] == old["threshold"]
    with pytest.raises(AssertionError):
        precision.check(other,other.round(6),y,mask,dict(old,candidates=42),proof)
    other[1] += .000001
    with pytest.raises(AssertionError):
        precision.check(other,other.round(6),y,mask,old,proof)


def test_calibration_replay_rejects_crossing_a_frozen_boundary():
    from docs.utility import precision

    y = np.array([True, False, True, False])
    mask = np.array([True, True, False, False])
    raw = np.array([.84, .12, .7700005 + 2e-16, .55])
    other = raw.copy()
    other[2] -= 4e-16
    old = c.solve(raw.round(6),y,mask)
    proof = precision.witness(raw,raw.round(6))
    with pytest.raises(AssertionError):
        precision.check(other,other.round(6),y,mask,old,proof)
