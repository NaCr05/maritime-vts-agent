"""Offline reproduction of the release and the action interventions."""
from itertools import product

import numpy as np
import pytest

from docs.preference.verify import compare
from docs.spatial import verify
from src.agent_rl.spatial import benchmark as b, control as ctrl, data, metrics as m
from ui import spatial_page


def test_calendar_roster_and_source_pins():
    info = data.manifest()
    assert info["excluded_ids"] == 25865
    assert not set(data.DAYS).intersection(data.previous.DAYS)
    assert min(data.DAYS) > max(data.split.DEV)
    assert len(data.DAYS) == len({v[0] for v in data.PINS.values()}) == 9
    assert info["distinct_ids"]-info["excluded_ids"] == sum(x["scored"] for x in info["panels"].values())
    assert {x.stem for x in data.DATA.glob("*.csv")} == set(data.DAYS)
    assert {x.stem for x in (data.DATA/"context").glob("*.csv")} == set(data.DAYS)
    assert {x.stem for x in (b.ROOT/"context").glob("*.csv")} == set(b.split.DEV)


def test_all_policy_updates_and_training_masks():
    _,rules,values,actors = b.check_lock()
    assert len(actors) == 60
    for t,p in product(m.TASKS,m.PROFILES):
        stored = b._read(b.ROOT/f"policy-{t}-{p}.json")["policies"]
        for s in b.SEEDS:
            q,w,j = (actors[t,p,a,s] for a in ctrl.ARMS)
            assert not q[1].any() and not w[0].any()
            assert q[0].any() and w[1].any() and j[0].any() and j[1].any()
            a,bw,bj = [stored[f"{arm}-{s}"]["steps"] for arm in ctrl.ARMS]
            for steps in zip(a,bw,bj,strict=True):
                assert len({(v["date"],tuple(v["tape"]),tuple(v["ref"])) for v in steps}) == 1
        for head,v in rules[f"{t}-{p}"].items():
            assert v["feasible"] == all(x["fnr"] <= .10 + m.EPS and x["fpr"] <= m.FPR_CAP+m.EPS
                                        for x in v["support"].values())
            if head == "dual":
                assert v["threshold"] == values[t,p].cut


def test_wrong_dual_price_is_not_a_valid_checkpoint():
    row = b._read(b.ROOT/"policy-sparse-tight.json")["policies"]["query-11"]
    row["prices"][0] += 1
    with pytest.raises(ValueError,match="dual variables"):
        ctrl.reconstruct("sparse","query",11,row)


def test_release_totals_and_dashboard():
    (full,n),groups,rows = verify.verify()
    assert (groups,rows) == (540,4860)
    panels,draws = spatial_page._load()
    assert len(panels) == 4 and draws == 10000
    for cell in panels.values():
        assert (cell["full_n"],cell["n"],cell["groups"]) == (full,n,135)
        assert cell["comparisons"][0]["control"] == "dual"
        assert cell["comparisons"][0]["candidate"] == "rl"


def test_one_day_every_policy_has_verified_queries_and_actions():
    learned = b.check_lock()
    d,s,h = b.DAYS[0],b.SEEDS[0],b.TAPES[0]
    expected = {verify.key(r):r for r in verify.records()
                if (r["day"],r["seed"],r["tape"]) == (d,s,h)}
    audit = b.prior.Audit()
    for r in b.evaluate(d,learned,[s],[h],audit):
        orig = expected.pop(verify.key(r))
        # The legacy seven-decimal heads can resolve a half-micro ROC tie
        # differently on x86. Always require every actual decision and payment.
        if r["policy"] in ("prior","prior_rl"):
            for k in list(r):
                if k.startswith("roc_"):
                    del r[k],orig[k]
        compare(orig,r)
    assert audit.count == 24 and not expected


def test_raw_gap_is_explicit_and_sensitivity_replays_remaining_days():
    gap = data.manifest()["panels"][data.GAP_DAY]["coverage"]
    assert gap["missing_utc_minutes"] == [482,483,484,485,486]
    assert gap["minute_min"] == 0
    with pytest.raises(ValueError,match="coverage"):
        data.check_coverage(data.GAP_DAY,dict(gap,missing_utc_minutes=[]))
    with pytest.raises(ValueError,match="coverage"):
        data.check_coverage(data.COMPLETE[0],gap)
    panels,_ = spatial_page._load(complete=True)
    assert all(p["groups"] == 120 for p in panels.values())
