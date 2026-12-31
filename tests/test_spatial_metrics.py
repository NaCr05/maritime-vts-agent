"""Synthetic checks for daily support, paired inference and 2x2 ablations."""
from itertools import product
import json

import numpy as np
import pytest

from src.agent_rl.spatial import metrics as m
from src.agent_rl.utility import metrics as prior

DAYS = ("2025-01-01", "2025-02-02")
SEEDS, TAPES = (3, 5), (17, 19)
ARGS = (DAYS, SEEDS, TAPES, 100)


def example():
    rows = []
    for t,p,d,s,h,a in product(m.TASKS, m.PROFILES, DAYS, SEEDS, TAPES, m.POLICIES):
        n = 1 + DAYS.index(d)
        quota = 180*n // m.PROFILES[p]
        # Query alone avoids one false alert. Waiting alone saves one tick.
        # Joint action saves two additional ticks beyond additive benefits.
        fp = (73 - int(a in ("rl", "query")))*n
        ticks = (12 + TAPES.index(h) - {"rl": 3, "wait": 1}.get(a, 0))*n
        rows.append(dict(mode="day", task=t, profile=p, day=d, seed=s, tape=h, policy=a,
                         n=100*n, full_n=180*n, positive=10*n, full_positive=40*n,
                         quota=quota, queries=quota, ticks=ticks, full_ticks=ticks+10*n,
                         miss=n, full_miss=4*n, false_alarm=fp, full_false_alarm=fp+40*n,
                         roc_tp=9*n, roc_bg_tp=27*n, roc_fp=fp-7*n, roc_bg_fp=33*n,
                         roc_threshold=.4, roc_tie=1., scored_queries=n))
    return rows


def test_matched_date_inference_agrees_with_previous_study():
    rows = example()
    result = m.summarize(rows, *ARGS)
    assert result == m.summarize(rows[::-1], *ARGS)
    json.dumps(result, allow_nan=False)
    assert len(result["panels"]) == 4 and result["target"] == .90 and result["fpr_cap"] == .80
    for panel in result["panels"]:
        assert panel["matched_available"]
        assert panel["summary"]["rl"]["alarm"] == .81
        assert panel["summary"]["rl"]["bg_alarm"] == 67/80
        assert panel["constraints"]["rl"] == {"pooled": True, "stable": True}
        assert panel["constraints"]["dual"] == {"pooled": False, "stable": False}
        assert panel["groups"] == 8
        assert tuple((c["candidate"],c["control"]) for c in panel["comparisons"]) == m.PAIRS
        primary = panel["comparisons"][0]
        assert primary["stable_constrained"] is True
        assert primary["delta"]["delay_seconds"] == -18
        assert primary["delta"]["fixed_fpr"] == pytest.approx(-1/90)
        assert panel["interaction"]["delta"]["delay_seconds"] == -12
        assert panel["interaction"]["ci95"]["fixed_fpr"] == [0., 0.]
    first = result["panels"][0]
    arms = []
    for a in ("rl", "dual"):
        batch = [prior.fraction(r) for r in rows if r["policy"] == a
                 and (r["task"], r["profile"]) == (first["task"], first["profile"])]
        arms.append(np.array(batch).reshape(2, 4, 2, len(prior.FIELDS)))
    old = prior.paired(*arms, ARGS[-1])
    current = first["comparisons"][0]
    for k,v in old.items():
        if k in ("delta", "ci95"):
            for metric in prior.FIELDS:
                assert current[k][metric] == pytest.approx(v[metric])
        else:
            assert current[k] == v


def test_day_bootstrap_pools_counts_first_then_weights_cells_equally():
    rows = example()
    for r in rows:
        if (r["task"],r["day"],r["seed"],r["policy"]) == ("sparse",DAYS[0],SEEDS[0],"rl"):
            r["ticks"] += 8
            r["full_ticks"] += 8
    report = m.summarize(rows, *ARGS)
    macro = report["breakdown"]
    sparse = macro["by_task"]["sparse"]
    assert sparse["contrasts"][0]["delta"]["delay_seconds"] == pytest.approx(-10.)
    assert sparse["contrasts"][0]["ci95"]["delay_seconds"] == pytest.approx([-18., 6.])
    assert macro["contrasts"][0]["delta"]["delay_seconds"] == pytest.approx(-14.)
    assert macro["contrasts"][0]["ci95"]["delay_seconds"] == pytest.approx([-18., -6.])
    assert macro["interaction"]["delta"]["delay_seconds"] == pytest.approx(-8.)
    assert macro["counts"]["dual"]["queries"] == macro["counts"]["rl"]["queries"]
    assert sparse["month"]["2025-01"]["rl"]["delay_seconds"] == 81.
    assert sparse["seed"]["5"]["rl"]["delay_seconds"] == 57.
    cell = next(p for p in report["panels"] if p["task"] == "sparse")
    assert not cell["comparisons"][0]["stable_actual"]


def test_no_positive_day_keeps_paid_counts_and_never_invents_recall():
    rows = example()
    for r in rows:
        if r["day"] == DAYS[0] and r["task"] == "slow":
            r["full_positive"] -= r["positive"]
            r["full_miss"] -= r["miss"]
            r["positive"] = r["miss"] = 0
            for k in r:
                if k.startswith("roc_"):
                    r[k] = -1.
    report = m.summarize(rows, *ARGS)
    json.dumps(report, allow_nan=False)
    cell = next(p for p in report["panels"] if p["task"] == "slow")
    assert not cell["matched_available"] and cell["positive"] == 20 and cell["n"] == 300
    assert cell["quota"] == 180 // m.PROFILES[cell["profile"]] + 360 // m.PROFILES[cell["profile"]]
    assert cell["daily"][0]["positive"] == 0 and cell["summary"]["rl"]["fpr"] is None
    assert cell["summary"]["rl"]["fixed_fpr"] == pytest.approx(216/280)
    assert cell["summary"]["rl"]["fixed_fnr"] == .1
    recall = cell["recall"]["rl"]["new"]
    assert recall["days_valid"] == 1 and recall["minimum_day"] is None
    assert recall["ci95"] is None and recall["stable"] is None
    assert 0 < cell["valid_draws"]["fixed_fnr"] < ARGS[-1]
    primary = cell["comparisons"][0]
    assert primary["group_valid"]["actual"] == 4 and primary["group_valid"]["matched"] == 0
    assert primary["stable_actual"] is None and primary["stable_constrained"] is None
    assert primary["stable_joint"] is None and primary["stable_delay"] is True
    assert report["breakdown"]["month"]["2025-01"]["rl"]["fixed_fnr"] is None
    assert report["breakdown"]["by_task"]["sparse"]["summary"]["rl"]["fpr"] is not None
    next(r for r in rows if r["positive"] == 0)["roc_tie"] = 1.
    with pytest.raises(ValueError, match="Unsupported ROC"):
        m.summarize(rows, *ARGS)


def test_absent_background_negatives_preclude_safety_claim():
    rows = example()
    for r in rows:
        r["full_positive"] = r["positive"] + r["full_n"] - r["n"]
        r["full_false_alarm"] = r["false_alarm"]
        r["roc_bg_fp"] = 0.
    result = m.summarize(rows, *ARGS)
    json.dumps(result, allow_nan=False)
    panel = result["panels"][0]
    assert panel["constraints"]["rl"]["pooled"] is None
    assert panel["comparisons"][0]["stable_actual"] is None
    assert panel["comparisons"][0]["stable_background"] is None


@pytest.mark.parametrize("bad", ("quota", "replacement", "payment", "support", "supervised",
                                 "roc", "impossible", "population", "mode", "nonfinite"))
def test_mismatched_or_impossible_records_rejected(bad):
    rows = example()
    if bad == "quota":
        for r in rows:
            r["quota"] = r["queries"] = 0
    elif bad == "replacement":
        rows[0] = rows[1]
    elif bad == "payment":
        rows[-1]["queries"] -= 1
    elif bad == "support":
        rows[0]["n"] -= 1
    elif bad == "supervised":
        rows[0]["ticks"] += 1
    elif bad == "roc":
        rows[0]["roc_tp"] += .1
    elif bad == "impossible":
        rows[0]["full_miss"] = 0
    elif bad == "population":
        for r in rows:
            if r["profile"] == "tight":
                r["n"] += 1
    elif bad == "mode":
        rows[0]["mode"] = "rush"
    elif bad == "nonfinite":
        rows[-1]["full_miss"] = np.nan
    with pytest.raises(ValueError):
        m.summarize(rows, *ARGS)
