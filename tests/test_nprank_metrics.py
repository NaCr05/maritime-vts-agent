"""Pairing, denominator and attribution checks for the scheduling ablations."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.nprank import metrics as m

DAYS = ("day1", "day2")
SEEDS = (11, 23)
TAPES = (701, 703)


def sample(profile="tight", weight=1):
    quota = 180 * weight // m.PROFILES[profile]
    return dict(n=100 * weight, positive=10 * weight, full_n=180 * weight,
                full_positive=40 * weight, queries=quota, quota=quota,
                ticks=10 * weight, full_ticks=30 * weight, miss=2 * weight,
                false_alarm=40 * weight, full_miss=11 * weight, full_false_alarm=70 * weight,
                roc_tp=9. * weight, roc_fp=45. * weight, roc_bg_tp=27. * weight, roc_bg_fp=25. * weight)


def schedules():
    rows = []
    for t, p, d, s, h, a in product(m.TASKS, m.PROFILES, DAYS, SEEDS, TAPES, m.POLICIES):
        r = sample(p, DAYS.index(d) + 1)
        r["roc_fp"] += {"query": 2., "stop": 3., "joint": 8.}.get(a, 0.)
        rows.append(dict(task=t, profile=p, day=d, seed=s, tape=h, policy=a, **r))
    return rows


def report(rows):
    choices = {(t, p, s): False for t, p, s in product(m.TASKS, m.PROFILES, SEEDS)}
    return m.summarize(rows, DAYS, SEEDS, TAPES, choices, draws=100)


def arrays():
    arm = np.array([[m.fraction(sample(weight=w))] * 2 for w in (1, 2)])
    return [arm.copy() for _ in range(4)]


def test_complete_grid_and_weighted_main_effects():
    rows = schedules()
    result = report(rows)
    assert report(rows[::-1]) == result
    assert result["target"] == .9 and len(result["panels"]) == 4
    for p in result["panels"]:
        assert p["groups"] == 8 and p["n"] == 300 and p["full_n"] == 540
        assert p["accepted"] == 0 and p["positive"] == 30 and p["full_positive"] == 120
        assert p["quota"] == 540 // m.PROFILES[p["profile"]]
        assert set(p["summary"]) == set(m.POLICIES)
        pairs = [(c["candidate"], c["control"]) for c in p["comparisons"]]
        assert tuple(pairs) == m.PAIRS and len(set(pairs)) == 11
        assert ("np", "ce") in pairs and ("ce", "np") in pairs
        fx = p["factorial"]
        assert fx["query"]["delta"]["fpr"] == pytest.approx(7/270)
        assert fx["stop"]["delta"]["fpr"] == pytest.approx(9/270)
        assert fx["interaction"]["delta"]["fpr"] == pytest.approx(6/270)
        for k in m.FIELDS:
            improvement = p["summary"]["joint"][k] - p["summary"]["np"][k]
            assert fx["query"]["delta"][k] + fx["stop"]["delta"][k] == pytest.approx(improvement)
        for effect in fx.values():
            assert effect["ci95"]["queries"] == [0., 0.]
            assert effect["delta"]["bg_fpr"] == 0.


def test_whole_day_bootstrap_retains_both_trials_and_resamples_denominators():
    query, stop, joint, base = arrays()
    # The trial deviations within a day cancel. Holding the original
    # denominators fixed during resampling would give different endpoints.
    query[:, :, 0, 0] += [[9., -1.], [-1., -7.]]
    joint[:, :, 0, 0] = query[:, :, 0, 0]
    result = m.factorial(query, stop, joint, base, 1000)
    assert result["query"]["delta"]["fpr"] == 0.
    assert result["query"]["ci95"]["fpr"] == pytest.approx([-4/180, 4/90])
    for k in ("stop", "interaction"):
        assert result[k]["ci95"]["fpr"] == [0., 0.]


def test_interaction_sign_and_background_support():
    query, stop, joint, base = arrays()
    bg = m.FIELDS.index("bg_fnr")
    joint[:, :, 0, bg] -= 2
    result = m.factorial(query, stop, joint, base, 100)
    assert result["interaction"]["delta"]["bg_fnr"] == pytest.approx(-4/90)
    assert result["query"]["delta"]["bg_fnr"] == pytest.approx(-2/90)
    assert result["stop"]["delta"]["bg_fnr"] == pytest.approx(-2/90)
    assert result["interaction"]["delta"]["fixed_bg_fnr"] == 0.


@pytest.mark.parametrize("mode", ["missing", "duplicate", "unknown", "funding", "recall",
                                   "population", "shift", "quota", "nan"])
def test_invalid_grid(mode):
    rows = schedules()
    if mode == "missing":
        rows.pop()
    elif mode == "duplicate":
        rows[0] = rows[1]
    elif mode == "unknown":
        rows[0]["policy"] = "other"
    elif mode == "funding":
        rows[0]["queries"] -= 1
    elif mode == "recall":
        rows[0]["roc_tp"] += 1
    elif mode == "population":
        rows[0]["full_positive"] += 1
    elif mode == "shift":
        # The same change in every arm of one paired group is still invalid.
        for r in rows[:len(m.POLICIES)]:
            r["full_positive"] += 1
    elif mode == "quota":
        for r in rows:
            r["queries"] = r["quota"] = 1
    elif mode == "nan":
        rows[0]["roc_fp"] = np.nan
    with pytest.raises(ValueError):
        report(rows)


@pytest.mark.parametrize("mode", ["mismatched", "query", "empty", "shape", "missing"])
def test_factorial_alignment(mode):
    query, stop, joint, base = arrays()
    if mode == "mismatched":
        stop[0, 0, 1, 0] += 1
    elif mode == "query":
        joint[0, 0, 0, -1] += 1
    elif mode == "empty":
        base[0, 0, 1, 0] = 0
    elif mode == "shape":
        base = base[0]
    elif mode == "missing":
        query = query[:-1]
    with pytest.raises(ValueError):
        m.factorial(query, stop, joint, base, 100)
