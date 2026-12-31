"""Dual limits use actual alarms. All schedules share one paid service curve."""
from itertools import product
import json

import numpy as np
import pytest

from docs.utility import breakdown
from src.agent_rl.utility import metrics as m

DAYS = ("2025-01-01", "2025-02-01")
SEEDS, TAPES = (3, 5), (17, 19)
ARGS = (DAYS, SEEDS, TAPES, 100)


def sample():
    rows = []
    for z, t, p, d, s, h, a in product(m.MODES, m.TASKS, m.PROFILES, DAYS, SEEDS, TAPES, m.POLICIES):
        w = (1 + DAYS.index(d)) * (1 + (z == "rush"))
        quota = 180 * w // m.PROFILES[p]
        # At the fixed cutoff RL is exactly on both population limits.
        saved = int(a == "rl")
        ticks = (12 + TAPES.index(h) - saved) * w
        rows.append(dict(mode=z, task=t, profile=p, day=d, seed=s, tape=h, policy=a,
                         n=100*w, full_n=180*w, positive=10*w, full_positive=40*w,
                         quota=quota, queries=quota, ticks=ticks, full_ticks=ticks+10*w,
                         miss=w, full_miss=4*w, false_alarm=(73-saved)*w,
                         full_false_alarm=(113-saved)*w, roc_tp=9*w, roc_bg_tp=27*w,
                         roc_fp=(66-saved)*w, roc_bg_fp=33*w, scored_queries=w))
    return rows


def test_actual_limits_and_relative_baselines_are_separate():
    rows = sample()
    report = m.summarize(rows, *ARGS)
    assert report == m.summarize(rows[::-1], *ARGS)
    json.dumps(report, allow_nan=False)
    assert report["target"] == .90 and report["fpr_cap"] == .80
    assert len(report["panels"]) == 8
    for panel in report["panels"]:
        assert panel["groups"] == 8
        assert panel["constraints"]["rl"] == {"pooled": True, "stable": True}
        assert panel["constraints"]["dual"] == {"pooled": False, "stable": False}
        assert panel["summary"]["dual"]["fpr"] < m.FPR_CAP
        for name in ("new", "background"):
            fpr = panel["fpr"]["rl"][name]
            assert fpr["ci95"] == [.8, .8]
            assert fpr["maximum_trial"] == fpr["maximum_day"] == fpr["pooled"] == .8
            assert fpr["groups_ok"] == panel["groups"] and fpr["days_ok"] == 2
            assert panel["recall"]["rl"][name]["minimum_day"] == .9
        assert tuple((r["candidate"], r["control"]) for r in panel["comparisons"]) == m.PAIRS
        primary = panel["comparisons"][0]
        assert (primary["candidate"], primary["control"]) == ("rl", "dual")
        assert primary["stable_actual"] and primary["stable_constrained"]
        assert primary["delta"]["fixed_fpr"] == pytest.approx(-1/90)
        assert primary["delta"]["delay_seconds"] == -6


@pytest.mark.parametrize("bad_slice", ["day", "seed"])
@pytest.mark.parametrize("population", ["new", "background"])
def test_pooled_rates_cannot_mask_local_excess(population, bad_slice):
    rows = sample()
    first = DAYS[0] if bad_slice == "day" else SEEDS[0]
    for r in rows:
        change = 1 if r[bad_slice] == first else -1
        if population == "new":
            r["false_alarm"] += change
        r["full_false_alarm"] += change
    panel = m.summarize(rows, *ARGS)["panels"][0]
    fpr = panel["fpr"]["rl"][population]
    assert fpr["pooled"] == .8
    assert not fpr["stable"]
    if bad_slice == "day":
        assert fpr["days_ok"] == 1 and fpr["ci95"][1] > .8
    else:
        assert fpr["trials_ok"] == 2 and fpr["days_ok"] == 2
    assert panel["constraints"]["rl"] == {"pooled": True, "stable": False}
    primary = panel["comparisons"][0]
    assert primary["stable_actual"] and not primary["stable_constrained"]


def test_failed_recall_cannot_be_offset_by_low_false_alarm_rate():
    rows = sample()
    for r in rows:
        if r["policy"] == "rl":
            r["full_miss"] += 1
    panel = m.summarize(rows, *ARGS)["panels"][0]
    assert panel["fpr"]["rl"]["background"]["stable"]
    assert not panel["recall"]["rl"]["background"]["stable"]
    assert not panel["constraints"]["rl"]["pooled"]


@pytest.mark.parametrize("error", ["rows", "queries", "quota", "support", "population",
                                   "tape", "nan", "positive", "negative", "bg_positive", "bg_negative"])
def test_invalid_input_rejected_before_any_aggregation(error):
    rows = sample()
    if error == "rows":
        rows[1] = rows[0]
    elif error == "queries":
        rows[1]["queries"] -= 1
    elif error == "quota":
        for r in rows:
            r["queries"] = r["quota"] = 1
    elif error == "support":
        rows[0]["n"] -= 1
    elif error == "population":
        for r in rows:
            if r["profile"] == "medium":
                r["positive"] += 1
    elif error == "tape":
        # The second tape has a valid different stop count across ALL classifiers.
        # Here only one arm of the same tape diverges, so it must be rejected.
        row = next(r for r in rows if r["policy"] == "plain" and r["tape"] == TAPES[1])
        row["ticks"] -= 1
    elif error == "nan":
        rows[-1]["false_alarm"] = np.nan
    else:
        for r in rows:
            if error.startswith("bg_"):
                r["full_positive"] = r["positive"]
                if error == "bg_negative":
                    r["full_positive"] += r["full_n"] - r["n"]
            else:
                r["positive"] = 0 if error == "positive" else r["n"]
    for report in (m.summarize, breakdown.evaluate):
        match = "Missing class" if error.endswith(("positive", "negative")) else None
        with pytest.raises(ValueError, match=match):
            report(rows, *ARGS)


def test_shared_bootstrap_and_weighted_date_and_seed_slices():
    rows = sample()
    for r in rows:
        if r["policy"] == "rl" and r["day"] == DAYS[0] and r["seed"] == SEEDS[0]:
            r["ticks"] += 2
            r["full_ticks"] += 2
    result = breakdown.evaluate(rows, *ARGS)
    json.dumps(result, allow_nan=False)
    day = result["day"]
    contrast = day["contrasts"][0]
    assert contrast["delta"]["delay_seconds"] == pytest.approx(-4.)
    assert contrast["ci95"]["delay_seconds"] == pytest.approx([-6., 0.])
    assert contrast["delta"]["queries"] == 0
    assert day["month"]["2025-01"]["rl"]["delay_seconds"] == 75.
    assert day["month"]["2025-02"]["rl"]["delay_seconds"] == 69.
    assert day["seed"]["3"]["rl"]["delay_seconds"] == 73.
    assert day["seed"]["5"]["rl"]["delay_seconds"] == 69.
    assert day["counts"]["dual"]["queries"] == day["counts"]["rl"]["queries"]
    assert result["rush"]["contrasts"][0]["delta"]["delay_seconds"] == pytest.approx(-5.)
