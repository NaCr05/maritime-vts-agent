"""Independent counts, paired folds and explicit guard checks for the coverage study."""
from itertools import product
import json

import numpy as np
import pytest

from src.agent_rl.coverage import metrics as m
from src.agent_rl.spatial import metrics as spatial

DAYS = ("2025-01-05", "2025-01-16", "2025-02-03")
SEEDS, TAPES = (7, 11), (0, 1)
ARGS = (DAYS, SEEDS, TAPES, 120)


def runs():
    for task, profile, day, seed, tape, arm in product(
            m.TASKS, m.PROFILES, DAYS, SEEDS, TAPES, m.POLICIES):
        size = DAYS.index(day)+1
        quota = 200*size // m.PROFILES[profile]
        fp = (73-int(arm in {"rl", "query"}))*size
        ticks = (12+tape-{"wait": 1, "rl": 3}.get(arm, 0))*size
        yield dict(task=task, profile=profile, day=day, mode="day", seed=seed, tape=tape, policy=arm,
                   n=100*size, full_n=200*size, positive=10*size, full_positive=40*size,
                   miss=size, full_miss=4*size, false_alarm=fp, full_false_alarm=fp+40*size,
                   roc_fp=fp-7*size, roc_bg_fp=33*size, roc_tp=9*size, roc_bg_tp=27*size,
                   roc_threshold=.4, roc_tie=1., quota=quota, queries=quota, ticks=ticks,
                   full_ticks=ticks+10*size, scored_queries=size)


def test_spatial_contrast_and_daily_constraints():
    rows = list(runs())
    report = m.summarize(rows, *ARGS)
    json.dumps(report, allow_nan=False)
    assert report == m.summarize(rows[::-1], *ARGS)
    assert len(m.POLICIES) == 10 and len(m.PAIRS) == 14
    assert m.DRAWS == 10_000 and m.TARGET == .9 and m.FPR_CAP == .8
    # Replay the same synthetic matched subset through the frozen earlier evaluator.
    old = [r for r in rows if r["policy"] in spatial.POLICIES]
    old.extend(dict(r, policy=a) for r in rows if r["policy"] == "global" for a in ("temporal", "peer"))
    baseline = spatial.summarize(old, *ARGS)
    for panel, previous in zip(report["panels"], baseline["panels"], strict=True):
        assert panel["groups"] == 12
        assert panel["summary"]["rl"]["fixed_fpr"] == .8
        assert panel["constraints"]["rl"] == {"pooled": True, "stable": True}
        assert panel["constraints"]["dual"] == {"pooled": False, "stable": False}
        assert tuple((x["candidate"], x["control"]) for x in panel["comparisons"]) == m.PAIRS
        primary = panel["comparisons"][0]
        assert primary["stable_constrained"] and primary["actual_groups"] == 12
        assert primary["delta"]["fixed_fpr"] == pytest.approx(-1/90)
        assert primary["delta"]["delay_seconds"] == -18
        assert primary["monthly"]["2025-01"]["wins"]["constrained"] == 2
        assert primary["monthly"]["2025-02"]["all_days"]["actual"]
        assert panel["interaction"]["delta"]["delay_seconds"] == -12
        assert panel["interaction"] == previous["interaction"]
        assert {k: v for k, v in primary.items() if k != "monthly"} == previous["comparisons"][0]


def test_one_bad_day_blocks_stability_despite_pooled_gain():
    rows = list(runs())
    for r in rows:
        if r["day"] == DAYS[0] and r["task"] == "sparse" and r["policy"] == "rl":
            r["ticks"] += 4
            r["full_ticks"] += 4
    report = m.summarize(rows, *ARGS)
    panel = next(p for p in report["panels"] if p["task"] == "sparse")
    pair = panel["comparisons"][0]
    assert pair["delta"]["delay_seconds"] == pytest.approx(-14.)
    assert pair["day_wins"]["actual"] == 2
    assert not pair["stable_constrained"] and not pair["stable_delay"]
    assert pair["monthly"]["2025-01"]["wins"]["delay"] == 1
    assert pair["monthly"]["2025-01"]["valid"]["constrained"] == 2
    assert pair["monthly"]["2025-02"]["all_days"]["constrained"]
    macro = report["breakdown"]
    assert macro["contrasts"][0]["delta"]["delay_seconds"] == pytest.approx(-16.)
    assert macro["counts"]["dual"]["queries"] == macro["counts"]["rl"]["queries"]
    sparse = macro["by_task"]["sparse"]
    assert sparse["month"]["2025-01"]["rl"]["delay_seconds"] == pytest.approx(65.)
    assert sparse["seed"]["7"]["rl"]["delay_seconds"] == pytest.approx(61.)
    assert sparse["contrasts"][0]["ci95"]["delay_seconds"][1] > 0


def test_absent_positives_keep_spend_and_prevent_inference():
    rows = list(runs())
    for r in rows:
        if r["day"] == DAYS[0]:
            r["full_positive"] -= r["positive"]
            r["full_miss"] -= r["miss"]
            r["positive"] = r["miss"] = 0
            for k in r:
                if k.startswith("roc_"):
                    r[k] = -1.
    report = m.summarize(rows, *ARGS)
    json.dumps(report, allow_nan=False)
    panel = report["panels"][0]
    assert panel["quota"] == sum(i*200 // m.PROFILES[panel["profile"]] for i in (1, 2, 3))
    assert panel["summary"]["rl"]["fixed_fnr"] == .1
    assert panel["summary"]["rl"]["fpr"] is None and not panel["matched_available"]
    primary = panel["comparisons"][0]
    assert primary["stable_actual"] is None and primary["stable_constrained"] is None
    month = primary["monthly"]["2025-01"]
    assert month["valid"]["constrained"] == 1 and month["all_days"]["constrained"] is None
    assert primary["day_valid"]["matched"] == 0


@pytest.mark.parametrize("fault", ("support", "charge", "path", "credit", "deadline",
                                   "quota", "duplicate", "population", "roc"))
def test_invalid_runs_fail_closed(fault):
    rows = list(runs())
    safe = next(r for r in rows if r["task"] == "sparse" and r["policy"] == "old_guard")
    if fault == "support":
        safe["n"] -= 1
    elif fault == "charge":
        safe["queries"] -= 1
    elif fault == "path":
        next(r for r in rows if r["policy"] == "global")["ticks"] += 1
    elif fault == "credit":
        safe["full_ticks"] = 231
    elif fault == "deadline":
        for r in rows:
            r["n"] = 25*DAYS.index(r["day"])+25
            r["false_alarm"] = r["roc_fp"] = 0
        safe["ticks"] = safe["full_ticks"] = 101
    elif fault == "quota":
        for r in rows:
            r["queries"] = r["quota"] = 1
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "population":
        for r in rows:
            if r["profile"] == "tight":
                r["n"] += 1
    elif fault == "roc":
        safe["roc_tp"] += .1
    with pytest.raises(ValueError):
        m.summarize(rows, *ARGS)
