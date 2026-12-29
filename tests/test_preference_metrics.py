"""Day clustering, quota matching and joint acceptance on synthetic totals."""
from itertools import product
import json

import numpy as np
import pytest

from src.agent_rl.preference import metrics

DAYS = ("small", "large")
SEEDS = (7, 17)
TAPES = (13, 23)
POLICIES = ("base", "tie", "focus")


def _rows(days=DAYS):
    for day, policy, seed, tape in product(days, POLICIES, SEEDS, TAPES):
        small, base = day == "small", policy == "base"
        n, positive, quota = (10, 2, 2) if small else (100, 60, 15)
        miss, false = ((2, 3) if small else (15, 12)) if base else ((1, 2) if small else (9, 8))
        yield dict(day=day, task="slow", profile="tight", policy=policy, seed=seed, tape=tape,
                   n=n, positive=positive, quota=quota, queries=quota, failures=1,
                   miss=miss, false_alarm=false, ticks=n, loss=.75 * n)


def _report(rows, days=DAYS, draws=500):
    return metrics.summarize(rows, days, ("slow",), ("tight",), SEEDS, TAPES, POLICIES, draws)


def _pair(rows, days=DAYS):
    return _report(rows, days)["panels"][0]["paired"]["base"]


def test_micro_denominators_directions_and_traceability():
    report = _report(_rows(), draws=10000)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    panel, = report["panels"]
    assert (panel["days"], panel["runs"], panel["n"], panel["positive"], panel["quota"]) == (2, 4, 110, 62, 17)
    assert panel["summary"]["focus"] == pytest.approx(dict(
        fnr=10/62, fpr=10/48, delay_minutes=10, loss=.75, queries=17/110, failures=2/110))
    small, large = panel["daily"]
    assert small["day"] == "small" and small["summary"]["focus"]["fpr"] == .25
    assert large["day"] == "large" and large["summary"]["focus"]["fnr"] == .15
    pair = panel["paired"]["base"]
    assert pair["delta"]["fnr"] == pytest.approx(-7/62)
    assert pair["delta"]["fpr"] == pytest.approx(-5/48)
    assert pair["ci95"]["fnr"] == pytest.approx([-.5, -.1])
    assert pair["ci95"]["fpr"] == pytest.approx([-.125, -.1])
    assert pair["ci95"]["queries"] == [0., 0.]
    assert pair["day_wins"]["joint"] == 2 and pair["run_wins"]["joint"] == 4
    assert pair["stable"] and pair["day_wins"]["loss"] == 0
    assert not panel["paired"]["tie"]["stable"]


def test_seed_tape_exception_blocks_apparent_pooled_win():
    rows = list(_rows())
    for r in rows:
        if r["policy"] == "focus" and (r["seed"], r["tape"]) == (17, 13):
            r["miss"] = 2 if r["day"] == "small" else 15
    pair = _pair(rows)
    assert pair["ci95"]["fnr"][1] < 0 and pair["day_wins"]["joint"] == 2
    assert pair["run_wins"]["joint"] == 3 and not pair["stable"]


def test_one_day_exception_blocks_pooled_win_across_eleven_days():
    days = tuple(f"d{i}" for i in range(11))
    rows = [dict(r, false_alarm=12) if r["day"] == "d7" and r["policy"] == "focus" else r
            for r in _rows(days)]
    pair = _pair(rows, days)
    assert pair["ci95"]["fpr"][1] < 0 and pair["run_wins"]["joint"] == 4
    assert pair["day_wins"]["joint"] == 10 and not pair["stable"]


@pytest.mark.parametrize("field", ["ticks", "loss"])
def test_no_hidden_cost_increases(field):
    rows = list(_rows())
    for row in rows:
        if row["policy"] == "focus":
            row[field] += 1
    pair = _pair(rows)
    assert pair["day_wins"]["fnr"] == pair["day_wins"]["fpr"] == 2
    assert not pair["stable"] and pair["run_wins"]["joint"] == 0


def test_empty_classes_are_never_imputed_or_counted_as_wins():
    rows = [dict(r, positive=0, miss=0) if r["day"] == "small" else r for r in _rows()]
    report = _report(rows)
    panel = report["panels"][0]
    assert panel["daily"][0]["summary"]["focus"]["fnr"] is None
    pair = panel["paired"]["base"]
    assert pair["ci95"]["fnr"] == pytest.approx([-.1, -.1])
    assert pair["day_wins"]["joint"] == 1 and not pair["stable"]
    report = _report(dict(r, positive=r["n"], false_alarm=0) for r in _rows())
    pair = report["panels"][0]["paired"]["base"]
    assert pair["delta"]["fpr"] is None and pair["ci95"]["fpr"] == [None, None]
    assert not pair["stable"]
    json.dumps(report, allow_nan=False)


def test_complete_grid_and_reproducible_order():
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    rows = [dict(r, task=t, profile=p) for r, t, p in product(_rows(), tasks, profiles)]

    def report():
        return metrics.summarize(rows, DAYS, tasks, profiles, SEEDS, TAPES, POLICIES, 100)

    expected = report()
    assert [(r["task"], r["profile"]) for r in expected["panels"]] == list(product(tasks, profiles))
    np.random.default_rng(1).shuffle(rows)
    assert report() == expected
    rows.append(rows[0])
    with pytest.raises(ValueError):
        report()
    with pytest.raises(ValueError):
        _report(list(_rows())[1:])


@pytest.mark.parametrize("patch", [
    dict(n=11), dict(positive=3), dict(miss=3), dict(false_alarm=9), dict(ticks=-1),
    dict(queries=1), dict(quota=1, queries=1), dict(failures=3), dict(loss=float("nan")),
    dict(n=10.), dict(positive=True), dict(miss=1.5), dict(seed=False), dict(policy="unknown"),
])
def test_invalid_totals_or_unmatched_runs(patch):
    rows = list(_rows())
    rows[0].update(patch)
    with pytest.raises(ValueError):
        _report(rows)
