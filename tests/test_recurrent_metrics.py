"""Synthetic days with separate scored and background supports."""
from itertools import product
import json

import numpy as np
import pytest

from src.agent_rl.recurrent import metrics
from src.agent_rl.traffic import metrics as previous


ARGS = (("a", "b"), ("slow",), ("tight",), (11, 23), (101, 103), ("supervised", "rec_dual"))


def _rows():
    for day, task, profile, seed, tape, name in product(*ARGS):
        base = int(name == "supervised")
        n, pos, bg, bg_pos, quota = (6, 2, 8, 2, 3) if day == "a" else (21, 7, 11, 5, 6)
        yield dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=name,
                   n=n, positive=pos, miss=base, false_alarm=base, ticks=n * (1 + base),
                   full_n=n + bg, full_positive=pos + bg_pos, full_miss=base + 1,
                   full_false_alarm=base + 2, full_ticks=n * (1 + base) + 3 * bg,
                   full_positive_ticks=pos + bg_pos, loss=.5 * (n + bg), active=quota - 1,
                   queries=quota, quota=quota, scored_queries=2 - base, failures=1)


def _panel(rows, draws=200):
    report = metrics.summarize(rows, *ARGS, draws)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["definitions"]["focal"] == "rec_dual"
    panel, = report["panels"]
    return panel


def _pair(rows):
    return _panel(rows)["paired"]["supervised"]


def test_background_subtraction_before_pooling_and_valid_ties():
    panel = _panel(_rows(), 10000)
    result = panel["summary"]["rec_dual"]
    assert result["bg_fnr"] == 2 / 7
    assert result["bg_fpr"] == 4 / 12
    assert result["bg_delay_minutes"] == 30
    assert result["bg_queries"] == 5 / 19
    assert result["scored_queries"] == 4 / 27
    assert result["queries"] == 9 / 46
    assert panel["daily"][0]["summary"]["rec_dual"]["bg_fnr"] == .5
    assert panel["daily"][1]["summary"]["rec_dual"]["bg_queries"] == 4 / 11
    pair = panel["paired"]["supervised"]
    # A whole-day draw can select either date twice. All seed/tapes travel together.
    assert pair["ci95"]["bg_queries"] == pytest.approx([-1/8, -1/11])
    assert pair["ci95"]["bg_fnr"] == [0., 0.]
    assert pair["ci95"]["fnr"] == pytest.approx([-.5, -1/7])
    assert pair["stable"] and pair["stable_triple"] and pair["stable_protected"] and pair["stable_delay"]
    assert pair["joint_groups"] == 8
    for key, expected in (("day_wins", 2), ("run_wins", 4), ("group_wins", 8)):
        wins = pair[key]
        assert wins["triple"] == wins["joint"] == wins["protected"] == wins["delay_minutes"] == expected
        assert wins["bg_fnr"] == wins["bg_fpr"] == 0


@pytest.mark.parametrize("field", ["full_miss", "full_false_alarm"])
def test_background_deterioration_vetoes_apparent_scored_and_fleet_gains(field):
    rows = list(_rows())
    for r in rows:
        if r["policy"] == "rec_dual":
            r[field] += 1
            r["loss"] -= 1
    pair = _pair(rows)
    assert pair["stable_triple"] and pair["stable_delay"]
    assert pair["delta"]["full_fnr"] <= 0 and pair["delta"]["full_fpr"] <= 0
    assert not pair["stable_protected"] and not pair["stable"]
    assert pair["group_wins"]["protected"] == pair["joint_groups"] == 0


def test_one_bad_seed_tape_cannot_be_hidden_by_a_good_average():
    rows = list(_rows())
    for r in rows:
        if r["policy"] == "rec_dual":
            r["full_miss"] = 2 if (r["seed"], r["tape"]) == (11, 101) else 0
    pair = _pair(rows)
    assert pair["ci95"]["bg_fnr"][1] < 0
    assert pair["day_wins"]["protected"] == 2 and pair["run_wins"]["protected"] == 3
    assert pair["group_wins"]["protected"] == pair["joint_groups"] == 6
    assert not pair["stable"] and not pair["stable_protected"]


def test_one_date_without_background_positives_cannot_pass_protection():
    rows = list(_rows())
    for r in rows:
        if r["day"] == "a":
            r.update(full_positive=r["positive"], full_miss=r["miss"], full_positive_ticks=2)
    panel = _panel(rows)
    pair = panel["paired"]["supervised"]
    assert panel["daily"][0]["summary"]["rec_dual"]["bg_fnr"] is None
    assert pair["ci95"]["bg_fnr"] == [0, 0]
    assert pair["stable_triple"] and not pair["stable"] and not pair["stable_protected"]
    assert pair["day_wins"]["protected"] == 1 and pair["joint_groups"] == 4


def test_missing_background_completely_is_not_a_tie():
    rows = list(_rows())
    for r in rows:
        r.update(full_positive=r["positive"], full_n=r["n"], full_miss=r["miss"],
                 full_false_alarm=r["false_alarm"], full_ticks=r["ticks"],
                 scored_queries=r["queries"], full_positive_ticks=r["positive"])
    panel = _panel(rows)
    summary = panel["summary"]["rec_dual"]
    pair = panel["paired"]["supervised"]
    for key in ("bg_fnr", "bg_fpr", "bg_delay_minutes", "bg_queries"):
        assert summary[key] is None and pair["delta"][key] is None
        assert pair["ci95"][key] == [None, None]
    assert pair["stable_triple"] and not pair["stable_protected"] and not pair["stable"]
    assert pair["joint_groups"] == 0


@pytest.mark.parametrize("cause", ["loss", "delay", "miss", "false_alarm"])
def test_strict_and_non_strict_criteria(cause):
    rows = list(_rows())
    for r in rows:
        if r["policy"] != "rec_dual":
            continue
        if cause == "loss":
            r["loss"] += 1e-8
        elif cause == "delay":
            r["ticks"] += r["n"]
            r["full_ticks"] += r["n"]
        else:
            r[cause] += 1
            r["full_" + cause] += 1
    pair = _pair(rows)
    assert pair["stable_protected"] and not pair["stable"]
    assert pair["stable_delay"] == (cause != "delay")
    assert pair["stable_triple"] == (cause == "loss")
    assert pair["joint_groups"] == 0


def test_base_metrics_match_previous_day_bootstrap():
    rows = list(_rows())
    old, = previous.summarize(rows, *ARGS, 300)["panels"]
    np.random.default_rng(17).shuffle(rows)
    new = _panel(rows, 300)
    for policy in ARGS[-1]:
        for k in previous.FIELDS:
            assert new["summary"][policy][k] == old["summary"][policy][k]
    pair = new["paired"]["supervised"]
    for k in previous.FIELDS:
        assert pair["ci95"][k] == pytest.approx(old["paired"]["supervised"]["ci95"][k])


@pytest.mark.parametrize("change", [
    dict(queries=2), dict(full_miss=0), dict(full_false_alarm=0), dict(full_ticks=0),
    dict(queries=4, quota=4), dict(n=7), dict(full_positive=5), dict(scored_queries=4),
    dict(full_positive_ticks=29), dict(loss=float("nan")), dict(seed=True), dict(tape=-1),
])
def test_invalid_traffic_or_unequal_spend(change):
    rows = list(_rows())
    rows[0].update(change)
    with pytest.raises(ValueError):
        _panel(rows)


def test_missing_repeated_or_unknown_groups():
    rows = list(_rows())
    for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], policy="unknown")] + rows[1:]]:
        with pytest.raises(ValueError):
            _panel(bad)


@pytest.mark.parametrize("draws", [True, 0, -.5])
def test_bad_draw_parameters(draws):
    with pytest.raises(ValueError):
        _panel(_rows(), draws)
