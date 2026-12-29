"""Synthetic paired days with different scored and whole-fleet supports."""
from itertools import product
import json

import numpy as np
import pytest

from src.agent_rl.traffic import metrics


ARGS = (("a", "b"), ("slow",), ("tight",), (11, 23), (101, 103), ("base", "tie", "joint"))


def _rows():
    for day, task, profile, seed, tape, policy in product(*ARGS):
        small, base = day == "a", int(policy == "base")
        n, pos, full_n, full_pos, calls = (4, 2, 20, 6, 2) if small else (30, 10, 60, 18, 9)
        miss = base if small else 1 + 2 * base
        false = base if small else 2 + base
        yield dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=policy,
                   n=n, positive=pos, miss=miss, false_alarm=false, ticks=n * (1 + base),
                   full_n=full_n, full_positive=full_pos, full_miss=miss + 1, full_false_alarm=false + 2,
                   full_ticks=50 if small else 130, full_positive_ticks=10 if small else 35,
                   queries=calls, quota=calls, failures=1, active=calls - base,
                   scored_queries=(2 if small else 4) - 2 * base, loss=.555555 * full_n)


def _panel(rows, draws=200):
    report = metrics.summarize(rows, *ARGS, draws)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["definitions"]["focal"] == "joint"
    panel, = report["panels"]
    return panel


def test_scored_errors_fleet_spend_and_day_cluster_uncertainty():
    panel = _panel(_rows(), draws=10000)
    assert (panel["n"], panel["positive"], panel["full_n"], panel["full_positive"]) == (34, 12, 80, 24)
    assert (panel["quota"], panel["groups"], panel["days"], panel["runs"]) == (11, 8, 2, 4)
    assert panel["summary"]["joint"] == pytest.approx(dict(
        fnr=1/12, fpr=2/22, delay_minutes=10, loss=.555555, queries=11/80, failures=2/80,
        active_share=1, scored_queries=6/34, full_fnr=3/24, full_fpr=6/56, full_delay_minutes=22.5))
    assert panel["summary"]["base"]["active_share"] == 9/11
    assert panel["daily"][0]["summary"]["joint"]["scored_queries"] == .5
    pair = panel["paired"]["base"]
    assert pair["delta"]["fnr"] == -3/12
    assert pair["delta"]["fpr"] == -2/22
    # Each extreme corresponds to drawing both replicates of just one day.
    assert pair["ci95"]["fnr"] == pytest.approx([-.5, -.2])
    assert pair["ci95"]["fpr"] == pytest.approx([-.5, -.05])
    assert pair["ci95"]["queries"] == [0, 0]
    assert pair["ci95"]["scored_queries"] == pytest.approx([2/30, .5])
    assert pair["day_wins"]["joint"] == 2 and pair["run_wins"]["joint"] == 4
    assert pair["joint_groups"] == 8 and pair["stable"]
    assert not panel["paired"]["tie"]["stable"]


@pytest.mark.parametrize("cause", ["day", "run", "loss", "delay"])
def test_joint_rules_block_mixed_or_tied_gains(cause):
    rows = list(_rows())
    for r in rows:
        if r["policy"] == "joint":
            if cause == "day" and r["day"] == "a":
                r["miss"] = 1
            elif cause == "run" and (r["seed"], r["tape"]) == (23, 101):
                r["false_alarm"] += 1
            elif cause == "loss":
                r["loss"] += 1e-6
            elif cause == "delay":
                r["ticks"] *= 2
    pair = _panel(rows)["paired"]["base"]
    assert not pair["stable"]
    if cause == "day":
        assert pair["day_wins"]["joint"] == 1 and pair["run_wins"]["joint"] == 4
    elif cause == "run":
        assert pair["day_wins"]["joint"] == 2 and pair["run_wins"]["joint"] == 3
    else:
        assert pair["joint_groups"] == 0


def test_undefined_scored_metrics_do_not_hide_a_fleet_day():
    rows = [dict(r, n=0, positive=0, miss=0, false_alarm=0, ticks=0, scored_queries=0)
            if r["day"] == "a" else r for r in _rows()]
    panel = _panel(rows)
    first = panel["daily"][0]["summary"]["joint"]
    assert first["queries"] == .1 and first["full_delay_minutes"] == 25
    assert first["fnr"] is first["fpr"] is first["delay_minutes"] is first["scored_queries"] is None
    pair = panel["paired"]["base"]
    assert pair["ci95"]["fnr"] == pytest.approx([-.2, -.2])
    assert not pair["stable"] and pair["joint_groups"] == 4
    panel = _panel(dict(r, positive=0, miss=0, full_positive_ticks=10 if r["day"] == "a" else 45,
                        scored_queries=0, queries=0,
                        quota=0, failures=0, active=0) for r in rows)
    assert panel["summary"]["base"]["active_share"] is None
    assert panel["paired"]["base"]["ci95"]["fnr"] == [None, None]
    assert not panel["paired"]["base"]["stable"]


def test_complete_pairs_and_robustness_to_row_order():
    rows = list(_rows())
    panel = _panel(rows)
    np.random.default_rng(1).shuffle(rows)
    assert panel == _panel(rows)
    for broken in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            _panel(broken)
    # Swapping a call between two runs conserves pooled spend but breaks parity.
    for r in rows:
        if r["policy"] == "base" and r["day"] == "b":
            r["queries"] = r["quota"] = r["quota"] + (1 if r["seed"] == 11 else -1)
    with pytest.raises(ValueError, match="quota"):
        _panel(rows)


@pytest.mark.parametrize("patch", [
    dict(policy="other"), dict(tape=-1), dict(seed=True), dict(n=5), dict(positive=3),
    dict(full_n=21), dict(full_positive=7), dict(n=4.), dict(full_positive_ticks=31),
    dict(full_miss=0), dict(full_false_alarm=0), dict(queries=3), dict(failures=3),
    dict(scored_queries=3), dict(active=3), dict(active=False), dict(ticks=21),
    dict(loss=True), dict(loss=-1), dict(loss=float("nan")), dict(full_ticks=5),
    dict(full_positive_ticks=29, ticks=2),  # cohort waits rule out the apparent fleet-wide bound
    dict(full_n=4, full_positive=2, full_ticks=8, full_positive_ticks=4, full_miss=1,
         full_false_alarm=1),  # no background ship to absorb two unscored calls
])
def test_inconsistent_counts_or_invalid_observations(patch):
    rows = list(_rows())
    rows[0].update(patch)
    with pytest.raises(ValueError):
        _panel(rows)


def test_task_profile_isolation_and_native_json_scalars():
    tasks, profiles = ("sparse", "slow"), ("tight", "medium")
    days, _, _, seeds, tapes, policies = ARGS
    rows = []
    for r, task, profile in product(_rows(), tasks, profiles):
        quota = r["quota"] + int(profile == "medium")
        rows.append(dict(r, task=task, profile=profile, queries=quota, quota=np.int64(quota),
                         loss=np.float64(r["loss"]), n=np.int32(r["n"]), seed=np.int64(r["seed"])))
    report = metrics.summarize(rows, days, tasks, profiles, seeds, tapes, policies, np.int32(100))
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert [(p["task"], p["profile"], p["quota"]) for p in report["panels"]] == [
        (t, b, 11 if b == "tight" else 13) for t, b in product(tasks, profiles)]
    assert all(p["paired"]["base"]["stable"] for p in report["panels"])


@pytest.mark.parametrize("options", [
    dict(days=("a", "a")), dict(profiles=()), dict(seeds=(True,)), dict(tapes=(1.5,)),
    dict(policies=("joint",)), dict(draws=0), dict(draws=True),
])
def test_invalid_protocol(options):
    kwargs = dict(zip(("days", "tasks", "profiles", "seeds", "tapes", "policies"), ARGS, strict=True))
    with pytest.raises(ValueError):
        metrics.summarize(_rows(), **(kwargs | options))
