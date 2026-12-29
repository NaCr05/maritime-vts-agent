"""Audit exact parity by replay and risk denominators without AIS files."""
from itertools import product
import json

import pytest

from src.agent_rl.asymmetric import metrics
from src.agent_rl.listwise import metrics as previous


ARGS = ("day1", "day2"), ("slow",), ("tight",), (11, 23), (29, 53), ("base", "tie", "full")


def _rows():
    for day, task, profile, seed, tape, name in product(*ARGS):
        full, first = name == "full", day == "day1"
        calls = 3 if first else 1
        yield dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=name,
                   n=8, positive=4, miss=1 if full else 2, false_alarm=int(not full),
                   queries=calls, quota=calls, mandatory=int(first), failures=0, loss=.349,
                   ticks=18 + int(name == "base"), positive_ticks=10,
                   detected_ticks=9 if full else 5, by30=1,
                   exits=1 + int(first), alert_exits=int(first), clear_exits=1,
                   early_misses=int(first), early_false=int(first and not full))


def _report(rows, **kwargs):
    return metrics.summarize(rows, *ARGS, draws=100, **kwargs)


def test_paired_intervals_and_exit_denominators():
    report = _report(_rows())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["definitions"]["matched"] is True
    panel, = report["panels"]
    assert panel["groups"] == panel["matched_groups"] == 8
    old, = previous.summarize(_rows(), *ARGS, draws=100)["panels"]
    for name, pair in panel["paired"].items():
        assert pair["matched_groups"] == 8
        assert pair["joint_groups"] == (8 if name == "base" else 0)
        assert pair["stable"] == (name == "base")
        assert old["paired"][name].items() <= pair.items()
    full = panel["summary"]["full"]
    assert full["active_share"] == 3 / 4
    assert full["detected_delay_minutes"] == 30
    assert full["coverage_by30"] == 1 / 4
    assert full["clear_exit_rate"] == 1 / 8
    assert full["alert_exit_rate"] == 1 / 16
    assert full["early_miss_rate"] == .5 and full["early_false_rate"] == 0
    assert full["alert_exits"] == 4 and full["early_misses"] == 4
    assert panel["summary"]["base"]["early_false_rate"] == 1


def test_pooled_active_share_can_hide_unbalanced_groups():
    rows = list(_rows())
    for r in rows:
        if r["policy"] == "base" and r["day"] == "day1":
            r["mandatory"] = 2 if r["tape"] == 29 else 0
    with pytest.raises(ValueError, match="active query"):
        _report(rows)
    report = _report(rows, matched=False)
    assert report["definitions"]["matched"] is False
    panel, = report["panels"]
    assert panel["matched_groups"] == panel["paired"]["base"]["matched_groups"] == 4
    assert panel["paired"]["tie"]["matched_groups"] == 8
    assert {r["active_share"] for r in panel["summary"].values()} == {.75}
    rows[0]["queries"] -= 1
    with pytest.raises(ValueError, match="quota"):
        _report(rows, matched=False)


def test_no_positives_or_no_detections():
    for positives in (0, 4):
        rows = (dict(r, positive=positives, miss=positives, detected_ticks=0, by30=0,
                     positive_ticks=0, exits=0, alert_exits=0, clear_exits=0, early_misses=0,
                     early_false=0, queries=0, quota=0, mandatory=0) for r in _rows())
        panel, = _report(rows)["panels"]
        full = panel["summary"]["full"]
        assert full["detected_delay_minutes"] is None
        assert full["coverage_by30"] == (0 if positives else None)
        assert full["early_miss_rate"] is full["early_false_rate"] is full["active_share"] is None
        assert not panel["paired"]["base"]["joint_groups"]
        assert not panel["paired"]["base"]["stable"]


def test_joint_counts_require_no_loss_increase():
    rows = list(_rows())
    rows[2]["loss"] += .001
    panel, = _report(rows)["panels"]
    assert panel["paired"]["base"]["joint_groups"] == 7
    assert not panel["paired"]["base"]["stable"]


@pytest.mark.parametrize("patch", [
    dict(exits=1), dict(early_false=2), dict(early_misses=-1), dict(early_misses=True),
    dict(alert_exits=4, exits=5), dict(clear_exits=5, exits=6), dict(early_misses=2),
    dict(detected_ticks=3), dict(detected_ticks=9), dict(by30=3), dict(by30=1.),
    dict(positive_ticks=4), dict(positive_ticks=16), dict(ticks=9), dict(ticks=31),
    dict(loss=.3499),
])
def test_impossible_diagnostics(patch):
    rows = list(_rows())
    rows[0].update(patch)
    with pytest.raises(ValueError):
        _report(rows)
