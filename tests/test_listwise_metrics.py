"""Synthetic lists verify exact quota matching and simultaneous delay gains."""
from itertools import product
import json

import pytest

from src.agent_rl.listwise import metrics
from src.agent_rl.preference import metrics as previous

DAYS = tuple(f"d{i}" for i in range(6))
ARGS = DAYS, ("slow",), ("tight",), (1, 2), (3, 4), ("base", "tie", "full")


def _rows():
    for day, task, profile, seed, tape, policy in product(*ARGS):
        first, full = day == DAYS[0], policy == "full"
        n, quota = (10, 1) if first else (20, 3)
        yield dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=policy,
                   n=n, positive=n // 2, miss=1 if full else 2, false_alarm=0 if full else 1,
                   ticks=n + int(policy == "base"), queries=quota, quota=quota, failures=0,
                   loss=.3, mandatory=int(first), exits=int(full and not first))


def test_pooled_shares_and_strict_latency_reuse_prior_estimates():
    report = metrics.summarize(_rows(), *ARGS, draws=100)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert "strictly lower" in report["definitions"]["joint"]
    panel, = report["panels"]
    full = panel["summary"]["full"]
    assert full["active_share"] == 15 / 16 and full["exit_rate"] == 5 / 110
    assert panel["summary"]["base"]["exit_rate"] == 0
    old = previous.summarize(_rows(), *ARGS, draws=100)["panels"][0]
    assert old["daily"] == panel["daily"]
    assert old["paired"]["tie"]["stable"]
    for name in ("base", "tie"):
        pair = panel["paired"][name]
        assert pair["delta"] == old["paired"][name]["delta"]
        assert pair["ci95"] == old["paired"][name]["ci95"]
        assert pair["stable"] == (name == "base")
        assert pair["day_wins"]["joint"] == (6 if name == "base" else 0)
        assert pair["run_wins"]["joint"] == (4 if name == "base" else 0)


@pytest.mark.parametrize("daily", [True, False])
def test_tied_delay_on_one_day_or_seed_tape_prevents_stability(daily):
    rows = list(_rows())
    for r in rows:
        tie = r["day"] == "d3" if daily else (r["seed"], r["tape"]) == (1, 4)
        if tie and r["policy"] == "full":
            r["ticks"] += 1
    pair = metrics.summarize(rows, *ARGS, draws=1000)["panels"][0]["paired"]["base"]
    assert pair["ci95"]["delay_minutes"][1] < 0
    assert pair["day_wins"]["joint"] == (5 if daily else 6)
    assert pair["run_wins"]["joint"] == (4 if daily else 3)
    assert not pair["stable"]


def test_zero_quota_and_absent_positives():
    rows = (dict(r, queries=0, mandatory=0, quota=0, positive=0, miss=0) for r in _rows())
    panel = metrics.summarize(rows, *ARGS, draws=100)["panels"][0]
    assert panel["summary"]["full"]["active_share"] is None
    assert panel["paired"]["base"]["day_wins"]["joint"] == 0
    assert not panel["paired"]["base"]["stable"]


@pytest.mark.parametrize("patch", [dict(mandatory=2), dict(mandatory=-1), dict(exits=11),
                                   dict(exits=True), dict(exits=.5), dict(quota=2)])
def test_invalid_counts(patch):
    rows = list(_rows())
    rows[0].update(patch)
    with pytest.raises(ValueError):
        metrics.summarize(rows, *ARGS, draws=50)
