"""Audit artificial days, including faults, oversubscribed waits and idle gaps."""
from dataclasses import replace

import numpy as np
import pytest

from docs.belief import ledger
from src.agent_rl.belief import flow, model
from src.agent_rl.recurrent.encoder import Panel
from src.agent_rl.traffic import prior


def run(task="slow", profile="medium", actor=flow.INITIAL, small=False):
    rng = np.random.default_rng(5298)
    arrival = np.array([7, 137]) if small else np.repeat([7, 8, 9, 29, 136, 137], [450, 63, 89, 31, 80, 68])
    rng.shuffle(arrival)
    n = len(arrival)
    observed = (prior.HISTORY*np.arange(6) + rng.integers(prior.HISTORY, size=(n, 6))) * prior.KINDS
    detail = rng.integers(1, 10, size=(n, 6))
    day = prior.Day(arrival, observed, detail, rng.random(n) < .3, {},
                    tuple(np.flatnonzero(arrival == t) for t in range(144)))
    panel = Panel(day, rng.uniform(.04, .8, size=(n, 6, 5)), rng.uniform(0., .8, size=144))
    table = rng.uniform(.03, .7, size=(prior.SIZE, 5))
    table[:, 1] *= .3
    dist = rng.uniform(.01, 1., size=(prior.HISTORY*6, 2, 9))
    law = model.Filter(dist / dist.sum(axis=2, keepdims=True))
    args = panel, task, profile, [19, 91], table, law
    row, path = flow.rollout(*args, actor, trace=True)
    return args, row, path


@pytest.mark.parametrize("task,profile,actor", [("slow", "tight", flow.SUPERVISED),
                                              ("sparse", "medium", flow.INFO),
                                              ("slow", "medium", flow.INITIAL)])
def test_reconstruct_both_decisions(task, profile, actor, monkeypatch):
    args, row, path = run(task, profile, actor)
    assert row["failures"] and row["denied"] and np.max(path.stop) == 5
    monkeypatch.setattr(flow, "rollout", lambda *_: pytest.fail("should not replay"))
    monkeypatch.setattr(model.Filter, "expected", lambda *_: pytest.fail("use the gain table"))
    ledger.check(*args, row, path)
    ledger.check(*args, row, path, actor=actor)


def test_no_purchases_or_outcomes():
    args, row, path = run(small=True)
    assert row["queries"] == 0 and row["information"] == 0
    ledger.check(*args, row, path, actor=flow.INITIAL)


@pytest.mark.parametrize("field", ["ticks", "denied", "failures", "scored_queries", "immediate",
                                   "information", "idle", "congestion", "full_n"])
def test_changed_row(field):
    args, row, path = run()
    row[field] += 1
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path, actor=flow.INITIAL)


@pytest.mark.parametrize("field", ["stop", "replies", "risk", "belief", "information"])
def test_changed_terminal_state(field):
    args, row, path = run()
    getattr(path, field)[0] += 1
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path)


def test_rank_and_capacity_checks():
    args, row, path = run()
    t, k, purchased, retained, capacity = path.ledger[0]
    assert len(purchased) > 1
    path.ledger[0] = (t, k, purchased[::-1], retained, capacity)
    # Same paid vessels but the reported ranking is wrong.
    ledger.check(*args, row, path)
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path, actor=flow.INITIAL)
    path.ledger[0] = (t, k, purchased, retained, capacity+1)
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path)
    path.ledger[0] = (t, k, purchased, retained[::-1], capacity)
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path)
    path.ledger[0] = (t, k, purchased, retained, capacity)
    retained[0] = retained[1]
    with pytest.raises(AssertionError):
        ledger.check(*args, row, path)


def test_unpurchased_and_failed_details_not_read():
    (panel, *args), row, path = run()
    day = panel.day
    paid = np.zeros_like(day.detail, dtype=bool)
    for t, _, ids, _, _ in path.ledger:
        paid[ids, t-day.arrival[ids]] = True
    success = np.random.default_rng(args[2]).random(paid.shape) >= .15
    assert np.any(paid & ~success)
    hidden = np.where(paid & success, day.detail, -10_000)
    modified = replace(panel, day=replace(day, detail=hidden))
    ledger.check(modified, *args, row, path, actor=flow.INITIAL)
