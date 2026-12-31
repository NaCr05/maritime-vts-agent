"""Synthetic tests of observable interrupts, elapsed costs, reserves and delayed alerts."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.belief.model import Filter
from src.agent_rl.coverage import flow as old
from src.agent_rl.event import flow, ledger, risk
from src.agent_rl.recurrent import encoder
from src.agent_rl.traffic import prior
from src.agent_rl.traffic.env import PROFILES
from src.agent_rl.utility import calibrate, flow as utility


def inputs(task="sparse", profile="medium", *, tiny=False):
    rng = np.random.default_rng(42088)
    arrival = np.array([7, 137]) if tiny else np.repeat([7, 8, 11, 16, 80, 137], [237, 10, 11, 144, 440, 60])
    rng.shuffle(arrival)
    n = len(arrival)
    signal = rng.integers(3, size=(n, 6))
    signal[::2] = 0
    public = (np.arange(6)*prior.HISTORY + signal)*prior.KINDS
    day = prior.Day(arrival, public, rng.integers(1, 10, size=(n, 6)), np.arange(n) % 3 == 0,
                    {task: np.arange(n) % 2 == 0}, tuple(np.flatnonzero(arrival == t) for t in range(144)))
    base = encoder.Panel(day, rng.uniform(.07, .6, (n, 6, 5)), rng.random(144))
    group = calibrate.Panel(base, {"dual": rng.uniform(.05, .95, (n, 6, 2))})
    table = rng.uniform(.08, .6, (prior.SIZE, 5))
    table[:, 1] *= .25
    probs = rng.uniform(.01, 1., (6*prior.HISTORY, 2, 9))
    probs /= probs.sum(2, keepdims=True)
    actor = rng.uniform(-.04, .04, (3, 8))
    actor[2, 0] = 1.4
    return (group, task, profile, [118, 7], table, Filter(probs), risk.Value(probs),
            dict(threshold=.21, feasible=True), actor)


@pytest.mark.parametrize("task,grant", [("slow", 36), ("sparse", 23)])
@pytest.mark.parametrize("profile", PROFILES)
def test_trace_balances_every_elapsed_tick_and_released_reserves(task, grant, profile):
    args = inputs(task, profile)
    row, path = flow.rollout(*args, trace=True)
    ledger.audit(*args, row, path)
    assert row["cut_updates"] and row["hold3"] and row["interrupts"] and row["slept"]
    assert row["visits"] + row["slept"] == row["full_n"] + row["full_ticks"]
    day = args[0].base.day
    paid = spent = 0
    for tick, k, ids, kept, cap in path.ledger:
        seen = (day.arrival <= tick).sum()
        paid += k
        spent += len(kept)
        assert paid == seen // PROFILES[profile] and spent <= seen*grant//20
        assert len(kept) <= cap and (path.actions[ids, tick-day.arrival[ids]] >= 0).all()
    assert path.stop.max() <= 4 and spent == row["full_ticks"]


def test_fixed_single_tick_matches_legacy_with_every_failure():
    args = inputs()
    *base, value, init, actor = args
    actor = flow.MYOPIC
    cut = init["threshold"]
    row, path = flow.rollout(*base, value, cut, actor, online=False, single=True, trace=True)
    ledger.audit(*base, value, cut, actor, row, path, online=False, single=True)
    ref, prior_path = old.rollout(*base, utility.Value(value.probabilities, cut), actor[:2], trace=True)
    assert ref == {k: v for k, v in row.items() if k not in flow.FIELDS}
    assert not any(row[k] for k in ("hold2", "hold3", "released", "slept", "cut_updates", "infeasible_flags"))
    for x, y in zip(path.ledger, prior_path.ledger, strict=True):
        for a, b in zip(x, y, strict=True):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(path.score, calibrate.decision(base[0], base[1], prior_path, base[4], "dual"))


def test_tiny_no_grants_and_late_arrival():
    args = inputs(tiny=True)
    row, path = flow.rollout(*args, trace=True)
    ledger.audit(*args, row, path)
    assert not row["queries"] and not row["cut_updates"]


def test_layered_extensions_never_exceed_worst_case_future_capacity():
    n = 150
    age = np.zeros(n, int)
    score = np.ones(n)
    reserved = np.zeros(n, int)
    grants, denied = flow.allocate(age, score, .1, score, score, reserved, 144, 1000)
    assert denied == 6 and (grants == 3).sum() == 96 and (grants == 1).sum() == 48
    reserved[:73] = 2
    grants, denied = flow.allocate(age, score, .1, score, score, reserved, 144, 1000)
    assert (grants >= 2).sum() == 23 and not grants[:73].any()
    age[73:] = 3
    grants, _ = flow.allocate(age, score, .1, score, score, reserved, 144, 30)
    assert grants.max() == 1 and grants.sum() == 30
    with pytest.raises(ValueError, match="Unfunded"):
        flow.allocate(age, score, .1, score, score, reserved, 72, 100)


def test_untaken_messages_and_memberships_never_drive_trajectory(monkeypatch):
    args = inputs()
    group, _, _, tape, *_ = args
    _, path = flow.rollout(*args, trace=True)
    d = group.base.day
    paid = np.zeros_like(d.detail, bool)
    for t, _, ids, _, _ in path.ledger:
        paid[ids, t-d.arrival[ids]] = True
    success = paid & (np.random.default_rng(tape).random(paid.shape) >= .15)

    class Revealed:
        def __getitem__(self, key):
            assert success[key].all()
            return d.detail[key]

    masked = replace(d, scored=~d.scored, detail=Revealed())
    edited = replace(group, base=replace(group.base, day=masked))
    rerun, after = flow.rollout(edited, *args[1:], trace=True)
    for field in ("actions", "score", "cut", "alert", "stop", "replies"):
        np.testing.assert_array_equal(getattr(path, field), getattr(after, field))

    def blocked(*args, **kwargs):
        pytest.fail("Ledger invoked environment or controller")

    monkeypatch.setattr(flow, "allocate", blocked)
    monkeypatch.setattr(flow, "_preferences", blocked)
    monkeypatch.setattr(risk.Controller, "advance", blocked)
    monkeypatch.setattr(risk.Value, "expected", blocked)
    ledger.audit(edited, *args[1:], rerun, after)


def test_label_updates_cannot_reach_past_decisions():
    args = inputs()
    group, task = args[:2]
    d = group.base.day
    _, before = flow.rollout(*args, trace=True)
    edit = replace(d, labels={task: ~d.labels[task]})
    edited = replace(group, base=replace(group.base, day=edit))
    _, after = flow.rollout(edited, *args[1:], trace=True)
    past = d.arrival + np.arange(6)[:, None] < d.arrival.min() + risk.LAG
    np.testing.assert_array_equal(before.actions[past.T], after.actions[past.T])
    assert np.any(before.cut != after.cut)


def test_audit_rejects_modified_cuts_durations_and_release_counts():
    args = inputs()
    row, path = flow.rollout(*args, trace=True)
    with pytest.raises(AssertionError, match="thresholds"):
        ledger.audit(*args, row, replace(path, cut=path.cut+.001))
    with pytest.raises(AssertionError):
        ledger.audit(*args, dict(row, released=0), path)
    actions = path.actions.copy()
    actions[actions == 3] = 1
    with pytest.raises(AssertionError):
        ledger.audit(*args, row, replace(path, actions=actions))
    actor = args[-1].copy()
    actor[1, 0] = -100.
    with pytest.raises(AssertionError, match="grant or timer"):
        ledger.audit(*args[:-1], actor, row, path)


def test_duration_and_stop_heads_change_real_options():
    args = inputs()
    actor = args[-1].copy()
    actor[2, 0] = -100.
    one, _ = flow.rollout(*args[:-1], actor)
    assert one["hold1"] and not one["hold2"] and not one["hold3"]
    actor[1, 0] = -100.
    stop, _ = flow.rollout(*args[:-1], actor)
    assert not stop["full_ticks"] and one["queries"] == stop["queries"]
