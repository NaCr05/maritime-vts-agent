"""Guarded scheduling must depend on revealed information alone."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.belief.model import Filter
from src.agent_rl.coverage import control as ctl, flow
from src.agent_rl.recurrent import encoder
from src.agent_rl.traffic import prior
from src.agent_rl.traffic.env import PROFILES
from src.agent_rl.utility import calibrate, flow as utility


def inputs(task="sparse", profile="medium", *, tiny=False):
    rng = np.random.default_rng(42088)
    arrival = np.array([7, 137]) if tiny else np.repeat([7, 8, 11, 80, 137], [37, 10, 11, 440, 60])
    rng.shuffle(arrival)
    n = len(arrival)
    signals = rng.integers(prior.HISTORY, size=(n, 6))
    public = (np.arange(6)*prior.HISTORY + signals) * prior.KINDS
    day = prior.Day(arrival, public, rng.integers(1, 10, size=(n, 6)), np.arange(n) % 3 == 0,
                    {}, tuple(np.flatnonzero(arrival == t) for t in range(144)))
    base = encoder.Panel(day, rng.uniform(.07, .6, (n, 6, 5)), rng.random(144))
    group = calibrate.Panel(base, {"dual": rng.uniform(.05, .95, (n, 6, 2))})
    table = rng.uniform(.08, .6, (prior.SIZE, 5))
    table[:, 1] *= .25
    probs = rng.uniform(.01, 1., (6*prior.HISTORY, 2, 9))
    probs /= probs.sum(2, keepdims=True)
    return (group, task, profile, [118, 7], table, Filter(probs), utility.Value(probs, .21),
            rng.uniform(-.08, .08, (2, 8)))


def test_only_subset_of_same_evidence_supervised_shortlist_can_wait():
    age = np.array([0, 4, 3, 0, 0, 0])
    margin = np.array([.44, .40, .39, .33, .10, .02])
    score = np.array([.1, 1., .5, .7, 2., 3.])
    # Physical capacity rules out #4, price rules out #5, deadline rules
    # out #1, then the actor can reorder the three remaining candidates.
    keep, denied = flow.project(age, margin, .05, score, 4, 2)
    assert denied == 1 and np.flatnonzero(keep).tolist() == [2, 3]
    score[3] = -.1
    keep, _ = flow.project(age, margin, .05, score, 4, 2)
    assert np.flatnonzero(keep).tolist() == [0, 2]
    assert not flow.project(age, margin, .05, score, 4, 0)[0].any()
    with pytest.raises(ValueError, match="Negative"):
        flow.project(age, margin, .05, score, 4, -1)


def test_two_stage_ties_by_original_admission():
    age = np.zeros(4, int)
    margin = np.array([.2, .3, .4, .2])
    keep, denied = flow.project(age, margin, .1, np.ones(4), 3, 2)
    assert denied == 1 and np.flatnonzero(keep).tolist() == [0, 1]


@pytest.mark.parametrize("task,grant", [("slow", 36), ("sparse", 23)])
@pytest.mark.parametrize("profile", PROFILES)
def test_prefix_wait_deadline_and_paid_service(task, grant, profile):
    args = inputs(task, profile)
    row, path = ctl.rollout(*args, trace=True)
    ctl.audit(*args, row, path)
    d = args[0].base.day
    paid = waiting = 0
    for t, k, _, kept, _ in path.ledger:
        paid += k
        waiting += len(kept)
        seen = (d.arrival <= t).sum()
        assert paid == seen // PROFILES[profile]
        assert waiting <= grant * seen // 20
    assert path.stop.max() <= 4 and waiting == row["full_ticks"]
    assert row["failures"] and row["denied"]


def test_empty_quota_and_end_of_day():
    args = inputs(tiny=True)
    row, path = ctl.rollout(*args, trace=True)
    ctl.audit(*args, row, path)
    assert not row["queries"] and path.ledger[-1][0] <= 141


def test_identity_and_unpaid_replies_never_change_actions(monkeypatch):
    args = inputs()
    group, _, _, tape, *_ = args
    _, path = ctl.rollout(*args, trace=True)
    day = group.base.day
    paid = np.zeros_like(day.detail, bool)
    for t, _, ids, _, _ in path.ledger:
        paid[ids, t-day.arrival[ids]] = True
    visible = paid & (np.random.default_rng(tape).random(paid.shape) >= .15)

    class Revealed:
        def __getitem__(self, key):
            assert visible[key].all()
            return day.detail[key]

    # No outcome labels in this synthetic day. Invert all scoring memberships.
    hidden = replace(day, scored=~day.scored, detail=Revealed())
    edited = replace(group, base=replace(group.base, day=hidden))
    args = edited, *args[1:]
    row, rerun = ctl.rollout(*args, trace=True)
    for x, y in zip(path.ledger, rerun.ledger, strict=True):
        for expected, actual in zip(x, y, strict=True):
            np.testing.assert_array_equal(expected, actual)

    def blocked(*args, **kwargs):
        pytest.fail("Ledger invoked scheduling code")

    for method in ("project", "purchase_score", "continue_score"):
        monkeypatch.setattr(flow, method, blocked)
    ctl.audit(*args, row, rerun)


def test_independent_audit_rejects_action_changes_and_reversed_purchases():
    args = inputs()
    row, path = ctl.rollout(*args, trace=True)
    actor = args[-1].copy()
    actor[1, 0] = -100.
    with pytest.raises(AssertionError, match="guarded allocation"):
        ctl.audit(*args[:-1], actor, row, path)
    t, k, ids, kept, cap = path.ledger[0]
    assert k > 1
    path.ledger[0] = (t, k, ids[::-1], kept, cap)
    with pytest.raises(AssertionError, match="purchase order"):
        ctl.audit(*args, row, path)


def test_separate_training_reconstructs_exactly_with_disabled_heads():
    group, task, profile, _, table, law, value, _ = inputs()
    day = group.base.day
    labels = {task: np.arange(len(day.arrival)) % 2 == 0}
    group = replace(group, base=replace(group.base, day=replace(day, labels=labels)))
    learned = ctl._fit(task, profile, 11, {"synthetic": group}, table, law, value)
    for arm in ctl.ARMS:
        record = learned[arm+"-11"]
        actor = ctl.reconstruct(task, arm, 11, ("synthetic",), record)
        if arm != "rl":
            assert not actor[int(arm == "query")].any()
        record["prices"][0] += .1
        with pytest.raises(ValueError, match="dual variables"):
            ctl.reconstruct(task, arm, 11, ("synthetic",), record)
