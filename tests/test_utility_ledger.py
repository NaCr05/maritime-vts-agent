"""Independent utility-ledger tests with no real outcomes or identity inputs."""
from dataclasses import replace

import numpy as np
import pytest

from docs.belief import ledger as baseline
from docs.utility import ledger
from src.agent_rl.belief import model
from src.agent_rl.recurrent import encoder
from src.agent_rl.traffic import prior
from src.agent_rl.utility import calibrate, flow


def run(task="slow", profile="medium", *, tiny=False, myopic=False):
    rng = np.random.default_rng(6553)
    arrivals = np.array([7, 137]) if tiny else np.repeat([7, 8, 9, 101, 137], [710, 16, 51, 53, 71])
    rng.shuffle(arrivals)
    n = len(arrivals)
    public = (np.arange(6)*prior.HISTORY + rng.integers(prior.HISTORY, size=(n, 6))) * prior.KINDS
    day = prior.Day(arrivals, public, rng.integers(1, 10, size=(n, 6)), rng.random(n) < .25,
                    {}, tuple(np.flatnonzero(arrivals == t) for t in range(144)))
    base = encoder.Panel(day, rng.uniform(.03, .8, (n, 6, 5)), rng.random(144))
    group = calibrate.Panel(base, {"dual": rng.uniform(.02, .98, (n, 6, 2))})
    table = rng.uniform(.01, .7, (prior.SIZE, 5))
    table[:, 1] *= .5
    probs = rng.uniform(.01, 1., (6*prior.HISTORY, 2, 9))
    probs /= probs.sum(2, keepdims=True)
    actor = flow.MYOPIC if myopic else rng.uniform(-.3, .3, (2, 8))
    args = (group, task, profile, [91, 14], table, model.Filter(probs), flow.Value(probs, .22), actor)
    return args, *flow.rollout(*args, trace=True)


@pytest.mark.parametrize("task,profile,myopic", [("slow", "tight", True),
                                               ("sparse", "medium", False)])
def test_audit_uses_only_paid_successes_and_no_action_code(task, profile, myopic, monkeypatch):
    args, row, path = run(task, profile, myopic=myopic)
    assert row["failures"] and row["denied"] and np.max(path.stop) == 5
    group, _, _, tape, *_ = args
    day = group.base.day
    paid = np.zeros_like(day.detail, bool)
    for t, _, ids, _, _ in path.ledger:
        paid[ids, t-day.arrival[ids]] = True
    visible = paid & (np.random.default_rng(tape).random(paid.shape) >= .15)

    class VisibleOnly:
        def __getitem__(self, key):
            np.testing.assert_array_equal(key, visible)
            return day.detail[key]

    def blocked(*args, **kwargs):
        pytest.fail("Audit cannot invoke a policy or likelihood lookup method")

    for name in ("rollout", "purchase_score", "continue_score", "boundary_distance"):
        monkeypatch.setattr(flow, name, blocked)
    monkeypatch.setattr(flow.Value, "expected", blocked)
    monkeypatch.setattr(model.Filter, "expected", blocked)
    censored = replace(group, base=replace(group.base, day=replace(day, detail=VisibleOnly())))
    ledger.check(censored, *args[1:], row, path)


def test_empty_quota_and_long_gaps():
    args, row, path = run(tiny=True)
    assert not row["quota"]
    ledger.check(*args, row, path)


def test_reversed_purchase_order_rejected_even_with_unchanged_totals():
    args, row, path = run()
    now, k, buyers, waiting, cap = path.ledger[0]
    assert k > 1
    path.ledger[0] = (now, k, buyers[::-1], waiting, cap)
    baseline.check(args[0].base, *args[1:6], row, path)
    with pytest.raises(AssertionError, match="purchase order"):
        ledger.check(*args, row, path)


def test_denials_reconcile_with_wait_requests():
    args, row, path = run()
    assert row["denied"] > 0
    row["denied"] -= 1
    baseline.check(args[0].base, *args[1:6], row, path)
    with pytest.raises(AssertionError, match="denial count"):
        ledger.check(*args, row, path)


@pytest.mark.parametrize("head,message", [(0, "purchase order"), (1, "waiting allocation")])
def test_altered_query_and_wait_policy_rejected(head, message):
    args, row, path = run()
    actor = args[-1].copy()
    actor[head, 0] = -100.
    with pytest.raises(AssertionError, match=message):
        ledger.check(*args[:-1], actor, row, path)


def test_precision_and_admission_tie_breakers():
    ship = np.array([2, 0, 1, 3])
    age = np.array([0, 0, 1, 1])
    tick = np.repeat(8, 4)
    score = np.array([.2 + 1e-9, .2, .2, .2])
    funded = np.full(144, 3)
    allowed = np.ones(4, bool)
    q = ledger._rank(ship, age, tick, allowed, score, funded, 8)
    w = ledger._rank(ship, age, tick, allowed, score, funded, 10)
    assert ship[q].tolist() == [1, 3, 0]
    assert ship[w].tolist() == [2, 1, 3]
