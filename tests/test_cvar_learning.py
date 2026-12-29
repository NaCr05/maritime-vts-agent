"""Causal return estimation, tail-sensitive backups and guard eligibility."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.concurrent.env import Bid, BUCKETS, LAST
from src.agent_rl.cvar import control, metrics, objective as obj, returns
from src.agent_rl.world.dynamics import Trial, estimate, grants


def test_tail_hinge_includes_sunk_fees_once_and_penalizes_an_actual_miss():
    p = obj.Prices(fp=100., delay=3., query=20., tail=.2, guard=500., eta=1100.)
    # An FP on the fourth decision costs 1000 + 60 + 60 before surcharges.
    assert obj.terminal(0, True, 3, 2, p, 2000) == 1000 + 100 + 2 * 20
    assert obj.total("slow", False, "A", 3, 2, p) == 1120 + 100 + 9 + 40 + 40
    assert obj.total("slow", True, "C", 3, 2, p) == (
        4240 + 2000 + 500 + 9 + 40 + 2 * (4240 - 1100))
    assert obj.total("slow", True, "A", 3, 2, p) == 240 + 9 + 40
    assert obj.total("slow", False, "C", 0, 0, p) == 0


def test_training_var_matches_independent_empirical_tail():
    for n in (1, 4, 10, 11, 37, 1101):
        losses = np.random.default_rng(21).integers(0, 441, n) / 100
        _, tail = obj.empirical_tail(losses)
        assert tail == pytest.approx(metrics.cvar90(losses))
    with pytest.raises(ValueError):
        obj.empirical_tail([])


def test_dual_update_uses_the_binding_profile_and_ablation_masks():
    p = obj.Prices(query=0)
    row = dict(fpr=.29, delay=45, queries=.04, fnr=.21, ref_fnr=.15,
               eta=1.12, cvar=2.3, ref_cvar=2.1)
    reports = [row, dict(row, queries=.4, fnr=.04)]
    full, mean, unguarded = (obj.update(p, reports, "slow", v, 0)
                             for v in ("task_cvar", "mean_rl", "no_guard"))
    assert full.query > 0 and full.guard > 0 and full.fp > 0 and full.delay > p.delay
    assert full.tail > p.tail and full.eta == 1120
    assert mean == replace(full, tail=0)
    assert unguarded == replace(full, guard=0)
    low = dict(row, delay=0, fpr=0, fnr=0, cvar=0)
    assert obj.update(p, [low], "slow", "task_cvar", 1) == obj.Prices(
        delay=0, query=0, tail=0, eta=1120)


def test_guard_rejects_lower_loss_if_the_policy_misses_more():
    a = dict(loss=.4, fnr=.13, ref_fnr=.13, cvar=2., ref_cvar=2.,
             delay=41, queries=.3, fpr=.2)
    b = dict(a, loss=.1, fnr=.135)
    assert control.rank(a, "slow", "task_cvar") < control.rank(b, "slow", "task_cvar")
    assert control.rank(a, "slow", "no_guard") > control.rank(b, "slow", "no_guard")
    c = dict(a, loss=.1, cvar=2.1)
    assert control.rank(a, "slow", "task_cvar") < control.rank(c, "slow", "task_cvar")
    assert control.rank(a, "slow", "mean_rl") > control.rank(c, "slow", "mean_rl")


def _ask(signals, paid):
    if len(signals) == 1:
        return Bid("W", None if paid else 60.)
    if len(signals) == 2:
        if len(paid) == 2:
            return Bid("A")
        return Bid("W" if paid else "C", 80. if paid else None)
    return Bid("C")


def test_paired_return_telescopes_over_two_grants_and_keeps_failed_attempt():
    # The first paid reply fails. It still consumes an attempt.
    tape = returns.Tape((2, 2, 1), (0, 4, 0), True, (1, 1, 1))
    first, second = returns.branches(tape, _ask)
    assert first[2:] == (("C", 1, 0), ("C", 2, 1))
    assert second[2:] == (("C", 2, 1), ("A", 1, 2))
    p = obj.Prices()

    def cost(end):
        return obj.total("slow", True, *end, p)

    saving = sum(cost(before) - cost(after) for _, _, before, after in (first, second))
    assert saving == cost(first[2]) - cost(second[3])
    assert list(returns.branches(replace(tape, y=False), _ask)) == [first, second]


def test_calibration_suppresses_a_harmful_bid_without_observing_the_outcome():
    tape = returns.Tape((2, 2, 1), (0, 4, 0), True, (1, 1, 1))
    p = obj.Prices()
    correction = returns.fit_returns([tape] * 100, _ask, "slow", p)
    act = returns.adjust(_ask, correction)
    assert act((2,), ()) == Bid("W")
    assert act((1,), ()) == _ask((1,), ())  # unseen cell backs off
    assert act((2, 2), ((0, 0),)).value > 80
    before = correction.copy()
    scores = returns.diagnostic([tape], _ask, correction, "slow", p)
    assert scores["events"] == 2 and scores["task_mae"] < scores["raw_mae"]
    assert correction == before


def test_bellman_reserves_for_high_future_savings_only_if_no_refill():
    model = estimate([Trial(2, (900.,), (2, 2))] * 200)
    future = returns.plan(model, BUCKETS["tight"])
    assert grants((5.,), 1, future[7, 2, 1, 1]) == 0
    assert grants((5.,), 1, future[11, 2, 1, 1]) == 1
    assert grants((5.,), 1, future[LAST, 2, 1, 1]) == 1
