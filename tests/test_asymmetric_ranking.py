"""Soft supervision learns the full-day winner distribution without suffix ranks."""
from dataclasses import fields
from itertools import permutations

import numpy as np
import pytest

from src.agent_rl.asymmetric import ranking
from src.agent_rl.listwise import ranking as previous
from src.agent_rl.preference import desk, learning


def _trial(current, later):
    x = np.random.default_rng(3).normal(size=(len(current), 5))
    return learning.Trial(x, np.array(current), np.array(later), span=1, quota=1)


def test_only_first_rank_is_supervised_with_full_slate_weight():
    trial = _trial([.1, .2, .3], [.5, .1, 0.])
    ix, y, w = ranking.targets([trial], "soft")
    np.testing.assert_array_equal(ix, [[0, 1, 2, -1]])
    np.testing.assert_array_equal(w, [1.])
    expected = np.exp(-np.array([.6, .3, .3]) / previous.TEMPERATURE)
    np.testing.assert_allclose(y[0, :3], expected / expected.sum(), atol=1.e-14)
    assert 0 < y[0, 0] < y[0, 1] == y[0, 2] and y[0, 3] == 0
    full = previous.targets([trial], "listwise")
    assert len(full[2]) == 4 and full[2][0] == .5
    np.testing.assert_array_equal(y[0], full[1][0])
    np.testing.assert_array_equal(previous.targets([trial], "rank_sl")[1], [[0., .5, .5, 0.]])


def test_padded_soft_gradient_is_normalized_per_slate_and_matches_finite_differences():
    table = ranking.targets([_trial([0., .3], [.2, 0.]),
                             _trial([.2, .7, .1, 0.], [.4, 0., .1, .1])], "soft")
    ix, y, w = table
    np.testing.assert_array_equal(ix, [[0, 1, -1, -1], [2, 3, 4, 5]])
    np.testing.assert_array_equal(w, [.5, .5])
    assert not y[ix < 0].any()
    scores = np.array([.1, .6, -.7, .4, 1., .1])
    _, gradient = ranking.loss_grad(scores, table)
    for slate in (slice(None, 2), slice(2, None)):
        assert gradient[slate].sum() == pytest.approx(0., abs=1.e-12)
    eps = 1.e-6
    numerical = [(ranking.loss_grad(scores + d, table)[0] - ranking.loss_grad(scores - d, table)[0])
                 / (2 * eps) for d in np.eye(len(scores)) * eps]
    np.testing.assert_allclose(gradient, numerical, atol=2.e-9)


def test_soft_exchangeability_and_shift_invariance_for_all_four_action_orders():
    costs = np.array([.1, .4, .1, .6])
    scores = np.array([0., .1, .2, .3])

    def apply(order):
        table = ranking.targets([_trial(costs[order] + 1000, np.zeros(4))], "soft")
        return ranking.loss_grad(scores[order], table)

    loss, grad = ranking.loss_grad(scores, ranking.targets([_trial(costs, np.zeros(4))], "soft"))
    for p in permutations(range(4)):
        idx = list(p)
        other, changed = apply(idx)
        assert other == pytest.approx(loss)
        np.testing.assert_allclose(changed, grad[idx], atol=1.e-13)


def test_unchanged_models_match_frozen_optimizer_and_binary_soft_matches_listwise():
    for trials in ([_trial([.1, .4], [.1, 0.])],
                   [_trial([.1, .4], [.1, 0.]), _trial([.3, .1, 0., .4], [.4, 0., .2, .1])]):
        new = ranking.fit(trials, seed=31)
        old = previous.fit(trials, seed=31)
        assert tuple(new) == ("rank_sl", "soft", "local", "listwise")
        assert isinstance(new["soft"], previous.Ranker)
        for f in fields(previous.Ranker):
            for name in old:
                np.testing.assert_array_equal(getattr(new[name], f.name), getattr(old[name], f.name))
            if len(trials) == 1:
                np.testing.assert_array_equal(getattr(new["soft"], f.name),
                                              getattr(old["listwise"], f.name))
        if len(trials) > 1:
            assert not np.array_equal(new["soft"].head, new["listwise"].head)


def test_soft_policy_keeps_defer_as_a_legal_candidate_only_when_available():
    offers = tuple(desk.Offer((2,), (), .2, .2, True, False, .2) for _ in range(2))
    free = desk.Slate(7, 1, 0, 1, 2, 2, 2, 4, offers, (desk.DEFER, 0, 1), ())
    forced = desk.Slate(7, 1, 1, 1, 2, 2, 2, 4, offers, (0, 1), ())
    trial = learning.Trial(learning.design(free), np.array([0., .4, .5]), np.zeros(3), 1, 1)
    model = ranking.fit([trial], seed=31)["soft"]
    assert model.policy(0.)(free) == desk.DEFER
    assert model.policy(-100.)(free) in (0, 1)
    assert model.policy(100.)(forced) in (0, 1)


def test_soft_targets_reject_bad_slate_and_broadcasted_costs():
    for cost in ([], [1.], np.zeros(5), [.1, np.nan], [np.inf, 0.], [[0., 1.]]):
        with pytest.raises(ValueError):
            list(ranking.teacher(cost, "soft"))
    with pytest.raises(ValueError, match="Missing candidate"):
        ranking.targets([_trial([0., 1.], [.2])], "soft")
    with pytest.raises(ValueError):
        ranking.targets([], "soft")
