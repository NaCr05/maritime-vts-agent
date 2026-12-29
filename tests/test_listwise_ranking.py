"""Check the grouped ranking objectives against direct permutation enumeration."""
from collections import defaultdict
from itertools import permutations
from math import factorial

import numpy as np
import pytest

from src.agent_rl.listwise import ranking
from src.agent_rl.preference import desk, learning


def _enumerate(costs):
    """Accumulate next-item mass without the teacher's subset recursion."""
    n = len(costs)
    strength = np.exp(-np.asarray(costs) / ranking.TEMPERATURE)
    total, next_mass = 0., defaultdict(lambda: np.zeros(n))
    count = 0
    for order in permutations(range(n)):
        p = 1.
        for i, chosen in enumerate(order):
            p *= strength[chosen] / sum(strength[j] for j in order[i:])
        total += p
        count += 1
        for i, chosen in enumerate(order[:-1]):
            next_mass[tuple(sorted(order[i:]))][chosen] += p / (n - 1)
    assert count == factorial(n) and total == pytest.approx(1.)
    return next_mass


@pytest.mark.parametrize("costs", [[.2, .8], [.1, .1, .5], [.6, .2, 0., .2], [1.] * 4])
def test_every_remaining_set_matches_complete_permutations(costs):
    expected = _enumerate(costs)
    entries = list(ranking.teacher(costs, "listwise"))
    assert len(entries) == len(expected) == 2 ** len(costs) - len(costs) - 1
    assert sum(w for _, _, w in entries) == pytest.approx(1.)
    for ids, conditional, w in entries:
        mass = expected.pop(ids)
        assert w == pytest.approx(mass.sum())
        np.testing.assert_allclose(conditional, mass[list(ids)] / mass.sum(), atol=1e-14)
    assert not expected


def _trial(current, later):
    n = len(current)
    return learning.Trial(np.arange(n, dtype=float)[:, None], np.array(current), np.array(later), 0, 1)


@pytest.mark.parametrize("mode", ranking.MODES)
def test_padded_mixed_slates_have_correct_gradients_and_equal_state_weight(mode):
    trials = [_trial([1., .2], [.1, 1.]), _trial([.3, .2, .5, 0.], [.4, 0., .2, .2])]
    scores = np.array([.25, -.1, -1., .5, -.5, .75])
    table = ranking.targets(trials, mode)
    ix, y, weights = table
    assert weights[ix[:, 0] < 2].sum() == pytest.approx(.5)
    assert weights[ix[:, 0] >= 2].sum() == pytest.approx(.5)
    assert not y[ix < 0].any()
    loss, grad = ranking.loss_grad(scores, table)
    assert grad[:2].sum() == pytest.approx(0., abs=1e-12)
    assert grad[2:].sum() == pytest.approx(0., abs=1e-12)
    assert loss == pytest.approx(ranking.loss_grad(scores + 1000, table)[0])
    eps = 1e-6
    numerical = [(ranking.loss_grad(scores + d, table)[0] - ranking.loss_grad(scores - d, table)[0])
                 / (2 * eps) for d in np.eye(len(scores)) * eps]
    np.testing.assert_allclose(grad, numerical, atol=2e-9)


@pytest.mark.parametrize("mode", ranking.MODES)
def test_exchangeable_ties_and_permutations(mode):
    costs = np.array([.2, 0., .2, .7])
    order = np.array([2, 3, 1, 0])
    scores = np.array([.4, .7, .4, -.8])

    def objective(ids):
        trial = _trial(costs[ids], np.zeros(4))
        return ranking.loss_grad(scores[ids], ranking.targets([trial], mode))

    loss, grad = objective(np.arange(4))
    other, changed = objective(order)
    assert grad[0] == pytest.approx(grad[2]) and other == pytest.approx(loss)
    np.testing.assert_allclose(changed, grad[order], atol=1e-14)
    ids, y, weight = list(ranking.teacher([0., 1., 0., .3], "rank_sl"))[0]
    assert ids == (0, 1, 2, 3) and weight == 1.
    np.testing.assert_array_equal(y, [.5, 0., .5, 0.])


def test_invalid_candidates_and_features():
    for cost in ([], [1.], [0.] * 5, [0., np.nan], [np.inf, 1.], [[0., 1.]]):
        with pytest.raises(ValueError):
            list(ranking.teacher(cost, "listwise"))
    with pytest.raises(ValueError):
        list(ranking.teacher([0., 1.], "unknown"))
    with pytest.raises(ValueError):
        ranking.fit([], 1)
    trial = _trial([1., 2.], [2., 1.])
    trial.x[0] = np.inf
    with pytest.raises(ValueError):
        ranking.fit([trial], 1)
    with pytest.raises(ValueError):
        ranking.fit([_trial([1., 2.], [2., 1.])], 1, epochs=0)
    bad = learning.Trial(np.ones((3, 1)), np.zeros(2), np.zeros(2), 1, 1)
    with pytest.raises(ValueError):
        ranking.targets([bad], "local")


@pytest.mark.parametrize("field", ["current", "later"])
@pytest.mark.parametrize("bad", [None, .1, np.array([.1]), np.ones(3), np.ones((2, 1))])
def test_missing_or_broadcastable_returns_are_rejected(field, bad):
    arrays = dict(current=np.zeros(2), later=np.ones(2))
    arrays[field] = bad
    trial = learning.Trial(np.ones((2, 1)), **arrays, span=0, quota=1)
    for mode in ranking.MODES:
        with pytest.raises(ValueError, match="Missing candidate"):
            ranking.targets([trial], mode)


def test_optimization_learns_opposite_local_and_day_rankings():
    trials = [_trial([3., 2., 1., 0.], [0., 2., 4., 6.])]
    x = trials[0].x
    first = ranking.fit(trials, seed=13, epochs=1)
    fitted = ranking.fit(trials, seed=13)
    repeated = ranking.fit(trials, seed=13)
    for mode in ranking.MODES:
        targets = ranking.targets(trials, mode)
        scores = fitted[mode].predict(x)
        np.testing.assert_array_equal(scores, repeated[mode].predict(x))
        assert scores.argmax() == (3 if mode == "local" else 0)
        assert ranking.loss_grad(scores, targets)[0] < ranking.loss_grad(first[mode].predict(x), targets)[0]


@pytest.mark.parametrize("required", [0, 1])
def test_policy_returns_only_legal_actions_and_offsets_only_defer(required):
    offers = tuple(desk.Offer((2,), (), .2, .2, True, False, .2) for _ in range(3))
    actions = (0, 1, 2) if required else (desk.DEFER, 0, 1, 2)
    slate = desk.Slate(7, 1, required, 1, 2, 3, 3, 4, offers, actions, ())
    d = learning.design(slate).shape[1]
    model = ranking.Ranker(np.zeros(d), np.ones(d), np.zeros((d, 1)), np.zeros(1),
                           np.zeros(1), np.zeros(d))
    assert model.policy(1.)(slate) == actions[0]
    assert model.policy(-1.)(slate) == 0
