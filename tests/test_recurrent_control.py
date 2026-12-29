"""Check recurrent gradients, masked observations and the constrained updates."""
from dataclasses import replace

import numpy as np
import pytest

from docs.traffic.verify import check_path
from src.agent_rl.exchange import gru
from src.agent_rl.traffic import data, prior
from src.agent_rl.recurrent import benchmark as b, controller as c, encoder, env, train


@pytest.fixture
def panel():
    records = [data.Record(str(i), "N24W084", 9 + i % 6, "4" * 10 + ("000.3.44.0" * 5) +
                           ("0" if i % 2 else ".") * 20, i % 3 == 0) for i in range(240)]
    day = prior.prepare(records)
    rng = np.random.default_rng(40)
    model = {"ship": gru._init(6, 5, 5, rng), "fleet": gru._init(3, 4, 1, rng)}
    return encoder.encode(day, model), model


@pytest.mark.parametrize("key", ("x", "bias", "candidate", "gates", "out", "offset"))
def test_all_prefix_gru_gradients(key):
    rng = np.random.default_rng(0)
    model = gru._init(4, 3, 5, rng)
    x, y = rng.normal(size=(7, 6, 4)), rng.random((7, 6, 5))
    _, g = encoder._sequence(model, x, y)
    v = rng.normal(size=model[key].shape)

    def loss(e):
        return encoder._sequence(dict(model, **{key: model[key] + e * v}), x, y)[0]

    derivative = (loss(1e-5) - loss(-1e-5)) / 2e-5
    assert derivative == pytest.approx((g[key] * v).sum(), abs=1e-8)


def test_recurrent_gradient_across_idle_slots():
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(7, c.DESK))
    obs[:, 0] = 1.
    obs[2:4] = 0.
    w = c.initial(7, (0., 0.))[1]
    upstream = rng.normal(size=(7, c.HIDDEN))
    upstream[2:4] = 0.

    def run(weights):
        inputs, h = [], np.zeros((7, c.HIDDEN))
        for j, x in enumerate(obs):
            inputs.append(np.concatenate([x, h[j - 1]]))
            h[j] = np.tanh(inputs[-1] @ weights) if x[0] else h[j - 1]
        return np.array(inputs), h, np.sum(h * upstream)

    x, h, _ = run(w)
    grad = c.bptt(x, h, w, upstream)
    v = rng.normal(size=w.shape)
    measured = (run(w + v * 1e-6)[2] - run(w - v * 1e-6)[2]) / 2e-6
    assert measured == pytest.approx(np.sum(grad * v), abs=1e-7)


def test_future_arrivals_and_free_signals_do_not_reach_earlier_features(panel):
    x, model = panel
    day = x.day
    arrival, observed = day.arrival.copy(), day.observed.copy()
    arrival[arrival > 11] += 2
    observed[:, 3:] = 0
    y = encoder.encode(replace(day, arrival=arrival, observed=observed), model)
    np.testing.assert_array_equal(x.pressure[:12], y.pressure[:12])
    np.testing.assert_array_equal(x.forecasts[day.arrival <= 11, :3],
                                  y.forecasts[day.arrival <= 11, :3])
    assert not np.array_equal(x.pressure, y.pressure)


@pytest.mark.parametrize("task", ("slow", "sparse"))
def test_hidden_groups_delayed_outcomes_and_ledger(panel, task):
    x, _ = panel
    model = c.initial(11, (0., 0.))
    table = prior.fit([x.day], task)
    row, path = env.rollout(x, task, "medium", 32, table, model, trace=True)
    check_path(x.day, task, "medium", 32, row, path)
    assert path.errors.sum(0).tolist() == train.error_counts(row).tolist()
    other = replace(x, day=replace(x.day, scored=~x.day.scored, labels={task: ~x.day.labels[task]}))
    alt, second = env.rollout(other, task, "medium", 32, table, model, trace=True)
    assert path.ledger == second.ledger and row["n"] != alt["n"]
    np.testing.assert_array_equal(path.states, second.states)
    np.testing.assert_array_equal(path.charges[:16], second.charges[:16])
    assert row["scored_queries"] + alt["scored_queries"] == row["queries"]


def test_unpurchased_info_and_later_bulletins_hidden(panel):
    x, _ = panel
    table = prior.fit([x.day], "slow")
    model = c.initial(32, (.2, 0.))
    _, a = env.rollout(x, "slow", "tight", 5, table, model, trace=True)
    detail = (x.day.detail % 9) + 1
    ids = list(a.ledger[0][2])
    detail[ids, 0] = x.day.detail[ids, 0]
    _, b = env.rollout(replace(x, day=replace(x.day, detail=detail)),
                       "slow", "tight", 5, table, model, trace=True)
    assert a.ledger[0] == b.ledger[0]


def _cost(errors):
    return env.Path(None, None, np.zeros(2), None, [], None,
                    np.array([errors, [0, 0, 0, 0]]), np.array([4, 10, 5, 20]))


def test_independent_prices_projection_and_normalization():
    path, ref = _cost([2, 1, 3, 2]), _cost([1, 3, 1, 2])
    prices = np.array([3.8, .1, .2, .4])
    adjusted, nxt, gap = train.dual_update(prices, [path], [ref])
    np.testing.assert_allclose(gap, [.25, -.2, .4, 0.])
    np.testing.assert_allclose(nxt, [train.MAX_DUAL, 0, 2.6, .4])
    assert adjusted[0].shaped.sum() == pytest.approx(-39 * (gap @ prices))
    assert path.shaped.sum() == 0.
    off, zero, _ = train.dual_update(np.zeros(4), [path], [ref], False)
    assert not zero.any() and not off[0].shaped.any()
    with pytest.raises(ValueError):
        train.dual_update(prices, [path], [replace(ref, support=np.zeros(4))])
    with pytest.raises(ValueError):
        bad = replace(ref, support=np.array([1, 2, 0, 3]))
        train.dual_update(prices, [bad], [bad])


def test_guard_prefers_feasible_even_if_infeasible_is_faster():
    ref = dict(rates=[.2] * 4, support=[10] * 4, loss=1., delay=20.)
    candidates = [dict(ref, delay=10., loss=1.1), dict(ref, delay=14.),
                  dict(ref, rates=[.2, .2, .3, .2], delay=9.)]
    assert train.choose([dict(metrics=r) for r in candidates], ref) == 1
    assert [train.eligible(r, ref) for r in candidates] == [False, True, False]
    assert not train.eligible(ref, ref)
    with pytest.raises(ValueError):
        train.exceeds(dict(ref, support=[9] * 4), ref)


def test_recurrent_control_really_updates_all_three_heads(panel):
    x, _ = panel
    table = prior.fit([x.day], "slow")
    model = c.initial(23, train.GRID[0])
    ref = train.references([x, x], "slow", "tight", table, model)
    target = train.validation([x, x], "slow", "tight", table, model)
    calibration = dict(choice=0, candidates=[target])
    fit = train.learn([x, x], [x, x], "slow", "tight", table, calibration, ref,
                      "rec_dual", 23, epochs=2)
    best = fit["history"][-1]
    diff = np.array(best["actor"]) - model[0]
    assert np.all(np.abs(diff).sum(1) > 0)
    assert not np.allclose(best["memory"], model[1]) and any(best["critic"])
    assert len(fit["steps"]) == 2
    with pytest.raises(ValueError):
        b.restore(fit, "rec_dual", target, 23)
