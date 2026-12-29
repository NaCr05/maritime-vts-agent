"""Small synthetic queues and Bellman backups, independent of the AIS panels."""
import numpy as np
import pytest

from src.agent_rl.concurrent import env
from src.agent_rl.concurrent.data import Record
from src.agent_rl.concurrent.env import Bid
from src.agent_rl.world import control, sim
from src.agent_rl.world.dynamics import Trial, estimate, grants, plan, state
from src.agent_rl.world.limits import LIMITS


def _ship(name, arrival=7, outcome="3"):
    return Record(name, "zone", arrival, "3" * 60 + outcome * 20)


def _ask(signals, paid):
    return Bid("W", 1) if not paid and len(signals) == 1 else Bid("C")


def test_counterfactual_prefixes_share_arrivals_and_never_read_labels():
    def trials(outcome):
        ships = [_ship("a", outcome=outcome), _ship("b"), _ship("c", 8)]
        return sim.interventions([ships], _ask, "slow", 11)

    rows = trials("3")
    assert rows == trials("0")
    # Each granted report resolves one current ship. The new arrival is
    # identical on all three branches, including after two grants.
    assert rows[0] == Trial(state(2, 2), (1, 1), (state(3, 1), state(2, 1), state(1, 1)))
    assert len(rows) == env.LAST - 7
    assert rows[-1] == Trial(0, (), (0,))
    with pytest.raises(ValueError, match="Interventions"):
        list(sim.replay([_ship("a")], "slow", 11, "tight", _ask, explore=(None, [])))


def test_intervention_support_and_shared_pooled_mean():
    with pytest.raises(ValueError, match="Incomplete"):
        estimate([Trial(5, (2, 1), (4, 2))])
    model = estimate([Trial(5, (2, 1), (4, 2, 0)), Trial(0, (), (0,))])
    for table in (model.conditional, model.pooled):
        np.testing.assert_allclose(table.sum(axis=-1), 1)
        assert table.min() >= 0
    matched = model.conditional[5, 2]
    np.testing.assert_allclose(matched.mean(axis=0), model.pooled[5, 2, 0])
    assert matched[2, 0] > matched[1, 0] == matched[0, 0]
    # An unseen state has no evidence for a grant effect.
    np.testing.assert_allclose(model.conditional[3], model.pooled[3])


def test_conditioning_changes_optimal_grant_and_refill_removes_reservation():
    # Buying the small bid prevents a large future demand. A planner blind
    # to that effect reserves its last token for the expected larger bid.
    model = estimate([Trial(2, (1,), (4, 0)), Trial(4, (100,), (4, 4)),
                      Trial(0, (), (0,))] * 2000)
    action = plan(model, env.BUCKETS["tight"])
    pooled = plan(model, env.BUCKETS["tight"], conditioned=False)
    assert grants((1,), 1, action[env.LAST - 1, 2, 1, 1]) == 1
    assert grants((1,), 1, pooled[env.LAST - 1, 2, 1, 1]) == 0
    assert grants((1,), 1, pooled[11, 2, 1, 1]) == 1  # UTC refill at 12
    assert not action[env.LAST].any()
    assert grants((4, 2), 2, (0, 4, 6)) == 2
    assert grants((4,), 0, (0,)) == 0


def test_myopic_ledger_matches_original_including_failures_and_refill(monkeypatch):
    monkeypatch.setattr(env, "failure", lambda *args: True)
    queue = [_ship("a"), _ship("b"), _ship("c", 11), _ship("d", 12)]
    expected = env.replay(queue, "slow", 29, "tight", "risk_sl", lambda _, s, p: _ask(s, p))
    rows = list(sim.replay(queue, "slow", 29, "tight", _ask))
    assert rows == list(expected)
    assert [r["failures"] for r in rows] == [1, 0, 0, 1]
    assert [r["denied"] for r in rows] == [0, 1, 1, 0]
    assert [r["loss"] for r in rows] == [0.03, 0.02, 0.02, 0.03]
    with pytest.raises(ValueError, match="Second call"):
        list(sim.replay(queue, "slow", 29, "tight", lambda *_: Bid("C", 1)))


def test_forecast_scores_realized_grant_on_next_tick_even_if_queue_empties():
    model = estimate([Trial(2, (1,), (2, 0))] * 25)
    probe = sim.Forecast(model)
    assert probe.report()["action_brier"] is None
    # The second vessel has no tokens and therefore no schedulable decision.
    rows = list(sim.replay([_ship("a"), _ship("b", 9)], "slow", 29, "tight", _ask,
                           forecast=probe))
    assert [r["path"] for r in rows] == ["QC", "WC"]
    score = probe.report()
    assert score["events"] == 1
    assert score["action_mae"] == pytest.approx(1 / 12)
    assert score["action_brier"] == pytest.approx(2 / 12 ** 2)
    assert score["pooled_mae"] == score["pooled_brier"] == 0.5


def test_projected_prices_and_feasibility_before_objective():
    task = "slow"
    fp, delay, query = LIMITS[task]
    caps = dict(fpr=fp, delay_minutes=delay, queries=query, objective=0.1)
    base = (0., 0., 0.)
    raised = control.update(base, caps, task, 0)
    assert all(x > 0 for x in raised)
    np.testing.assert_allclose(control.update(base, caps, task, 3), np.array(raised) / 2)
    slack = dict(caps, fpr=0., delay_minutes=0., queries=0., objective=0.8)
    assert control.update(raised, slack, task, 0) == base
    assert control.rank(slack, task) < control.rank(caps, task)
    for key in ("fpr", "delay_minutes", "queries"):
        violation = {**caps, key: caps[key] + 0.01, "objective": 0.}
        assert control.rank(caps, task) < control.rank(violation, task)
        raised_one = control.update(base, {**slack, key: violation[key]}, task, 0)
        assert sum(x > 0 for x in raised_one) == 1


def test_bellman_prices_and_legal_backoff_on_unseen_histories():
    train = [_ship(str(i)) for i in range(10)]
    solver = control.FittedQ(train, "slow", 11)
    tables = solver.solve((700., 10., 50.))
    # All-negative terminal labels make clearing free at every step.
    np.testing.assert_allclose(tables[0, ()][-1][0], [0, 1700, 30, 80])
    act = control.worker(tables, lambda *_: Bid("C"))
    for tick, paid in tables:
        unknown = (1,) * (tick + 1)
        reply = act(unknown, tuple((t, 0) for t in paid))
        assert reply == Bid("C")
        costs = tables[tick, paid][-1][0]
        if tick == env.DEADLINE:
            assert costs[control.risk.WAIT] == control.risk.UNAVAILABLE
        if tick in paid or len(paid) == 2:
            assert costs[control.risk.QUERY] == control.risk.UNAVAILABLE
