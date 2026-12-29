"""The same service clock and action rules must yield auditable counterfactuals."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from docs.nprank.verify import Ledger
from src.agent_rl.nprank import benchmark as b, control as c, rank
from src.agent_rl.scheduling import env


def test_average_main_effects_are_independent_of_intercept_and_interaction():
    loss = [4 + 2*q - 3*w + 7*q*w for q,w in c.SIGNS]
    np.testing.assert_allclose(c.effects(loss), [4, -6])
    center = np.zeros((2,3))
    next_actor = c.update(center, center, np.ones_like(center), loss)
    assert np.all(next_actor[0] < 0) and np.all(next_actor[1] > 0)
    np.testing.assert_array_equal(c.update(center, center, np.ones_like(center), [1]*4), center)


@pytest.mark.parametrize("q,w", [(False,False), (True,False), (False,True), (True,True)])
def test_interventions_preserve_disabled_heads(q,w):
    ref = (np.zeros((2,env.c.WIDTH)), np.zeros(3))
    model = (np.ones_like(ref[0]), np.ones_like(ref[1]))
    actor, memory = c.intervene(ref, model, q, w)
    np.testing.assert_array_equal(actor[0], np.full(env.c.WIDTH, q))
    np.testing.assert_array_equal(actor[1], np.full(env.c.WIDTH, w))
    assert np.all(memory == (q or w))
    assert not np.shares_memory(actor, model[0])
    ref[0][1,-1] = 1
    with pytest.raises(ValueError):
        c.intervene(ref, model, q, w)


def test_equal_spend_is_required_per_clock_tick():
    def make(time, ids):
        return SimpleNamespace(ledger=[(time,len(ids),ids,None)], stop=np.arange(4))
    r = make(8, [0, 1])
    changed = make(8, [2, 1])
    mask = np.arange(4) < 2
    assert b.changes(changed, r, mask)["shifted_queries"] == 1
    with pytest.raises(ValueError):
        b.changes(make(9, [0, 1]), r, mask)
    with pytest.raises(ValueError):
        b.changes(make(8, [0]), r, mask)


def test_ledger_and_readout_are_separable():
    shared, tables, models, cuts = b.prev.fitted(b.prev.ROOT)
    task, p, s = "slow", "tight", c.SEEDS[0]
    day = rank.panel(rank.VALID[0], shared)
    ref = models[task, p, s]["supervised"]
    row, path = env.rollout(day, task, p, 461, tables[task], ref, cuts[task,p], trace=True)
    x = rank.features(day, path)
    spec = dict(model=dict(center=np.zeros(x.shape[1]), scale=np.ones(x.shape[1]),
                           weights=np.zeros(x.shape[1])), rule=dict(threshold=.6))
    updated, trace = c.classify(day, task, row, path, spec, ledger=True)
    audit = Ledger()
    audit(day, task, p, 461, cuts[task,p], row, path)
    audit.classified(day, task, p, 461, updated, path, trace, spec)
    assert all(row[k] == updated[k] for k in ("ticks","full_ticks","queries","scored_queries"))
    assert audit.count == audit.scores == 1
    assert updated == c.classify(day, task, row, path, spec)[0]
    # Swapping hidden group flags must leave decisions and scores intact.
    alt = replace(day, day=replace(day.day, scored=~day.day.scored))
    _, other = env.rollout(alt, task, p, 461, tables[task], ref, cuts[task,p], trace=True)
    assert path.ledger == other.ledger
    np.testing.assert_array_equal(x, rank.features(alt, other))


def test_training_cost_uses_scored_and_background_errors():
    row = dict(n=100, positive=10, full_n=180, full_positive=40,
               queries=15, quota=15, ticks=10, full_ticks=30, miss=2, false_alarm=40,
               full_miss=11, full_false_alarm=70, roc_tp=9., roc_fp=45., roc_bg_tp=27., roc_bg_fp=25.)
    for key in ("roc_fp", "roc_bg_fp", "full_false_alarm", "full_miss", "full_ticks"):
        assert c.cost({**row, key:row[key]+1}) > c.cost(row)
    assert c.cost(dict(row, roc_bg_tp=28.)) < c.cost(row)
