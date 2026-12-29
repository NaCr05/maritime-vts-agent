"""Check the learned timing options and the isolated effect of future demand."""
import numpy as np
import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.concurrent.env import BUCKETS, Bid, allocate, queues, replay
from src.agent_rl.concurrent.policy import continuation, correction, make_worker
from src.agent_rl.stream import risk
from src.agent_rl.stream.env import State, SCENARIOS


def test_initiate_wait_decline_and_mask_queries():
    # Costs for clear, alert, wait, query and out-of-fold net query gain.
    q = np.array([320.0, 900, 100, 40, 60])
    assert correction(q, risk.WAIT, risk.WAIT, True) == Bid("W", 50)
    assert correction(q, risk.WAIT, risk.WAIT, False) == Bid("W")
    q[4] = -50
    assert correction(q, risk.QUERY, risk.WAIT, True) == Bid("W")
    q[0] = 50
    assert correction(q, risk.QUERY, risk.WAIT, True) == Bid("C")
    q[4] = 5
    assert correction(q, risk.CLEAR, risk.CLEAR, True) == Bid("C")


def test_learned_reserve_waits_for_competing_ship_and_consumes_before_refill():
    # Demand of 500 each tick. The last token is worth keeping until the refill.
    samples = [(2, 2, (500,))] * 60
    reserve = continuation(samples, BUCKETS["tight"])
    assert allocate([(90, 0)], 1, reserve[10][2]) == 0
    assert allocate([(90, 0)], 1, reserve[11][2]) == 1
    assert allocate([(90, 0)], 1, reserve[142][2]) == 1
    quiet = continuation([(2, 2, ())] * 60, BUCKETS["tight"])
    assert allocate([(90, 0)], 1, quiet[10][2]) == 1
    with pytest.raises(ValueError):
        continuation([], BUCKETS["tight"])

    def worker(policy, signals, paid):
        if paid:
            return Bid("C")
        return Bid("C", 90 if signals[0] == 2 else 800)

    group = queues([Record("a", "z", 10, "2" * 80), Record("b", "z", 11, "3" * 80)])[0]
    local = list(replay(group, "slow", 29, "tight", "local", worker))
    planned = list(replay(group, "slow", 29, "tight", "residual", worker, reserve))
    assert [r["path"] for r in local] == ["QC", "C"]
    assert [r["path"] for r in planned] == ["C", "QC"]


def test_supervised_and_voi_worker_parity_and_veto():
    class Fixed:
        def predict(self, code):
            return np.tile([500., 900., 400., 100., 80.], len(risk.PENALTIES))

    models = {(t, ()): Fixed() for t in range(6)}
    rules = {"risk_sl": risk.RULES.index(risk.Rule("sl", 0, 300, 4)),
             "risk_voi": risk.RULES.index(risk.Rule("gated", 0))}
    decide = make_worker(models, rules)
    old = risk.decide(models, SCENARIOS["nominal"])
    for t in range(6):
        state = State(("moving",) * (t + 1))
        for name in rules:
            bid = decide(name, (3,) * (t + 1), ())
            assert bid.fallback == old(state, rules[name], True)[0].upper()
            assert (bid.value is not None) == (old(state, rules[name]) == "query")
    assert decide("veto", (3,), ()).value is None
    assert decide("residual", (3,), ()).value > 0
