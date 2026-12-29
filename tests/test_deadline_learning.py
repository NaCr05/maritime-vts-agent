"""Safety and information boundaries of the deadline-aware controller."""
import pytest

from src.agent_rl.concurrent import env
from src.agent_rl.concurrent.data import Record
from src.agent_rl.cvar import objective, returns
from src.agent_rl.deadline import gain, policy, sim


def test_wait_surcharge_redistributes_the_same_total_price():
    p = objective.Prices(delay=60)
    assert policy.schedule(True) == (1.,) * 5
    assert policy.schedule(False) == pytest.approx((1/3, 2/3, 1, 4/3, 5/3))
    for tick in range(6):
        stop = ("C", tick, 2)
        total = objective.total("slow", True, *stop, p)
        assert policy.episode("slow", True, stop, p, True) == total
        adjusted = policy.episode("slow", True, stop, p, False)
        assert adjusted - total == pytest.approx((0, -40, -60, -60, -40, 0)[tick])


def test_ledger_no_borrowing_or_partial_debit():
    ledger = sim.Ledger("slow", seen=3)
    assert ledger.available() == (0, 12)
    with pytest.raises(ValueError):
        ledger.debit(1, 1)
    assert ledger.minutes == 0
    ledger.seen += 1
    ledger.debit(1, 16)
    assert ledger.available() == (0, 0)
    with pytest.raises(ValueError):
        ledger.debit(0, 1)
    ledger.seen += 1
    assert ledger.available() == (0, 5)


def test_wait_gain_allocation_is_stable_and_ignores_stops():
    def choice(n, action="W"):
        return policy.Choice(action, "C", n, None, None)
    moves = [choice(8), choice(10, "A"), choice(9), choice(8)]
    assert sim.allocate_waits(moves, 2) == {0, 2}
    assert not sim.allocate_waits(moves, 0)


def test_future_arrivals_cannot_pay_for_early_queries_and_faults_cost_tokens(monkeypatch):
    monkeypatch.setattr(env, "failure", lambda *_: True)
    group = [Record(str(i), "a", 7 if i < 3 else 8, "3" * 80) for i in range(6)]

    def bid(signals, paid):
        assert len(signals) == 1
        amount = None if paid else 1.
        return policy.Choice("C", "C", 0., amount, amount)

    rows = list(sim.replay(group, "slow", 29, "medium", bid, None))
    assert [row["path"] for row in rows] == ["C"] * 3 + ["QC", "C", "C"]
    assert rows[3]["failures"] == 1
    assert rows[3]["loss"] == env.PRICES.query / 1000
    free = list(sim.replay(group, "slow", 29, "medium", bid, None, metered=False))
    assert sum(row["queries"] for row in free) == 2
    with pytest.raises(ValueError, match="open"):
        list(sim.replay(group, "slow", 29, "open", bid, None))


def test_wait_exhaustion_forces_a_real_time_stop():
    def wait(signals, paid):
        return policy.Choice("W", "A", 5., None, None)

    row, = sim.replay([Record("v", "a", 137, "0" * 80)], "slow", 29, "tight", wait, None)
    assert (row["path"], row["tick"]) == ("WWWWA", 4)


def test_training_pairs_include_abstentions_hide_answers_and_charge_failures():
    p = objective.Prices()

    def worker(signals, paid):
        assert signals == (1,)
        action = "A" if paid and paid[0][1] else "C"
        return policy.Choice(action, action, 0., None if paid else -100., None)

    matched = [returns.Tape((1,), (reply,), True, (False,)) for reply in (0, 3)]
    failed, successful = gain.pairs(matched, worker, "slow", p, False)
    assert failed[:2] == successful[:2]
    for key, action, row in [(0, "C", failed), (1, "A", successful)]:
        cost = policy.episode("slow", True, ("C", 0, 0), p, False)
        bought = policy.episode("slow", True, (action, 0, 1), p, False)
        assert row[2] == pytest.approx(cost - bought)
        assert (row[2] > 0) == bool(key)


def test_calibration_only_updates_the_probability_and_handles_unseen_cells():
    rows = [(("a",), 0., y) for y in (300., -50., 0., -100.)]
    head = gain.fit(rows, [(("b",), 0., -9999.)] * 60)
    obs = head.predict(("unknown",))
    assert obs == gain.Stats(.125, 300., 50., 37.5)
    assert obs.value() == pytest.approx(-6.25)
    with pytest.raises(ValueError):
        gain.fit([], rows)
    with pytest.raises(ValueError):
        gain.fit(rows, [])


def test_net_expected_gain_can_reverse_an_abstention_but_never_a_mask():
    head = gain.Head({(): gain.Stats(.1, 400., 10., -2.)}, {})

    def abstain(signals, paid):
        return policy.Choice("C", "C", 0., None if paid else -20., None)

    decide = gain.adjust(abstain, head)
    assert decide((1,), ()).value == 31.
    assert decide((1,), ((0, 3),)).value is None
    assert gain.adjust(abstain, head, direct=True)((1,), ()).value is None
    direct, staged = gain.diagnose(head, [((), 0., 100.), ((), 0., -30.)])
    assert direct["offers"] == 0 and direct["brier"] is None
    assert staged["offers"] == 2 and staged["useful"] == 1
    assert staged["net"] == pytest.approx(.07)
    assert staged["brier"] == pytest.approx(.41)
