"""Causal arrivals, shared spend and opportunity costs on controlled replays."""
import pytest

from src.agent_rl.fleet.benchmark import episode
from src.agent_rl.fleet.env import Arrival, Fleet, Worker
from src.agent_rl.fleet.policy import allocator, train_plans, transitions, workers
from src.agent_rl.stream.data import Case, load
from src.agent_rl.stream.env import failure, SCENARIOS


def _cases():
    return [Case(f"c{i}", "3" * 80) for i in range(8)]


def _once(state, blocked):
    return "clear" if blocked or state.replies else "query"


def test_fold_shortcut_preserves_supervised_selection_and_paths():
    dev = load()
    args = dev["train"][:90], dev["validation"][:100], "slow", 11
    full, _, rules = workers(*args)
    fast, _, selected = workers(*args, supervised_only=True)
    assert selected["risk_sl"] == rules["risk_sl"]
    for ship in dev["winter"][:24]:
        assert fast.request(ship) == full.request(ship)
        for cap in range(3):
            assert fast.execute(ship, 1011, cap) == full.execute(ship, 1011, cap)


def test_first_ship_spends_on_failure_and_changes_later_options():
    cases = _cases()
    worker = Worker("slow", _once)
    tape = next(i for i in range(100) if failure("c0", 0, i, SCENARIOS["nominal"]))
    spend = Fleet(cases, worker, tape, 1)
    save = Fleet(cases, worker, tape, 1)
    assert spend.observe() == save.observe() == Arrival(("moving",), 1, 8)
    paid = spend.step(1)
    assert paid.path == "QC" and paid.failures == 1 and paid.cost == 30
    assert save.step(0).path == "C"
    assert spend.observe().limit == 0 and save.observe().limit == 1
    with pytest.raises(ValueError):
        spend.step(1)
    assert spend.position == 1
    assert spend.step(0).path == "C" and save.step(1).path == "QC"
    for _ in range(6):
        spend.step(0)
    with pytest.raises(ValueError):
        spend.observe()
    with pytest.raises(ValueError):
        Fleet([cases[0]] * 8, worker, tape, 1)


def test_unspent_credits_stay_in_pool_and_no_future_is_observed():
    cases = _cases()
    changed = [Case("c0", "3" * 10 + "0" * 70)] + [
        Case(f"x{i}", "2" * 80) for i in range(7)]
    a = Fleet(cases, Worker("slow", _once), 29, 2)
    b = Fleet(changed, Worker("slow", _once), 29, 2)
    assert a.observe() == b.observe()
    assert a.step(2).queries == 1
    assert b.step(2).queries == 1
    assert a.cost != b.cost and a.left == b.left == 1
    assert a.observe().history != b.observe().history
    no_request = Fleet(cases, Worker("slow", lambda *_: "clear"), 29, 2)
    assert no_request.observe().limit == 0
    with pytest.raises(ValueError):
        no_request.step(1)


def test_backup_learns_to_save_the_last_credit_for_a_more_valuable_ship():
    # The modest improvement of 50 is smaller than the expected next-ship
    # gain, the improvement of 970 is larger. Both beat the switching margin.
    low = (("moving",), [(200, 0), (150, 1), (150, 1)])
    high = (("below3",), [(1000, 0), (30, 1), (30, 1)])
    plans = train_plans([low, high] * 200)
    residual = plans["residual"]
    first = Arrival(low[0], 1, 2)
    assert plans["myopic"].grant(first) == 1
    assert residual.grant(first) == 0
    assert residual.grant(Arrival(high[0], 1, 2)) == 1
    assert residual.grant(Arrival(low[0], 1, 1)) == 1
    assert residual.grant(Arrival(low[0], 0, 2)) == 0
    assert residual.grant(Arrival((), 2, 2)) == 0
    with pytest.raises(ValueError, match="Invalid consumption"):
        transitions([(low[0], [(0, 1), (1, 1), (1, 1)])])


def test_loose_budget_retains_prior_even_if_unrestricted_q_would_veto():
    plans = train_plans([(("moving",), [(0, 0), (30, 1), (60, 2)])] * 80)
    worker = Worker("slow", _once)

    def play(policy, budget):
        return list(episode(_cases(), worker, 53, budget, allocator(policy, budget, plans)))

    prior = play("risk_sl", 16)
    assert play("residual", 16) == prior
    assert play("fleet_q", 16)[0]["grant"] == 0
    assert [row["grant"] for row in play("residual", 2)] == [0] * 8
    assert [row["queries"] for row in play("quota", 2)] == [1, 0, 0, 0, 1, 0, 0, 0]
    assert [row["queries"] for row in play("risk_sl", 2)] == [1, 1, 0, 0, 0, 0, 0, 0]
