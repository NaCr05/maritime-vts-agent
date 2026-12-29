"""Simultaneous observations, finite credits and delayed outcomes on a shared UTC clock."""
import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.concurrent.env import Bid, Window, allocate, queues, refill, replay
from src.agent_rl.stream.env import failure, SCENARIOS


def ship(name, arrival, signal="3", zone="N32W076"):
    return Record(name, zone, arrival, signal * 80)


def ask_once(policy, signals, paid):
    if paid:
        return Bid("C")
    return Bid("C", signals[0] if policy == "priority_sl" else 1)


def test_order_priority_isolation_and_paid_failure():
    vessels = [ship("d", 12), ship("b", 7), ship("a", 7, "2"), ship("c", 11),
               ship("other", 8, zone="N36W080")]
    group, separate = queues(vessels)
    tape = next(i for i in range(100) if failure("a", 0, i, SCENARIOS["nominal"]))
    fifo = list(replay(group, "slow", tape, "tight", "risk_sl", ask_once))
    assert [r["vessel"] for r in fifo] == ["a", "b", "c", "d"]
    assert [r["queries"] for r in fifo] == [1, 0, 0, 1]
    assert [r["denied"] for r in fifo] == [0, 1, 1, 0]
    assert [r["peak"] for r in fifo] == [2, 2, 1, 1]
    assert fifo[0]["failures"] == 1 and fifo[0]["loss"] == 0.03
    ranked = list(replay(group, "slow", tape, "tight", "priority_sl", ask_once))
    assert [r["queries"] for r in ranked] == [0, 1, 0, 1]
    assert next(replay(separate, "slow", tape, "tight", "risk_sl", ask_once))["queries"] == 1
    assert refill((2, 3), 9, 2) == 2
    assert refill((2, 3), 9, 0) == 1
    assert refill((2, 3), 10, 0) == 0


def test_overlap_deadline_query_deferral_and_delayed_settlement():
    def retry(policy, signals, paid):
        if paid:
            return Bid("A")
        return Bid("W" if len(signals) < 6 else "C", 1)

    group = queues([ship("a", 10), ship("b", 11)])[0]
    first, second = replay(group, "slow", 29, "tight", "risk_sl", retry)
    assert first["path"] == "QA"
    assert second["path"] == "WQA" and second["first_query"] == 1
    assert second["denied"] == 1 and second["loss"] == 1.05

    def hold(policy, signals, paid):
        return Bid("W" if len(signals) < 6 else "C")

    rows = list(replay(group, "slow", 29, "tight", "local", hold))
    assert [r["peak"] for r in rows] == [2, 2]
    assert all(r["path"] == "WWWWWC" and r["tick"] == 5 for r in rows)
    final = Window(ship("x", 137))
    final.reveal(137, 1)
    final.path = "C"
    with pytest.raises(ValueError):
        final.settle("slow", 143)
    assert final.settle("slow", 144)["tick"] == 0


def test_future_arrivals_and_labels_cannot_change_earlier_actions():
    a = ship("a", 8)
    altered = Record(a.case_id, a.zone, 8, "3" * 10 + "0" * 70)
    seen = []

    def decide(rule, signals, paid):
        seen.append((rule, signals, paid))
        return Bid("C")

    def first(r, later):
        seen.clear()
        row = next(replay(queues([r, later])[0], "slow", 53, "open", "residual", decide))
        return list(seen), row

    left, x = first(a, ship("b", 21))
    right, y = first(altered, ship("c", 75))
    assert left == right == [("risk_sl", (3,), ())]
    assert x["path"] == y["path"] and x["target"] != y["target"]


def test_invalid_calls_and_same_tick_retry_are_rejected():
    a = ship("a", 8)
    with pytest.raises(ValueError):
        queues([a, a])
    with pytest.raises(ValueError):
        list(replay([a], "slow", 53, "tight", "residual", ask_once))
    with pytest.raises(ValueError, match="Repeated query"):
        list(replay([a], "slow", 53, "open", "risk_sl", lambda *_: Bid("C", 1)))
    with pytest.raises(ValueError):
        list(replay([a], "slow", 53, "open", "risk_sl", lambda *_: Bid("W")))
    assert allocate([(80, 0), (100, 1)], 2, [0, 90, 110]) == 1
