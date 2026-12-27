"""The online policy sees only public evidence and acts until forced to stop."""
from dataclasses import replace

import pytest

from src.agent_rl.hybrid.horizon import build, joint
from src.agent_rl.hybrid.tabular import train
from src.agent_rl.multitool.env import Case, Question


def case(hits):
    # Each six-row section has either forced overlap or no matches.
    thirds = tuple(sum(63 << (6 * j) for j in (0, 1) if 2 * i + j in hits) for i in range(3))
    return Case((8,), "2019-03", Question("anomaly", (12,) * 6), thirds * 2)


def play(audit, policy, budget):
    state = audit.start(budget)
    history = []
    while state.calls:
        action = policy(state)
        assert type(action) is int and action in state.calls
        history.append(action)
        state = audit.step(state, action)
    with pytest.raises(ValueError, match="No legal"):
        policy(state)
    return history, state.proof


def test_training_changes_actions_but_not_observability():
    a, b = [build(case(hits), "repeat") for hits in ((0, 1), (4, 5))]
    assert a.start(2) == b.start(2)
    policies = [train([audit], 2, seed=13, episodes=500) for audit in (a, b)]
    for policy, audit, hits in zip(policies, (a, b), ({0, 1}, {4, 5})):
        assert policy(a.start(2)) == policy(b.start(2))
        history, verdict = play(audit, policy, 2)
        assert set(history) == hits and verdict == "yes"
    assert policies[0](a.start(2)) != policies[1](a.start(2))


def test_frozen_greedy_and_seed_reproducibility():
    snapshots = [build(case(hits), "repeat") for hits in ((0, 3), (1, 4), (2, 5), ())]
    first, second = [train(snapshots, 4, seed=77, episodes=60) for _ in range(2)]
    initial = [play(a, first, 4) for a in snapshots]
    for a in reversed(snapshots):
        play(a, first, 6)  # unseen budgets cannot modify the fitted policy
    assert [play(a, first, 4) for a in snapshots] == initial
    assert [play(a, second, 4) for a in snapshots] == initial


def test_unaffordable_join_failed_call_and_completed_block():
    # The first section has 5 + 5 hits out of 12 rows, so a join costs 2.
    x = Case((8,), "2019-03", Question("anomaly", (24,) * 6), (31, 0, 0) * 2)
    audit = build(x, "count", failure=1)
    policy = train([audit], 10, seed=3, episodes=30)
    scan = audit.step(audit.start(2), 0)
    assert scan.cells[0].stage == "join" and 0 not in scan.calls
    assert policy(scan) in scan.calls
    history, verdict = play(audit, policy, 10)
    assert history.count(0) == 3 and verdict == "1"
    y = replace(x, question=Question("voyage", (24,) * 6))
    combined = joint(x, y, failure=1)
    policy = train([combined], 20, seed=4, episodes=30)
    state = combined.start(20)
    for i in range(1, 6):
        state = combined.step(state, i)
    assert state.calls == tuple(range(6, 12)) and policy(state) in state.calls
    assert play(combined, policy, 20)[1] == "no/no"


def test_reject_missing_training_data():
    with pytest.raises(ValueError):
        train([], 6, seed=3)
    with pytest.raises(ValueError):
        train([build(case(()), "count")], 6, seed=3, episodes=0)
