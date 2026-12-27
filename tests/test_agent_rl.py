"""Evidence contracts, data isolation and control-policy checks."""
from io import StringIO
from itertools import product
import json

import pytest

from src.agent_rl.benchmark import evaluate, summarize
from src.agent_rl.data import Split, hold_out_year, leave_one_vessel_out, load_cases
from src.agent_rl.env import Case, WindowEnv
from src.agent_rl.policies import QueryPolicies, by_order, train_q_learning
from src.agent_rl.rollout import replay, rollout


def sample(low=(1, 0, 1, 2, 1)):
    return Case(1, "2020-01", (2,) * len(low), low)


@pytest.fixture(scope="module")
def cases():
    return load_cases()


def test_bundled_counts_and_disjoint_splits(cases):
    assert len(cases) == 129 and len({x.month for x in cases}) == 40
    assert sum(sum(x.sizes) for x in cases) == 131907
    assert sum(sum(x.low) for x in cases) == 30246
    folds = list(leave_one_vessel_out(cases))
    assert len(folds) == 100
    assert [x for split in folds for x in split.test] == list(cases)
    for split in folds + [hold_out_year(cases)]:
        assert {x.vessel for x in split.test}.isdisjoint(x.vessel for x in split.train)
    split = hold_out_year(cases)
    assert (len(split.train), len(split.test)) == (90, 37)
    assert all(x.month < "2020" for x in split.train)
    assert all(x.month.startswith("2020-") for x in split.test)
    assert len({x.vessel for x in split.test}) == 28
    with pytest.raises(ValueError, match="disjoint"):
        Split(split.test, split.test)


def test_different_hidden_worlds_are_indistinguishable_until_query():
    a = WindowEnv(sample((1, 0, 0, 0, 0)), 2)
    b = WindowEnv(Case(99, "1999-02", (2,) * 5, (1, 0, 2, 2, 2)), 2)
    assert a.reset() == b.reset()
    assert a.step(1) == b.step(1)
    assert a.step("yes") == b.step("yes")  # even a lucky guess is unsupported
    assert a.reset() == b.reset()
    assert a.step(3).observation != b.step(3).observation


def test_mask_budget_and_reset():
    env = WindowEnv(sample(), 1, blocked=(3,))
    with pytest.raises(RuntimeError):
        env.step("yes")
    start = env.reset()
    assert start.actions == (1, 2, 4, "yes", "no", "abstain")
    for bad in (True, 1.0, -1, 0, 3, 5, "peek"):
        with pytest.raises(ValueError):
            env.step(bad)
    transition = env.step(1)
    assert transition.reward == -0.02 and not transition.done
    assert transition.observation.low == (1, 0, None, None, None)
    assert transition.observation.bounds == (1, 7)
    assert transition.observation.actions == ("yes", "no", "abstain")
    for bad in (1, 2):
        with pytest.raises(ValueError):
            env.step(bad)
    end = env.step("abstain")
    assert end.done and end.reward == 0 and end.outcome == "abstained"
    with pytest.raises(RuntimeError):
        env.step("abstain")
    assert env.reset() == start


def test_no_repeat_queries_and_terminal_rewards():
    env = WindowEnv(sample(), 4)
    env.reset()
    env.step(1)
    with pytest.raises(ValueError):
        env.step(1)
    for i in (2, 3, 4):
        obs = env.step(i).observation
    assert obs.bounds == (5, 5) and obs.proof == "yes"
    assert env.step("yes").reward == 1
    for action, reward, outcome in [("yes", 1, "certified"), ("no", -1, "contradicted"),
                                     ("abstain", 0, "missed")]:
        env = WindowEnv(sample(), 0, initial=range(5))
        assert env.reset().proof == "yes"
        end = env.step(action)
        assert (end.reward, end.outcome) == (reward, outcome)


@pytest.mark.parametrize("threshold", [0.1, 0.5, 0.75, 1])
def test_proof_matches_every_completion_including_boundary(threshold):
    for visible in product([None, 0, 1], repeat=5):
        case = Case(1, "2000-02", (1,) * 5, tuple(k or 0 for k in visible))
        initial = tuple(i for i, k in enumerate(visible) if k is not None)
        state = WindowEnv(case, 0, threshold=threshold, initial=initial).reset()
        truths = {sum(complete) / 5 >= threshold for complete in
                  product(*[(0, 1) if k is None else (k,) for k in visible])}
        expected = None if len(truths) > 1 else "yes" if True in truths else "no"
        assert state.proof == expected


def test_decimal_threshold_and_odd_counts():
    x = Case(3, "2019-03", (100,), (7,))
    assert WindowEnv(x, 0, threshold=0.07).reset().proof == "yes"
    y = Case(4, "2019-04", (2, 3), (0, 3))
    env = WindowEnv(y, 1)
    assert env.reset().required == 3
    assert env.step(1).observation.proof == "yes"


@pytest.mark.parametrize("kwargs", [
    {"budget": -1}, {"budget": 2, "cost": 0.5}, {"budget": 0, "threshold": 0},
    {"budget": 1, "initial": (0, 0)}, {"budget": 3, "blocked": (0,)},
    {"budget": 1, "blocked": (5,)}, {"budget": 1, "cost": float("nan")},
])
def test_bad_task_parameters(kwargs):
    with pytest.raises(ValueError):
        WindowEnv(sample(), **kwargs)


def test_historical_example(cases):
    case = next(x for x in cases if x.vessel == 18334 and x.month == "2017-12")
    env = WindowEnv(case, 2)
    env.reset()
    env.step(1)
    assert env.step(2).observation.bounds == (328, 1547)
    assert env.step("no").outcome == "unsupported"
    env.reset()
    env.step(2)
    assert env.step(4).observation.bounds == (295, 1513)
    assert env.step("no").outcome == "certified"


def test_early_abstention_only_when_both_bounds_unreachable():
    policy = by_order(range(1, 5))
    env = WindowEnv(sample(), 1)
    trace = rollout(env, policy)
    assert trace.queries == () and trace.decision == "abstain" and trace.reward == 0
    env = WindowEnv(sample((2, 2, 1, 0, 0)), 2)
    assert rollout(env, policy).reward == 0.96


def test_q_learning_is_seeded_and_uses_training_interactions(cases):
    split = hold_out_year(cases)
    def run(train, seed):
        policy = train_q_learning(train, 3, seed=seed, episodes=100)
        return [rollout(WindowEnv(x, 3), policy) for x in split.test]
    first = run(split.train, 5)
    assert first == run(split.train, 5)
    assert first != run(split.train, 7)
    assert first != run(split.train[:10], 5)
    assert all(t.outcome in {"certified", "abstained"} for t in first)


def test_training_does_not_use_test_outcomes(cases):
    originally = hold_out_year(cases)
    case = originally.test[0]
    other = Case(case.vessel, case.month, case.sizes, (case.low[0], *case.sizes[1:]))
    first = WindowEnv(case, 3).reset()
    second = WindowEnv(other, 3).reset()
    assert first == second
    for policy in QueryPolicies(originally.train, 3).policies().values():
        assert policy(first) == policy(second)


def test_one_step_fitted_q_solves_exact_observed_choice():
    # The 4 unseen windows have sizes 1, 4, 1, 2. Only the second query
    # option can certify a negative answer in one step.
    case = Case(1, "2020-07", (2, 1, 4, 1, 2), (0, 0, 0, 0, 0))
    policy = QueryPolicies((case,), 1, k=1).policies()["fitted_q"]
    result = rollout(WindowEnv(case, 1), policy)
    assert result.queries == (2,) and result.decision == "no"
    assert result.reward == 0.98


@pytest.mark.parametrize("budget, expected", [
    (2, [15, 12, 12, 15, 15, 16, 20]),
    (3, [28, 29, 30, 31, 31, 29, 34]),
])
def test_held_out_benchmark_and_replay(cases, budget, expected):
    stream = StringIO()
    rows = evaluate([hold_out_year(cases)], split="2020", budget=budget,
                    episodes=20, seeds=(1, 2), stream=stream)
    stats = {r["policy"]: r for r in summarize(rows)}
    assert [stats[m]["certified"] for m in (
        "chronological", "knn_static", "knn_replan", "supervised", "fitted_q",
        "hindsight_fixed", "oracle",
    )] == expected
    assert stats["always_no"]["unsupported"] == 1 and stats["always_no"]["mean_return"] == -1
    assert stats["abstain"]["abstain"] == 1 and stats["abstain"]["mean_return"] == 0
    assert stats["chronological"]["ci_low"] == stats["chronological"]["ci_high"] == 0
    for name, result in stats.items():
        if name == "always_no":
            continue
        assert result["unsupported"] == 0
        assert result["coverage"] + result["abstain"] == pytest.approx(1.0)
        assert result["mean_return"] == pytest.approx(result["coverage"] - 0.02 * result["mean_queries"])
        assert result["certified"] <= result["certifiable"]
    assert stats["fitted_q"]["triple_success"] == pytest.approx(expected[4] / expected[-1])
    stream.seek(0)
    assert replay(stream, cases) == 37 * (7 + 2 + 24)
    first = json.loads(stream.getvalue().splitlines()[0])
    first["trace"]["reward"] += 1
    with pytest.raises(ValueError, match="line 1"):
        replay(StringIO(json.dumps(first)), cases)


def test_extreme_budgets(cases):
    split = hold_out_year(cases)
    for budget, target in [(1, 0), (4, len(split.test))]:
        rows = evaluate([split], split="2020", budget=budget, episodes=0, cost=0)
        stats = {r["policy"]: r for r in summarize(rows)}
        assert stats["oracle"]["certified"] == target
        assert stats["chronological"]["certified"] == target
        assert stats["fitted_q"]["certified"] == target


def test_cli_persists_only_on_request_and_replays(tmp_path, capsys, monkeypatch, cases):
    from src.agent_rl import __main__ as cli

    monkeypatch.setattr(cli, "load_cases", lambda: cases)
    cli.main(["demo", "--windows", "3", "5"])
    assert "Decision no, certified" in capsys.readouterr().out
    cli.main(["demo", "--policy", "chronological"])
    assert "Decision abstain" in capsys.readouterr().out
    args = ["benchmark", "--splits", "2020", "--budgets", "2", "--episodes", "0"]
    cli.main(args)
    assert "fitted_q" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    cli.main([*args, "--output", str(tmp_path)])
    cli.main(["replay", str(tmp_path / "traces.jsonl")])
    assert "Verified 1147 traces" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main([*args, "--output", str(tmp_path)])
