"""Independent checks of tool scopes, inference, controls and held-out evaluation."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from io import StringIO
from itertools import groupby, product
import json
from statistics import mean, stdev
from types import SimpleNamespace

import pandas as pd
import pytest

from src.agent_rl.multitool.benchmark import evaluate, references, select_k, summarize
from src.agent_rl.multitool.data import Fold, LocalTools, components, index_month, load_tasks, split_tasks
from src.agent_rl.multitool.env import (
    SOURCES, Call, Case, Prices, Question, ToolEnv, acquire, catalog, initial,
)
from src.agent_rl.multitool.policies import Planners, graph, train_q
from src.agent_rl.multitool.rollout import replay, rollout
from src.ais_loader import DATASET_DIR
from src.ais_query import AISQuery


@pytest.fixture(scope="module")
def dataset():
    query = AISQuery().load()
    return query, load_tasks(query.loader)


def fixture_case(kind="anomaly", events=(1, 0, 0, 1, 0, 0), claims=()):
    q = Question(kind, (2,) * 6, claims)
    return Case((1, 2) if kind == "compare" else (1,), "2020-06", q, events)


def test_identical_marginals_cannot_prove_row_alignment():
    yes = fixture_case()
    no = fixture_case(events=(1, 0, 0, 2, 0, 0))
    a, b = ToolEnv(yes, 4), ToolEnv(no, 4)
    assert a.reset() == b.reset()
    calls = catalog("anomaly")
    for action in [calls[8], calls[9], calls[0]]:
        left, right = a.step(action), b.step(action)
        assert left == right and left.observation.proof is None
    assert left.observation.bounds == (0, 1)
    assert a.step(calls[1]).observation.proof == "yes"
    assert b.step(calls[1]).observation.proof == "no"
    assert a.step("yes").reward == b.step("no").reward == 1


def test_genuine_early_stop_and_lucky_guess_penalty():
    env = ToolEnv(fixture_case(), 2)
    env.reset()
    assert env.step("yes").outcome == "unsupported"
    env.reset()
    assert env.step("abstain").reward == 0
    calls = catalog("anomaly")
    for action, outcome in (("abstain", "missed"), ("no", "contradicted"), ("yes", "certified")):
        env.reset()
        env.step(calls[0])
        assert env.step(calls[1]).observation.calls == ()
        assert env.step(action).outcome == outcome
    empty = ToolEnv(fixture_case(events=(0,) * 6), 2)
    empty.reset()
    state = empty.step(calls[8]).observation
    assert state.remaining == 1 and state.proof == "no"
    assert empty.step("no").reward == 1


def test_legal_prices_repeat_reset_and_scope():
    case = fixture_case()
    env = ToolEnv(case, 2, Prices(batch=3, index=1, unit=0.1))
    with pytest.raises(RuntimeError):
        env.step("yes")
    start = env.reset()
    calls = catalog("anomaly")
    for bad in (calls[6], Call("speed_alerts", "B", 1), Call("vessel_summary"), "first", 1):
        with pytest.raises(ValueError):
            env.step(bad)
    step = env.step(calls[0])
    assert step.reward == -0.1 and step.observation.remaining == 1
    with pytest.raises(ValueError):
        env.step(calls[0])
    assert env.step(calls[1]).observation.proof == "yes"
    with pytest.raises(ValueError):
        env.step(calls[8])
    env.step("yes")
    with pytest.raises(RuntimeError):
        env.step("abstain")
    assert env.reset() == start
    with pytest.raises(ValueError):
        ToolEnv(case, -1)
    with pytest.raises(ValueError):
        ToolEnv(case, 2, Prices(unit=0.5))
    with pytest.raises(ValueError):
        Prices(index=0)
    with pytest.raises(ValueError):
        Call("speed_alerts", part=True)


@pytest.mark.parametrize("claims,expected", [((1, 3), "first"), ((3, 1), "second"), ((2, 3), "neither")])
def test_conflicting_claims_need_evidence(claims, expected):
    env = ToolEnv(fixture_case("conflict", claims=claims), 4)
    state = env.reset()
    assert state.proof is None
    for action in catalog("conflict")[6:8]:
        state = env.step(action).observation
    assert state.bounds == (1, 1) and state.proof == expected
    assert env.step(expected).outcome == "certified"
    with pytest.raises(ValueError):
        fixture_case("conflict", claims=(1, 1))


def test_comparison_uses_strict_rates_and_integer_cross_products():
    q = Question("compare", (2, 2, 2, 1, 1, 1))
    for first, expected in [(1, "no"), (3, "no"), (7, "yes")]:
        x = Case((8, 9), "2020-01", q, (first & 3, first >> 2, 0, 1, 0, 0))
        env = ToolEnv(x, 4)
        env.reset()
        a, b = catalog("compare")[6:8]
        env.step(a)
        result = env.step(b).observation
        assert result.proof == expected
        if first == 3:
            assert result.bounds == (0, 0)


def test_count_interval_encloses_every_completion():
    # Enumerate missing evidence, marginal counts and actual alignments.
    for a, b in product(range(4), repeat=2):
        case = fixture_case(events=(a, 0, 0, b, 0, 0))
        truth = (a & b).bit_count()
        for first, second in product((None, 0, 8), (None, 1, 9)):
            state = initial(case.question, 2, Prices())
            for action in (first, second):
                if action is not None:
                    state = acquire(case, state, catalog("anomaly")[action])
            low, high = state.bounds
            assert low <= truth <= high
            if state.proof:
                assert (state.proof == "yes") == (truth > 0)


def test_trip_crossing_and_tied_times_use_exact_row_ids():
    stamps = pd.date_range("2019-01-01", periods=15, freq="30min").tolist()
    stamps[4] = stamps[3]
    frame = pd.DataFrame(dict(time=stamps, vessel_id=7, lon=121, lat=31,
                              sog=[2] * 4 + [20] + [2] * 9 + [0.5]))
    x = index_month(7, "2019-01", frame)
    assert x.events["speed_alerts"] == (16, 0, 0)
    assert x.events["speed_at_least_10"] == (16, 0, 0)
    assert x.events["low_speed_points"] == (0, 0, 0)
    assert x.events["voyage_legs"][1] & 1  # first row of part 2 still has a predecessor
    assert x.events["sampling_gaps"][1] & 1
    with pytest.raises(ValueError, match="fewer"):
        index_month(7, "2019-01", frame.iloc[:2])


def reference_events(rows):
    """Compute row membership without the application loader, detectors or NumPy."""
    rows.sort(key=lambda row: row[0])
    times, speed = zip(*rows)
    indices = range(len(rows))
    low = {i for i in indices if speed[i] < 0.5}
    excluded, stops = set(), []
    for stopped, run in groupby(indices, key=low.__contains__):
        if stopped:
            block = list(run)
            start, end = times[block[0]], times[block[-1]]
            if len(block) >= 3:
                excluded.update(block)
            if (end - start).total_seconds() >= 10800:
                stops.append((start, end))
    clean = [speed[i] for i in indices if i not in excluded]
    alerts = set()
    if len(clean) >= 5:
        mu, sd = mean(clean), stdev(clean)
        if sd >= 1e-6:
            alerts = {i for i in indices if i not in excluded and abs(speed[i] - mu) > 2.5 * sd}

    starts = [times[0]] + [end for _, end in stops]
    ends = [start for start, _ in stops] + [times[-1]]
    voyages = [(a, b) for a, b in zip(starts, ends) if (b - a).total_seconds() >= 3600
               and any(a <= t <= b and s >= 0.5 for t, s in rows)]
    return {
        "speed_alerts": alerts,
        "speed_at_least_10": {i for i in indices if speed[i] >= 10},
        "low_speed_points": low,
        "sampling_gaps": {i for i in indices if i and (times[i] - times[i - 1]).total_seconds() >= 1800},
        "voyage_samples": {i for i in indices if any(a <= times[i] <= b for a, b in voyages)},
        "voyage_legs": {i for i in indices if i and any(a <= times[i - 1] <= times[i] <= b for a, b in voyages)},
    }


def test_all_event_rows_against_independent_csv(dataset):
    raw = defaultdict(list)
    for path in sorted(DATASET_DIR.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                t = datetime.fromisoformat(row["time"])
                raw[int(row["渔船ID"]), row["time"][:7]].append((t, float(row["速度"])))
    expected = {key: reference_events(rows) for key, rows in raw.items()}
    for case in dataset[1]:
        for lane, source in enumerate(SOURCES[case.question.kind]):
            key = case.vessels[0 if lane == 0 else -1], case.month
            n = len(raw[key])
            for i, mask in enumerate(case.events[lane * 3:lane * 3 + 3]):
                a, b = i * n // 3, (i + 1) * n // 3
                assert mask == sum(1 << (j - a) for j in expected[key][source] if a <= j < b), (key, source, i)


def test_all_live_tools_match_compact_training_indices(dataset):
    query, tasks = dataset
    counts = Counter()
    for case in tasks:
        service = LocalTools(query, case)
        for action in catalog(case.question.kind):
            assert list(service.query(action)) == list(case.query(action))
            counts[action.tool] += 1
    assert len(counts) == 8 and sum(counts.values()) == 4338


def test_real_data_is_disjoint_by_whole_components(dataset):
    _, tasks = dataset
    assert Counter(x.question.kind for x in tasks) == dict(anomaly=129, voyage=129, conflict=129, compare=52)
    assert len(set(components(tasks).values())) == 50
    folds = split_tasks(tasks)
    assert len(folds) == 5
    assert Counter(x for f in folds for x in f.test) == Counter(tasks)
    future, = split_tasks(tasks, "2020")
    assert (len(future.train), len(future.test)) == (305, 126)
    assert all(x.month < "2020" for x in future.train)
    assert all(x.month.startswith("2020-") for x in future.test)
    for fold in (*folds, future):
        assert {v for x in fold.train for v in x.vessels}.isdisjoint(v for x in fold.test for v in x.vessels)
    with pytest.raises(ValueError):
        Fold(future.train, future.train)


def test_simulated_reports_do_not_depend_on_another_vessel(dataset):
    query, cases = dataset
    # Removing one vessel can change the load order, but cannot consume
    # random draws that affected another vessel's simulated reports.
    original = {x.vessels + (x.month,): x.question.claims for x in cases
                if x.question.kind == "conflict"}
    frame = query.df[query.df.vessel_id.isin([18390, 18393])]
    isolated = load_tasks(SimpleNamespace(all_data=frame))
    for x in isolated:
        if x.question.kind == "conflict":
            assert x.question.claims == original[x.vessels + (x.month,)]


def test_batch_read_always_certifies_with_four_credits(dataset):
    for case in dataset[1]:
        env = ToolEnv(case, 4)
        env.reset()
        for call in catalog(case.question.kind)[6:8]:
            state = env.step(call).observation
        assert state.remaining == 0 and state.proof is not None
        assert env.step(state.proof).outcome == "certified"


def test_every_certificate_agrees_with_the_fully_visible_answer(dataset):
    _, tasks = dataset
    for case in tasks:
        q = case.question
        # Compute truth from full rows independently of the bound calculation.
        left, right = case.events[:3], case.events[3:]
        n = sum((a & b).bit_count() for a, b in zip(left, right))
        if q.kind == "compare":
            n = sum(a.bit_count() for a in left) * sum(q.sizes[3:]) - sum(
                b.bit_count() for b in right) * sum(q.sizes[:3])
        truth = "yes" if n > 0 else "no"
        if q.kind == "conflict":
            truth = dict(zip(q.claims, ("first", "second"))).get(n, "neither")
        states = {0: initial(q, 3, Prices())}
        for mask, edges in graph(q.kind, 3, Prices()).items():
            state = states[mask]
            assert state.bounds[0] <= n <= state.bounds[1]
            assert state.proof in (None, truth)
            for call, child, _ in edges:
                step = acquire(case, state, call)
                assert step == states.setdefault(child, step)  # order independence
                assert state.bounds[0] <= step.bounds[0] <= step.bounds[1] <= state.bounds[1]


def test_no_hidden_membership_for_observer_and_correct_price():
    x = fixture_case()
    y = Case((99,), "1999-02", x.question, (1, 0, 0, 2, 0, 0))
    env, other = ToolEnv(x, 3), ToolEnv(y, 3)
    assert env.reset() == other.reset()
    index = Call("event_counts", source="speed_at_least_10")
    a, b = env.step(index), other.step(index)
    assert a == b and all(cell.bits is None for cell in a.observation.cells)
    detail = Call("speed_at_least_10")
    a, b = env.step(detail), other.step(detail)
    assert a.reward == -0.04 and a.observation.remaining == 0
    assert a.observation.cells != b.observation.cells


def test_replanning_changes_behavior_after_same_first_call(dataset):
    _, cases = dataset
    case = next(x for x in cases if x.vessels == (18393,) and x.month == "2019-09"
                and x.question.kind == "anomaly")
    fold = next(f for f in split_tasks(cases) if case in f.test)
    train = [x for x in fold.train if x.question.kind == "anomaly"]
    policies = Planners(train, 3, components(fold.train)).policies()
    static = rollout(case, policies["knn_static"], 3)
    replan = rollout(case, policies["knn_replan"], 3)
    assert static.calls[0] == replan.calls[0] == Call("event_counts", source="speed_alerts")
    assert static.decision == "abstain" and replan.decision == "yes"
    assert replan.calls[1:] == (Call("speed_at_least_10", part=3), Call("speed_alerts", part=3))
    assert replan.evidence[-1]["bounds"] == (6, 7)
    assert replan.reward == pytest.approx(0.94)
    assert all(rollout(case, p, 3).reward <= references(case, 3, Prices())[1][5] + 1e-9
               for p in policies.values())


def test_single_tool_bound_allows_new_arguments_but_not_new_tool_names():
    # The marginal counts leave alignment uncertain. Two details prove overlap.
    _, full, single = references(fixture_case(), 2, Prices())
    assert full[0] == 1 and full[6] == 1 and single[0] == 0
    # Two counts with different source arguments prove disjoint partitions.
    disjoint = fixture_case(events=(1, 0, 0, 0, 1, 0))
    _, _, single = references(disjoint, 2, Prices())
    assert single[0] == 1 and single[3] == 2 and single[6] == 0


def test_training_seeds_and_inner_selection(dataset):
    _, cases = dataset
    fold, = split_tasks(cases, "2020")
    selection = select_k(fold.train, "compare", 2, Prices())
    assert set(selection) == {"knn_static", "knn_replan", "fitted_q", "supervised"}
    assert set(selection.values()) <= {5, 10, 20}
    train = [x for x in fold.train if x.question.kind == "anomaly"]
    test = [x for x in fold.test if x.question.kind == "anomaly"]
    def play(seed):
        policy = train_q(train, 3, episodes=80, seed=seed)
        return [rollout(x, policy, 3) for x in test]
    assert play(1) == play(1)
    assert play(1) != play(2)


@pytest.mark.parametrize("budget,expected", [
    (2, [63, 61, 65, 64, 68, 85]),
    (3, [74, 66, 77, 74, 79, 101]),
])
def test_held_out_results_and_replay(dataset, budget, expected):
    query, cases = dataset
    stream = StringIO()
    rows = evaluate(cases, "2020", budget, episodes=20, seeds=(3, 4), stream=stream, ais_query=query)
    scores, paired = summarize(rows, draws=500)
    overall = {r["policy"]: r for r in scores if r["task"] == "all"}
    assert [overall[k]["certified"] for k in ("fixed", "knn_static", "knn_replan",
                                               "supervised", "fitted_q", "oracle")] == expected
    assert all(r["groups"] == 14 and r["cases"] == 126 for r in overall.values())
    assert set(r["task"] for r in scores) == set(SOURCES) | {"all", "observed", "requires_switch"}
    for r in scores:
        if r["task"] == "observed":
            assert r["cases"] == 89
        if r["task"] == "requires_switch":
            assert r["cases"] == overall["oracle"]["certified"] - overall["oracle_single"]["certified"]
            assert r["coverage"] <= r["multi_tool"]
        if r["policy"] == "oracle_single":
            assert r["multi_tool"] == 0
    for r in scores:
        assert r["coverage"] + r["abstain"] == pytest.approx(1)
        assert r["unsupported"] == 0 and r["calls"] <= r["credits"] <= budget
        assert r["return"] == pytest.approx(r["coverage"] - 0.02 * r["credits"], abs=2e-6)
    for r in paired:
        assert r["wins"] + r["ties"] + r["losses"] == r["cases"]
        assert r["coverage_lo"] <= r["coverage_hi"]
    stream.seek(0)
    assert replay(stream, cases) == 126 * 7
    first = json.loads(stream.getvalue().splitlines()[0])
    first["trace"]["reward"] = 7
    with pytest.raises(ValueError, match="line 1"):
        replay(StringIO(json.dumps(first)), cases)
    with pytest.raises(ValueError, match="No trajectories"):
        replay(StringIO(""), cases)


def test_cli_round_trip_and_no_overwrite(dataset, monkeypatch, tmp_path, capsys):
    from src.agent_rl.multitool import __main__ as cli
    query, tasks = dataset
    monkeypatch.setattr(cli, "AISQuery", lambda: query)
    monkeypatch.setattr(cli, "load_tasks", lambda *_a, **_kw: tasks)
    args = ["benchmark", "--splits", "2020", "--budgets", "2", "--episodes", "0",
            "--output", str(tmp_path)]
    cli.main(args)
    cli.main(["replay", str(tmp_path / "traces.jsonl")])
    assert "Verified 630 multi-tool traces" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(args)
    cli.main(["demo", "--task", "anomaly", "--vessel", "18393", "--month", "2019-09",
              "--policy", "knn_replan"])
    assert "yes (certified)" in capsys.readouterr().out
