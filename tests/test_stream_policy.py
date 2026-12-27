"""Matched one-step and multistep policies on controlled prediction tasks."""
import csv
import json

import numpy as np
import pytest

from src.agent_rl.stream.benchmark import rollout, run
from src.agent_rl.stream.data import Case, HELD_OUT, load
from src.agent_rl.stream.env import State, inspect
from src.agent_rl.stream.policy import K, Neighbors, POLICIES, choose, fit


def test_knn_averages_boundary_ties_including_unseen_history():
    # 10 exact neighbors and 60 equally close ones. All 30 remaining
    # places have mean 0.5, independent of how the tied rows are ordered.
    codes = np.array([129] * 10 + [130] * 30 + [131] * 30 + [257] * 10)
    labels = np.array([1] * 10 + [0] * 30 + [1] * 30 + [0] * 10)
    assert K == 40
    for order in (slice(None), slice(None, None, -1)):
        model = Neighbors(codes[order], 2, labels[order, None])
        assert model.predict(129)[0] == 0.625
        assert model.predict(132)[0] == pytest.approx(4 / 7)
        assert model.predict(385)[0] == 0.5


def _train(positive, negative):
    cases = [Case(str(i), (positive + "0" * 20) if i % 2 else (negative + "3" * 20))
             for i in range(300)]
    return fit(cases, "slow", 23)


def test_long_term_value_crosses_three_uninformative_observations():
    estimate = _train("3" * 40 + "." * 20, "3" * 60)
    state = State(("moving",))
    assert choose(estimate, "one_step", state) == "alert"
    assert choose(estimate, "no_wait", state) == "alert"
    assert choose(estimate, "rl", state) == "wait"
    case = Case("holdout", "3" * 40 + "." * 20 + "0" * 20)
    row, _ = rollout(case, "slow", "nominal", 29, "rl", estimate)
    assert row["path"] == "WWWWA" and row["loss"] == 0.24
    late, _ = rollout(case, "slow", "nominal", 29, "no_early", estimate)
    assert late["tick"] == 5 and late["loss"] == 0.3


def test_learned_query_uses_information_absent_from_the_free_signal():
    estimate = _train("3" + "0" * 9 + "3" * 50, "3" * 60)
    state = State(("moving",))
    assert choose(estimate, "rl", state) == "query"
    assert choose(estimate, "no_query", state) == "alert"
    for block, expected in [("3" * 10, "clear"), ("3" + "0" * 9, "alert")]:
        observed = State(state.bulletins, ((0, inspect(block)),))
        assert choose(estimate, "rl", observed) == expected


def test_end_to_end_small_panel(tmp_path):
    data = {k: cases[:12] for k, cases in load().items()}
    out = tmp_path / "run"
    run(data, out, seeds=(11,), schedules={"nominal": (29,)}, draws=10)
    with (out / "paths.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(HELD_OUT) * 12 * len(POLICIES)
    assert {r["vessel"] for r in rows} == {c.case_id for s in HELD_OUT for c in data[s]}
    assert len(json.loads((out / "protocol.json").read_text())["settings"]) == 2
    with pytest.raises(FileExistsError):
        run(data, out)
