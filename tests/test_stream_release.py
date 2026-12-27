"""Re-fit the UI examples and cross-check the published comparison tables."""
import csv
from itertools import product
import json

import pytest

from src.agent_rl.stream.benchmark import TAPES, rollout
from src.agent_rl.stream.data import DATA, HELD_OUT, load
from src.agent_rl.stream.env import SCENARIOS, TASKS, target
from src.agent_rl.stream.policy import POLICIES, SEEDS, fit


def _read(name, key, policies):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {(r["split"], r["task"], r["scenario"], r[key]): r for r in rows}
    assert len(table) == len(rows)
    assert set(table) == set(product(HELD_OUT, TASKS, SCENARIOS, policies))
    return table


def test_published_costs_and_comparisons():
    splits = load()
    others = set(POLICIES) - {"rl"}
    summary = _read("summary", "policy", POLICIES)
    paired = _read("paired", "baseline", others)
    stability = _read("stability", "baseline", others)
    for (split, task, scenario, policy), row in summary.items():
        prices = SCENARIOS[scenario]
        n = len(splits[split])
        y = sum(target(c.minutes, task) for c in splits[split])
        assert (int(row["cases"]), int(row["positives"])) == (n, y)
        assert (int(row["seeds"]), int(row["tapes"])) == (len(SEEDS), len(TAPES[scenario]))
        assert float(row["fp"]) / (n - y) == pytest.approx(float(row["fpr"]), abs=1e-6)
        assert float(row["fn"]) / y == pytest.approx(float(row["fnr"]), abs=1e-6)
        tick = float(row["delay_minutes"]) / 10
        base = (1000 * float(row["fp"]) + prices.miss * float(row["fn"])) / n
        base += prices.wait * tick + prices.query * float(row["queries"])
        extra = 1000 * float(row["loss"]) - base
        assert -0.001 <= extra <= prices.delay * min(tick, 5 * y / n) + 0.001
        if policy == "rl":
            continue
        key = split, task, scenario, policy
        p, s = paired[key], stability[key]
        diff = float(row["loss"]) - float(summary[split, task, scenario, "rl"]["loss"])
        assert diff == pytest.approx(float(p["delta_loss"]), abs=1.1e-6)
        assert float(s["min_delta"]) <= float(p["delta_loss"]) <= float(s["max_delta"])
        for report, size in [(p, n), (s, len(SEEDS) * len(TAPES[scenario]))]:
            assert sum(int(report[k]) for k in ("wins", "ties", "losses")) == size


@pytest.mark.parametrize("task", TASKS)
def test_published_examples_match_frozen_stream_policy(task):
    splits = load()
    examples = json.loads((DATA / "examples.json").read_text(encoding="utf-8"))
    subset = [r for r in examples if r["task"] == task]
    assert subset
    estimate = fit(splits["train"], task, SEEDS[0])
    for r in subset:
        assert r["seed"] == SEEDS[0] and r["tape"] == TAPES["nominal"][0]
        assert r["policy"] == "rl" and r["scenario"] == "nominal" and r["split"] in HELD_OUT
        case = next(c for c in splits[r["split"]] if c.case_id == r["case_id"])
        row, steps = rollout(case, task, "nominal", r["tape"], "rl", estimate, capture=True)
        assert steps == r["steps"] and row["loss"] == r["loss"] and row["target"] == r["target"]
        assert r["report_minutes"] == 20 - case.minutes[60:].count(".")
        assert r["slow_minutes"] == case.minutes[60:].count("0")
