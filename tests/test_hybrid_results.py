"""Check the shipped traces and tables without retraining the policies."""
import csv
import json
from pathlib import Path

import pytest

from src.agent_rl.hybrid import benchmark, horizon
from src.agent_rl.hybrid.routing import ANCHOR, FQ, Q, SL
from src.agent_rl.multitool.data import load_tasks


DOCS = Path(__file__).resolve().parents[1] / "docs" / "hybrid"


def rows(name):
    with (DOCS / name).open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    assert records
    return records


@pytest.fixture(scope="module")
def summary():
    records = rows("summary.csv")
    index = {(r["split"], r["goal"], r["budget"], r["subset"], r["policy"]): r for r in records}
    assert len(index) == len(records)
    return index


def test_saved_examples_replay_against_bundled_ais():
    config = json.loads((DOCS / "config.json").read_text(encoding="utf-8"))
    settings = dict(seed=config["tape_seed"], failure=config["failure"])
    cases = {(x.question.kind, x.vessels[0], x.month): x for x in load_tasks() if len(x.vessels) == 1}
    examples = json.loads((DOCS / "examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 4
    for sample in examples:
        goal, vessel, month = sample["goal"], sample["vessel"], sample["month"]
        if goal in ("staged", "joint"):
            audit = horizon.joint(cases["anomaly", vessel, month], cases["voyage", vessel, month], **settings)
        else:
            audit = horizon.build(cases[sample["kind"], vessel, month], goal, **settings)
        traces = sample["policies"]
        assert set(traces) == {ANCHOR, SL, FQ, Q, "hybrid", "no_rl", "fixed", "cheap_first"}
        for policy, trace in traces.items():
            benchmark._verify_trace(audit, trace, policy, sample["budget"], goal, traces[ANCHOR])


def test_short_baselines_match_previous_release(summary):
    for old in rows("../multitool/summary.csv"):
        if old["policy"] not in {ANCHOR, SL, FQ, Q, "fixed"} or old["task"] == "observed":
            continue
        subset = "switch" if old["task"] == "requires_switch" else old["task"]
        current = summary[old["split"], "short", old["budget"], subset, old["policy"]]
        for field in ("cases", "groups", "certified", "coverage", "return", "credits", "calls", "seed_counts"):
            assert current[field] == old[field]


def _check_delta(row, left, right):
    assert row["cases"] == left["cases"] == right["cases"]
    for field in ("coverage", "return"):
        # The three columns are independently rounded to six decimals.
        difference = float(left[field]) - float(right[field])
        assert float(row["delta_" + field]) == pytest.approx(difference, abs=1.6e-6)
        assert float(row[field + "_lo"]) <= float(row[field + "_hi"])


def test_paired_and_decomposition_tables(summary):
    for r in rows("paired.csv"):
        key = r["split"], r["goal"], r["budget"], r["subset"]
        assert sum(int(r[k]) for k in ("wins", "losses", "ties")) == int(r["cases"])
        _check_delta(r, summary[key + (r["policy"],)], summary[key + (r["baseline"],)])
    for r in rows("decomposition.csv"):
        joint, staged = [summary[r["split"], goal, r["budget"], "all", r["policy"]]
                         for goal in ("joint", "staged")]
        assert r["joint"] == joint["certified"] and r["staged"] == staged["certified"]
        _check_delta(r, staged, joint)


def test_default_stress_setting_reproduces_staged_results(summary):
    config = json.loads((DOCS / "config.json").read_text(encoding="utf-8"))
    checked = set()
    for r in rows("stress.csv"):
        if int(r["seed"]) == config["tape_seed"] and float(r["failure"]) == config["failure"]:
            key = r["split"], "staged", r["budget"], "all", r["policy"]
            checked.add(key)
            for field in ("cases", "feasible", "certified", "credits"):
                assert r[field] == summary[key][field]
            assert r["mean_return"] == summary[key]["return"]
    assert checked == {k for k in summary if k[1] == "staged" and k[3] == "all"}
