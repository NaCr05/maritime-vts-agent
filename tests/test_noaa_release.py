"""Verify the published NOAA tables and paired examples without fitting."""
import csv
import json

import pytest

from src.agent_rl.hierarchical import benchmark, report
from src.agent_rl.hierarchical.data import DATA, load
from src.agent_rl.hybrid.horizon import joint


def _read(table):
    with (DATA / table).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_noaa_tables_agree_and_count_vessels_once():
    scope = load()
    ceiling = {(r["split"], r["failure"]): r for r in _read("capacity.csv")}
    scores = {}
    for r in _read("summary.csv"):
        split, budget, failure = r["split"], r["budget"], r["failure"]
        key = split, budget, failure, r["policy"]
        assert key not in scores and r["tape"] == "pooled"
        assert int(r["cases"]) == len(scope[split]) and int(r["seeds"]) == len(benchmark.SEEDS)
        limit = float(ceiling[split, failure]["feasible_" + budget])
        assert 0 <= float(r["coverage"]) <= limit + 1e-6
        assert float(r["coverage"]) - 0.02 * float(r["credits"]) == pytest.approx(float(r["reward"]), abs=1.1e-6)
        scores[key] = r
    assert len(scores) == 5 * len(benchmark.BUDGETS) * 3 * len(benchmark.METHODS)
    pairs = _read("paired.csv")
    stability = _read("stability.csv")
    assert len(pairs) == len(stability) == 5 * len(benchmark.BUDGETS) * 3 * (len(benchmark.METHODS) - 1)
    for r in pairs + stability:
        key = r["split"], r["budget"], r["failure"]
        a, b = scores[key + ("hrl",)], scores[key + (r["baseline"],)]
        n = int(a["seeds"]) * int(a["tapes"]) if "runs" in r else int(a["cases"])
        assert sum(int(r[k]) for k in ("wins", "ties", "losses")) == n
        if "runs" not in r:
            for metric in ("coverage", "reward"):
                delta = float(a[metric]) - float(b[metric])
                assert float(r["delta_" + metric]) == pytest.approx(delta, abs=1.6e-6)
    for r in _read("routing.csv"):
        a = scores[r["split"], r["budget"], r["failure"], r["policy"]]
        assert int(r["traces"]) == int(a["cases"]) * int(a["tapes"]) * int(a["seeds"])
        assert int(r["traces"]) == sum(int(r["first_" + k]) for k in ("joint", "anomaly", "voyage"))
        assert int(r["local"]) == sum(int(r["cap_" + k]) for k in ("2", "4", "6", "other"))


def test_saved_noaa_pairs_replay():
    scope = load()
    examples = json.loads((DATA / "examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 6
    for a, b in zip(examples[::2], examples[1::2], strict=True):
        assert all(a[k] == b[k] for k in ("split", "vessel", "budget", "seed", "failure", "tape"))
        assert (a["policy"], b["policy"]) == ("hrl", "manager_sl")
        case = next(p for p in scope[a["split"]] if str(p[0].vessels[0]) == a["vessel"])
        audit = joint(*case, failure=a["failure"], seed=a["tape"])
        for example in (a, b):
            replayed = report.replay(audit, a["budget"], example["route"], example["policy"])
            assert replayed[:3] == (example["decision"], example["credits"], example["calls"])
