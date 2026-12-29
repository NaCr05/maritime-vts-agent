"""Validate the complete public risk panel and its legacy comparators."""
import csv
from itertools import product
import json

import pytest

from src.agent_rl.stream.benchmark import TAPES
from src.agent_rl.stream.data import DATA, HELD_OUT
from src.agent_rl.stream.env import TASKS
from src.agent_rl.stream.policy import SEEDS
from src.agent_rl.stream.risk import CAPS, FOLDS, PENALTIES
from src.agent_rl.stream.risk_benchmark import LEGACY, POLICIES
from ui.risk_page import _comparison


def _table(path, field):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {(r["split"], r["task"], r["scenario"], r[field]): r for r in rows}
    assert len(rows) == len(table)
    return table


def test_risk_release_and_original_baseline_parity():
    folder = DATA / "risk"
    original = _table(DATA / "summary.csv", "policy")
    summary = _table(folder / "summary.csv", "policy")
    paired = _table(folder / "paired.csv", "baseline")
    stability = _table(folder / "stability.csv", "baseline")
    assert set(summary) == set(product(HELD_OUT, TASKS, TAPES, POLICIES))
    assert set(paired) == set(stability) == {k for k in summary if k[-1] != "risk_voi"}
    for key, row in summary.items():
        assert 0 <= float(row["waste"]) <= float(row["queries"]) <= 2
        if key[-1] in LEGACY:
            assert dict(original[key], waste=row["waste"]) == row
    for key, pair in paired.items():
        focal = summary[(*key[:3], "risk_voi")]
        for field in ("loss", "queries", "waste", "fnr", "fpr"):
            delta = float(summary[key][field]) - float(focal[field])
            assert float(pair["delta_" + field]) == pytest.approx(delta, abs=1.1e-6)
            assert float(pair[field + "_lo"]) <= float(pair[field + "_hi"])
        row = stability[key]
        assert 0 <= int(row["joint_wins"]) <= min(
            int(row[m + "_wins"]) for m in ("loss", "fnr", "waste"))
        assert len(_comparison(*key)[0]) == len(POLICIES)


def test_risk_protocol_and_validation_constraints():
    report = json.loads((DATA / "risk" / "protocol.json").read_text(encoding="utf-8"))
    assert tuple(report["seeds"]) == SEEDS and report["folds"] == FOLDS
    assert report["draws"] == 10000 and tuple(report["penalties"]) == PENALTIES
    seen = set()
    for row in report["settings"]:
        seen.add((row["task"], row["seed"], row["scenario"]))
        fn, fp = CAPS[row["task"]]
        assert row["validation"]["voi"]["rule"]["penalty"] == 0
        for r in row["validation"].values():
            assert r["rule"]["penalty"] in PENALTIES
            assert r["feasible"] == (r["fnr"] <= fn and r["fpr"] <= fp)
    assert seen == set(product(TASKS, SEEDS, TAPES))
    assert len(seen) == len(report["settings"])
