"""Guard the split between development, freeze and held-out evaluation."""
import csv
import json

import pytest

from src.agent_rl.cvar import benchmark as b


def test_smoke_exercises_every_strategy_without_new_dates(tmp_path, monkeypatch):
    def refuse(*args):
        raise AssertionError("A development run tried to read the holdout")

    monkeypatch.setattr(b.data, "load", refuse)
    out = tmp_path / "smoke"
    b.run(out, smoke=True)
    for name, count in (("summary", 54), ("paired", 48), ("returns", 4)):
        with (out / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count and all(r["day"] == "smoke" for r in rows)
    with pytest.raises(FileExistsError):
        b.run(out, smoke=True)


def test_changed_configuration_rejected_before_evaluation(tmp_path):
    (tmp_path / "cases").mkdir()
    dev = tmp_path / "cases/dev.json"
    dev.write_text(json.dumps(dict(verified_previous=b.data.archived())), encoding="utf-8")
    spec = b.protocol(tmp_path)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(dict(spec, fits=[], rounds=100)), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        b.run(tmp_path / "out", folder=tmp_path)
    with pytest.raises(FileExistsError):
        b.freeze(lock, folder=tmp_path)
    assert not (tmp_path / "out").exists()


def test_ineligible_policy_reverts_to_frozen_residual(monkeypatch):
    def prior(groups, task, tape, profile, rule, old, pair, forecast):
        yield rule

    monkeypatch.setattr(b.prior, "_rollout", prior)
    model = ((None, None, {}), {("tight", "task_cvar"): None}, {})
    assert list(b._play([], "slow", 29, "tight", "task_cvar", model)) == ["residual"]
    for policy in b.metrics.POLICIES:
        assert list(b._play([], "slow", 29, "open", policy, model)) == ["risk_sl"]
