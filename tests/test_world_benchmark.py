"""Small development-only workflow and fail-closed release checks."""
import csv
import json

import pytest

from src.agent_rl.world import benchmark as bench


def test_smoke_never_reads_a_blind_panel(tmp_path, monkeypatch):
    original = bench.data.load
    days = []

    def checked(day, folder):
        assert day in bench.data.DEV
        days.append(day)
        return original(day, folder)

    monkeypatch.setattr(bench.data, "load", checked)
    out = tmp_path / "smoke"
    bench.run(out, smoke=True)
    assert set(days) == set(bench.data.DEV)

    def rows(name):
        with (out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    summary, paired = rows("summary.csv"), rows("paired.csv")
    assert len(summary) == 48 and len(paired) == 42
    assert {r["policy"] for r in summary} == set(bench.POLICIES)
    assert len(rows("forecast.csv")) == 4
    with pytest.raises(FileExistsError):
        bench.run(out, smoke=True)


def test_changed_protocol_rejected_before_any_fit(tmp_path):
    path = tmp_path / "lock.json"
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases/dev.json").write_text("{}", encoding="utf-8")
    spec = bench.protocol(tmp_path)
    spec["tapes"] = [1]
    path.write_text(json.dumps(dict(**spec, fits=[])), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        bench.run(tmp_path / "out", folder=tmp_path)
    assert not (tmp_path / "out").exists()
    with pytest.raises(FileExistsError):
        bench.freeze(path, folder=tmp_path)
