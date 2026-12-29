"""Chronological admission, no post-hoc filtering and no early access to the blind days."""
from datetime import date
import sys
from types import SimpleNamespace

import pytest

from src.agent_rl.scheduling import data


def test_dates_and_shared_gate_days():
    assert data.GATE + data.DAYS == tuple(sorted(set(data.SHA)))
    assert len(data.GATE) == 7 and len(data.DAYS) == 10
    assert max(data.history.DAYS) < min(data.GATE)
    assert set(data.GATE).intersection(data.traffic.SHA) == {"2026-03-25", "2026-03-29"}
    assert set(data.DAYS).isdisjoint(data.traffic.SHA)
    assert set(data.DAYS).isdisjoint(data.prior.DAYS)
    assert {d[:7] for d in data.DAYS} == {"2026-03", "2026-04", "2026-05"}
    assert {date.fromisoformat(d).weekday() >= 5 for d in data.DAYS} == {True, False}


@pytest.fixture
def study(tmp_path, monkeypatch):
    scratch, output = tmp_path / "private", tmp_path / "public/cases"
    scratch.mkdir()
    output.mkdir(parents=True)
    calls = []
    audit = dict(distinct_ids=2)
    monkeypatch.setattr(data.history, "manifest", lambda: audit)
    monkeypatch.setattr(data.history, "load", lambda scratch: {1, 2})
    monkeypatch.setattr(data.history, "rebuild", lambda *args: calls.append("history"))

    def read_lock(parent):
        assert parent == output.parent
        if data._read(parent / "lock.json"):
            raise ValueError("Freeze")
        calls.append("freeze")

    def rows(d):
        return [(v, "N28W092", 7, "3" * 10 + "." * 70, "gulf")
                for v in [1, 3, 4 + tuple(data.SHA).index(d)]]

    def read(folder, day, mirror):
        calls.append(day)
        return rows(day)

    def previous(d):
        values = sorted(rows(d), key=lambda r: data.prior._rank(d, r[0]))
        return [data.traffic.Record(data._case_id(d, i), *r[1:4], True)
                for i, r in enumerate(values, 1)]

    monkeypatch.setitem(sys.modules, "src.agent_rl.scheduling.benchmark",
                        SimpleNamespace(read_lock=read_lock))
    monkeypatch.setattr(data, "_candidates", read)
    monkeypatch.setattr(data.traffic, "load", previous)
    return scratch, output, calls


def test_cumulative_masks_preserve_all_arrivals(study):
    scratch, output, calls = study
    data.prepare(scratch, output, "gate")
    assert calls == ["history", *data.GATE]
    gate = data.manifest(output, "gate")
    assert (gate["excluded_ids"], gate["distinct_ids"]) == (2, 10)
    data._write(output.parent / "lock.json", {})
    data.prepare(scratch, output, "blind")
    assert calls == ["history", *data.GATE, "freeze", *data.DAYS]
    batches = [data.load(d, output) for d in data.SHA]
    assert [sum(r.scored for r in rows) for rows in batches] == [2] + [1] * 16
    assert all(len(rows) == 3 for rows in batches)
    blind = data.manifest(output)
    assert (blind["excluded_ids"], blind["distinct_ids"]) == (10, 20)
    assert len(data._read(scratch / data.EXCLUSIONS)) == 10
    assert len(list(output.iterdir())) == len(data.SHA) + 2
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")
    with pytest.raises(ValueError, match="Unknown"):
        data.load(data.history.DAYS[-1], output)


@pytest.mark.parametrize("damage", ["lock", "private", "gate", "window"])
def test_bad_input_never_opens_any_blind_archive(study, damage):
    scratch, output, calls = study
    data.prepare(scratch, output, "gate")
    data._write(output.parent / "lock.json", {"changed": 1} if damage == "lock" else {})
    if damage == "private":
        (scratch / data.EXCLUSIONS).write_text("[]", encoding="utf-8")
    elif damage == "gate":
        path = output / "gate.json"
        gate = data._read(path)
        gate["panels"][data.GATE[0]]["repeats"] = 0
        path.unlink()
        data._write(path, gate)
    elif damage == "window":
        (output / f"{data.GATE[-1]}.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        data.prepare(scratch, output, "blind")
    assert not set(calls).intersection(data.DAYS)
    assert not (output / "blind.json").exists()


@pytest.mark.parametrize("filename", ["lock.json", "gate.json", "window"])
def test_checksums_cover_release_inputs(study, filename):
    scratch, output, _ = study
    data.prepare(scratch, output, "gate")
    data._write(output.parent / "lock.json", {})
    data.prepare(scratch, output, "blind")
    path = {"window": output / f"{data.DAYS[0]}.csv", "lock.json": output.parent / "lock.json",
            "gate.json": output / "gate.json"}[filename]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError):
        data.load(data.DAYS[0], output)
