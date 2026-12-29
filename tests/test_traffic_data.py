"""Verify admission, evaluation-only identity masks and the held-out data boundary."""
import csv
from datetime import date
from types import SimpleNamespace

import pytest

from src.agent_rl import traffic
from src.agent_rl.asymmetric import data as historical, forward
from src.agent_rl.exchange import source
from src.agent_rl.traffic import data


def _rows(*ids):
    return [(v, "N28W092", 7 + v % 131, "3" * 10 + "." * 70, "gulf") for v in ids]


def test_new_dates_follow_validation_and_include_weekdays_and_weekends():
    assert len(data.TRAIN) == 6 and len(data.VALID) == 2 and len(data.DAYS) == 6
    assert max(data.TRAIN) < min(data.VALID) <= max(data.VALID) < min(data.DAYS)
    assert tuple(sorted(data.SHA)) == data.DEV + data.DAYS
    archive = set(historical.archived()) | set(historical.DAYS) | set(forward.DAYS)
    archive.update(historical.fleet.DAYS)
    archive.update(source.PINS)
    archive.update(source.REJECTED)
    archive.update(data._read(historical.prior.DATA.parent / "screened.json"))
    for dates in historical.DATES.values():
        archive.update(dates)
    assert archive.isdisjoint(data.DAYS)
    assert {(d.month, d.weekday() >= 5) for d in map(date.fromisoformat, data.DAYS)} == {
        (m, weekend) for m in (3, 4, 5) for weekend in (False, True)}


def test_repeated_identities_stay_on_the_desk_in_identical_order(tmp_path):
    day = data.DAYS[0]
    original = _rows(*range(1500))
    before, after = tmp_path / "a", tmp_path / "b"
    before.mkdir()
    after.mkdir()
    ids, info = data.panel(original, day, set(), before)
    repeated = set(range(1200))
    other, masked = data.panel(original[::-1], day, repeated, after)
    assert ids == other == set(range(1500))
    x = data.read_panel(before / f"{day}.csv", day, info)
    y = data.read_panel(after / f"{day}.csv", day, masked)
    assert all(r.scored for r in x)
    assert sum(r.scored for r in y) == 300
    assert len(x) == len(y) == 1500
    assert [(r.case_id, r.arrival, r.zone, r.minutes) for r in x] == [
        (r.case_id, r.arrival, r.zone, r.minutes) for r in y]
    with pytest.raises(ValueError, match="duplicate"):
        data.panel(_rows(1, 1), day, set(), tmp_path)


@pytest.fixture
def study(tmp_path, monkeypatch):
    raw, cases = tmp_path / "private", tmp_path / "study/cases"
    calls = []

    def inputs(_, day, mirror):
        calls.append(day)
        i = tuple(data.SHA).index(day)
        return _rows(1000, i + 1, i + 2)

    monkeypatch.setattr(data, "_candidates", inputs)
    data.prepare(raw, cases, "dev")
    assert calls == list(data.DEV)
    calls.clear()
    data._write(cases.parent / "lock.json", {"dev_sha256": data.digest(cases / "dev.json")})
    monkeypatch.setattr(traffic, "benchmark", SimpleNamespace(read_lock=lambda _: True), raising=False)
    return raw, cases, calls


def test_all_development_and_previous_test_ids_excluded_only_from_scoring(study):
    raw, cases, calls = study
    data.prepare(raw, cases, "blind")
    assert calls == list(data.DAYS)
    for d in data.SHA:
        records = data.load(d, cases)
        assert len(records) == 3
        assert sum(r.scored for r in records) == (3 if d in data.TRAIN else 1)
    manifest = data._read(cases / "blind.json")
    assert manifest["distinct_ids"] == len(data.SHA) + 2
    assert {f.name for f in cases.iterdir()} == {"dev.json", "blind.json", *(
        f"{d}.csv" for d in data.SHA)}
    with pytest.raises(FileExistsError):
        data.prepare(raw, cases, "blind")


@pytest.mark.parametrize("bad", ["ids", "lock", "dev", "weights"])
def test_tamper_fails_before_any_holdout_reads(study, bad, monkeypatch):
    raw, cases, calls = study
    if bad == "weights":
        def broken(_):
            raise ValueError("wrong weights")
        monkeypatch.setattr(traffic.benchmark, "read_lock", broken)
    else:
        path = {"ids": raw / data.EXCLUSIONS, "lock": cases.parent / "lock.json",
                "dev": cases / f"{data.TRAIN[0]}.csv"}[bad]
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        data.prepare(raw, cases, "blind")
    assert not calls


@pytest.mark.parametrize(("column", "value"), [(0, "MMSI"), (1, "N22W127"), (2, "138"),
                                               (3, "." * 80), (4, "true"), (4, "0")])
def test_record_checks_survive_rehash(tmp_path, column, value):
    day = data.VALID[0]
    _, info = data.panel(_rows(1, 2), day, set(), tmp_path)
    path = tmp_path / f"{day}.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    rows[1][column] = value
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError):
        data.read_panel(path, day, dict(info, csv_sha256=data.digest(path)))


def test_scratch_cannot_publish_private_identities(tmp_path):
    with pytest.raises(ValueError):
        data.prepare(tmp_path / "cases/raw", tmp_path / "cases", "dev")
