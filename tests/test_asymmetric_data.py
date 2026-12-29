"""Retrospective roster integrity, provenance and pre-release boundaries."""
from datetime import date
from types import SimpleNamespace

import pytest

from src.agent_rl import asymmetric
from src.agent_rl.asymmetric import data
from src.agent_rl.exchange import source


def _rows(*ids):
    return [(v, "N28W092", 7 + v % 131, "3" * 80, "gulf") for v in ids]


def test_unused_dates_span_weekdays_and_weekends():
    archive = data.archived()
    assert len(archive) == 54
    assert set(data.DEV) <= archive.keys()
    assert (data.TRAIN, data.VALID) == (data.prior.TRAIN, data.prior.VALID)
    old = set(archive) | set(source.PINS) | set(source.REJECTED) | set(data.fleet.DAYS)
    for days in data.DATES.values():
        old.update(days)
    old.update(data._read(data.prior.DATA.parent / "screened.json"))
    assert old.isdisjoint(data.DAYS)
    assert len(data.DAYS) == 6 and max(data.DAYS) < min(data.TRAIN)
    dates = list(map(date.fromisoformat, data.DAYS))
    assert {(d.month, d.weekday() >= 5) for d in dates} == {
        (m, weekend) for m in (2, 3, 4) for weekend in (False, True)}


def test_no_truncation_or_selection_on_outcomes(tmp_path):
    excluded, earlier = {2, 4}, {7}
    rows = _rows(*range(1, 1402))
    chosen, info = data.panel(rows, data.DAYS[0], excluded, earlier, tmp_path)
    assert chosen == set(range(1, 1402)) - excluded - earlier
    assert (info["available"], info["selected"]) == (1398, 1398)
    assert info["excluded_development"] == 2 and info["excluded_previous_days"] == 1
    changed = [(v, z, t, trace[:10] + "." * 70, r) for v, z, t, trace, r in reversed(rows)]
    assert data.panel(changed, data.DAYS[1], excluded, earlier, tmp_path)[0] == chosen
    assert data.panel(_rows(1), data.DAYS[2], set(), set(), tmp_path)[0] == {1}
    with pytest.raises(ValueError, match="Duplicate"):
        data.panel(_rows(8, 8), data.DAYS[3], excluded, earlier, tmp_path)
    with pytest.raises(ValueError, match="No distinct"):
        data.panel(_rows(2, 4), data.DAYS[3], excluded, earlier, tmp_path)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    scratch, output = tmp_path / "raw", tmp_path / "study/cases"
    # Synthetic identities. Reconstructing the older cohorts must never
    # trigger a source read of any of the six retrospective test days.
    monkeypatch.setattr(data, "recover", lambda *_: (set(range(data.PREVIOUS_IDS)), data.archived()))
    monkeypatch.setattr(data, "_auxiliary", lambda *_: (set(range(5000)), set(range(46000, 48160))))
    monkeypatch.setattr(data, "_candidates", lambda *_: pytest.fail("unfrozen data access"))
    monkeypatch.setattr(asymmetric, "benchmark", SimpleNamespace(read_lock=lambda _: None), raising=False)
    data.prepare(scratch, output, "dev")
    audit = data._check_dev(output)
    assert audit["excluded_ids"] == 48160 and audit["distinct_auxiliary"] == 7160
    lock = output.parent / "lock.json"
    return scratch, output, lock


def test_private_exclusions_and_digest_must_match_before_read(archive):
    scratch, output, lock = archive
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    data._write(lock, {"dev_sha256": "bad"})
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, output, "blind")
    lock.unlink()
    data._write(lock, {"dev_sha256": data.digest(output / "dev.json")})
    (scratch / data.EXCLUSIONS).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Modified"):
        data.prepare(scratch, output, "blind")


def test_release_rejects_changed_scheduler(archive, monkeypatch):
    scratch, output, lock = archive
    data._write(lock, {"dev_sha256": data.digest(output / "dev.json")})

    def fail(folder):
        assert folder == lock.parent
        raise ValueError("stale scheduler")

    monkeypatch.setattr(asymmetric.benchmark, "read_lock", fail)
    with pytest.raises(ValueError, match="stale scheduler"):
        data.prepare(scratch, output, "blind")


@pytest.mark.parametrize("retain", [False, True])
def test_publish_anonymous_disjoint_days_only(archive, monkeypatch, retain):
    scratch, output, lock = archive
    data._write(lock, {"dev_sha256": data.digest(output / "dev.json")})

    def records(_, day, mirror):
        return _rows(46088, 70001, 80000 + data.DAYS.index(day))

    monkeypatch.setattr(data, "_candidates", records)
    data.prepare(scratch, output, "blind", save_ids=retain)
    audit = data._read(output / "blind.json")
    assert audit["distinct_panel_ids"] == 7
    assert [len(data.load(d, output)) for d in data.DAYS] == [2, 1, 1, 1, 1, 1]
    assert not (output / data.EXCLUSIONS).exists() and not (output / data.BLIND_IDS).exists()
    ids = scratch / data.BLIND_IDS
    assert ids.exists() == retain
    if retain:
        assert data._read(ids) == [70001, *range(80000, 80006)]
        assert data.digest(ids) == audit["identities_sha256"]
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")
    path = output / f"{data.DAYS[0]}.csv"
    path.write_text(path.read_text().replace("33", "22"), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        data.load(data.DAYS[0], output)


def test_source_failure_does_not_release_a_partial_day(archive, monkeypatch):
    scratch, output, lock = archive
    data._write(lock, {"dev_sha256": data.digest(output / "dev.json")})
    monkeypatch.setattr(data, "_candidates", lambda *_: _rows(80000))
    with pytest.raises(ValueError, match="No distinct"):
        data.prepare(scratch, output, "blind", save_ids=True)
    assert not any(output.glob("*.csv"))
    assert not (output / "blind.json").exists() and not (scratch / data.BLIND_IDS).exists()


def test_external_roster_pins_its_own_source(tmp_path):
    day, pin = "2031-01-01", "a" * 64
    _, info = data.panel(_rows(1, 2), day, set(), set(), tmp_path, source_sha=pin)
    path = tmp_path / f"{day}.csv"
    assert len(data.read_panel(path, day, info, pin)) == 2
    with pytest.raises(ValueError, match="checksum"):
        data.read_panel(path, day, info, "b" * 64)
    with pytest.raises(ValueError, match="Inconsistent"):
        data.read_panel(path, day, dict(info, historical_overlap=1), pin)
