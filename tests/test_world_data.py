"""Synthetic reconstruction, cross-day exclusions and freeze checks for world panels."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.agent_rl.world import data

FIRST = 200000000
N = 32


def _frame(day):
    # In this fixture arrival alone identifies the vessel, even across dates.
    origin = pd.Timestamp(day, tz="UTC")
    return pd.DataFrame([
        dict(mmsi=FIRST + i, latitude=35, longitude=-75, sog=3.0,
             base_date_time=origin + pd.Timedelta(minutes=60 + 10 * i + offset))
        for i in range(N) for offset in (0, 2, 6, 9)])


@pytest.fixture
def panels(tmp_path, monkeypatch):
    prior = data.previous
    archived = tmp_path / "prior"
    archived.mkdir()
    monkeypatch.setattr(prior, "DATA", archived)
    monkeypatch.setattr(prior, "MIN_CASES", 2)
    monkeypatch.setattr(prior, "LIMITS", dict.fromkeys(data.PREVIOUS, 2))
    monkeypatch.setattr(data, "MIN_CASES", 2)
    monkeypatch.setattr(data, "LIMIT", 2)
    old, opened = set(), []
    for day in data.PREVIOUS:
        chosen, _ = prior.panel(prior.daily(_frame(day), day), day, set(), old, archived)
        old.update(chosen)

    def synthetic(scratch, source, days):
        day, = days
        assert source["files"][f"ais-{day}.parquet"] == {**prior.SHA, **data.SHA}[day]
        opened.append(day)
        return _frame(day)

    monkeypatch.setattr(data, "cleaned", synthetic)
    return tmp_path / "raw", tmp_path / "cases", old, opened


def _lock(output):
    stamp = data.digest(output / "dev.json")
    (output.parent / "lock.json").write_text(json.dumps({"dev_sha256": stamp}), encoding="utf-8")
    return stamp


def test_reconstruct_exclude_then_freeze_and_open_new_days(panels):
    scratch, output, old, opened = panels
    data.prepare(scratch, output, "dev")
    assert opened == [*data.PREVIOUS, *data.DEV]
    audit = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert audit["previous_ids"] == len(old) == 14
    assert audit["verified_previous"] == {
        day: data.digest(data.previous.DATA / f"{day}.csv") for day in data.PREVIOUS}
    assert audit["distinct_panel_ids"] == 4
    ids = scratch / data.EXCLUSIONS
    excluded = set(json.loads(ids.read_text(encoding="utf-8")))
    assert old < excluded and len(excluded) == 18
    assert data.digest(ids) == audit["exclusion_sha256"]
    stamp = _lock(output)
    data.prepare(scratch, output, "blind", mirror=True)
    assert opened == [*data.PREVIOUS, *data.DEV, *data.DAYS]
    blind = json.loads((output / "blind.json").read_text(encoding="utf-8"))
    assert blind["dev_sha256"] == stamp and blind["distinct_panel_ids"] == 10
    for i, day in enumerate(data.DAYS):
        info = blind["panels"][day]
        assert info["excluded_development"] == len(excluded)
        assert info["excluded_previous_days"] == 2 * i
        assert info["available"] == N - len(excluded) - 2 * i
        assert info["selected"] == 2 and info["observed_minutes"] == 8
    new = [FIRST + r.arrival - 7 for day in (*data.DEV, *data.DAYS) for r in data.load(day, output)]
    assert len(set(new)) == len(new) == 14
    assert not old.intersection(new)
    assert excluded == old.union(new[:4])
    assert {p.name for p in output.iterdir()} == {
        "dev.json", "blind.json", *(f"{day}.csv" for day in (*data.DEV, *data.DAYS))}
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


def test_changed_previous_selection_aborts_before_new_dates(panels):
    scratch, output, _, opened = panels
    last = data.PREVIOUS[-1]
    path = data.previous.DATA / f"{last}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="reconstruction differs"):
        data.prepare(scratch, output, "dev")
    assert opened == list(data.PREVIOUS)
    assert not (scratch / data.EXCLUSIONS).exists()
    assert not list(output.iterdir())
    with pytest.raises(ValueError, match="Unknown"):
        data.load(last, output)


def test_changes_abort_before_first_blind_read(panels):
    scratch, output, _, opened = panels
    data.prepare(scratch, output, "dev")
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    lock = output.parent / "lock.json"
    lock.write_text('{"dev_sha256":"wrong"}', encoding="utf-8")
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, output, "blind")
    _lock(output)
    ids = scratch / data.EXCLUSIONS
    original = ids.read_bytes()
    ids.write_bytes(b"[]")
    with pytest.raises(ValueError, match="exclusions"):
        data.prepare(scratch, output, "blind")
    ids.write_bytes(original)
    path = output / f"{data.VALID}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        data.prepare(scratch, output, "blind")
    assert opened == [*data.PREVIOUS, *data.DEV]


def test_verify_crlf_and_reject_structural_damage(panels):
    scratch, output, _, _ = panels
    data.prepare(scratch, output, "dev")
    day = data.TRAIN_WORLD
    path = output / f"{day}.csv"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"\n", b"\r\n"))
    assert len(data.load(day, output)) == 2
    header, first, second = original.splitlines(keepends=True)
    manifest = output / "dev.json"
    audit = json.loads(manifest.read_text(encoding="utf-8"))
    for damaged in (header + first + first, header + second + first,
                    original.replace(b"N32W076", b"N32W077")):
        path.write_bytes(damaged)
        audit["panels"][day]["csv_sha256"] = data.digest(path)
        manifest.write_text(json.dumps(audit), encoding="utf-8")
        with pytest.raises(ValueError):
            data.load(day, output)


def test_new_selection_uses_rank_not_outcome_and_enforces_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "LIMIT", 4)
    monkeypatch.setattr(data, "MIN_CASES", 2)
    day = data.VALID
    records = list(data.daily(_frame(day), day))
    changed = [(v, zone, t, m[:10] + "4" * 70) for v, zone, t, m in records[::-1]]
    expected = sorted(range(FIRST, FIRST + N),
                      key=lambda v: sha256(f"concurrent-v1:{day}:{v}".encode()).digest())[:4]
    for i, rows in enumerate((records, changed)):
        output = tmp_path / str(i)
        output.mkdir()
        chosen, _ = data.panel(rows, day, set(), set(), output)
        assert chosen == set(expected)
    with pytest.raises(ValueError, match="Too few"):
        data.panel(records[:1], day, set(), set(), tmp_path)
    assert data._source(data.DAYS, True)["files"] == data._source(data.DAYS, False)["files"]
