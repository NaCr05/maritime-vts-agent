"""Exercise both stages without downloading or opening any historical AIS files."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.agent_rl.cvar import data

FIRST = 200000000
N = 42


def frame(day):
    # Recover a synthetic identifier from its arrival time to check cross-day exclusion.
    origin = pd.Timestamp(day, tz="UTC")
    return pd.DataFrame([
        dict(mmsi=FIRST + i, latitude=35, longitude=-75, sog=3.0,
             base_date_time=origin + pd.Timedelta(minutes=60 + 10 * i + offset))
        for i in range(N) for offset in (0, 2, 6, 9)])


@pytest.fixture
def panels(tmp_path, monkeypatch):
    old, world = data.concurrent, data.world
    for module, name in ((old, "concurrent"), (world, "world")):
        archive = tmp_path / name
        archive.mkdir()
        monkeypatch.setattr(module, "DATA", archive)
        monkeypatch.setattr(module, "MIN_CASES", 2)
    monkeypatch.setattr(old, "LIMITS", dict.fromkeys(world.PREVIOUS, 2))
    monkeypatch.setattr(world, "LIMIT", 2)
    monkeypatch.setattr(data, "MIN_CASES", 2)
    monkeypatch.setattr(data, "LIMIT", 2)
    monkeypatch.setattr(data, "PREVIOUS_IDS", 28)
    seen, opened = set(), []
    for day in data.PREVIOUS:
        owner = old if day in world.PREVIOUS else world
        chosen, _ = owner.panel(data.daily(frame(day), day), day, set(), seen, owner.DATA)
        seen.update(chosen)

    def synthetic(scratch, source, days):
        day, = days
        assert source["files"][f"ais-{day}.parquet"] == {**old.SHA, **world.SHA, **data.SHA}[day]
        opened.append(day)
        return frame(day)

    monkeypatch.setattr(world, "cleaned", synthetic)
    monkeypatch.setattr(data, "cleaned", synthetic)
    return tmp_path / "raw", tmp_path / "cases", seen, opened


def freeze(output):
    stamp = data.digest(output / "dev.json")
    (output.parent / "lock.json").write_text(json.dumps({"dev_sha256": stamp}), encoding="utf-8")
    return stamp


def test_two_archives_and_new_rosters_remain_disjoint(panels):
    scratch, output, old, opened = panels
    data.prepare(scratch, output, "dev")
    assert opened == list(data.PREVIOUS)
    assert [p.name for p in output.iterdir()] == ["dev.json"]
    ids = scratch / data.EXCLUSIONS
    assert json.loads(ids.read_text(encoding="utf-8")) == sorted(old)
    dev = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert dev["verified_previous"] == data.archived() and len(data.archived()) == 14
    assert dev["exclusion_sha256"] == data.digest(ids) and dev["previous_ids"] == len(old) == 28
    stamp = freeze(output)
    data.prepare(scratch, output, "blind", mirror=True)
    assert opened == [*data.PREVIOUS, *data.DAYS]
    audit = json.loads((output / "blind.json").read_text(encoding="utf-8"))
    assert audit["dev_sha256"] == stamp and audit["distinct_panel_ids"] == 10
    new = [FIRST + r.arrival - 7 for day in data.DAYS for r in data.load(day, output)]
    assert len(new) == len(set(new)) == 10 and not old.intersection(new)
    for i, day in enumerate(data.DAYS):
        info = audit["panels"][day]
        assert info["excluded_development"] == len(old)
        assert info["excluded_previous_days"] == i * 2
        assert info["available"] == N - len(old) - i * 2
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


def test_dev_rejects_corrupted_historical_roster(panels):
    scratch, output, _, opened = panels
    path = data.world.DATA / f"{data.world.DAYS[-1]}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="reconstruction differs"):
        data.prepare(scratch, output, "dev")
    assert opened == list(data.PREVIOUS)
    assert not (scratch / data.EXCLUSIONS).exists()
    assert not list(output.iterdir())


def test_blind_fails_closed_before_any_holdout_access(panels):
    scratch, output, _, opened = panels
    data.prepare(scratch, output, "dev")
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    (output.parent / "lock.json").write_text('{"dev_sha256":"wrong"}', encoding="utf-8")
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, output, "blind")
    freeze(output)
    ids = scratch / data.EXCLUSIONS
    saved = ids.read_bytes()
    ids.write_bytes(b"[]")
    with pytest.raises(ValueError, match="exclusions"):
        data.prepare(scratch, output, "blind")
    ids.write_bytes(saved)
    path = data.concurrent.DATA / f"{data.PREVIOUS[0]}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="selections changed"):
        data.prepare(scratch, output, "blind")
    assert opened == list(data.PREVIOUS)


def test_sampling_ignores_outcomes_and_rejects_insufficient_candidates(panels):
    scratch, output, old, _ = panels
    scratch.mkdir()
    output.mkdir()
    day = data.DAYS[0]
    records = list(data.daily(frame(day), day))
    changed = [(v, z, a, m[:10] + "4" * 70) for v, z, a, m in records[::-1]]
    expected = sorted(set(range(FIRST, FIRST + N)) - old,
                      key=lambda v: sha256(f"concurrent-v1:{day}:{v}".encode()).digest())[:2]
    for directory, rows in ((scratch, records), (output, changed)):
        chosen, _ = data.panel(rows, day, old, set(), directory)
        assert chosen == set(expected)
    with pytest.raises(ValueError, match="Too few"):
        data.panel(records[:1], day, old, set(), output)


def test_archive_checksum_and_structural_validation(panels):
    scratch, output, _, _ = panels
    data.prepare(scratch, output, "dev")
    freeze(output)
    data.prepare(scratch, output, "blind")
    day = data.DAYS[-1]
    path = output / f"{day}.csv"
    saved = path.read_bytes()
    path.write_bytes(saved.replace(b"\n", b"\r\n"))
    assert len(data.load(day, output)) == 2
    header, first, _ = saved.splitlines(keepends=True)
    path.write_bytes(header + first + first)
    with pytest.raises(ValueError, match="checksum"):
        data.load(day, output)
    manifest = output / "blind.json"
    audit = json.loads(manifest.read_text(encoding="utf-8"))
    audit["panels"][day]["csv_sha256"] = data.digest(path)
    manifest.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        data.load(day, output)
    with pytest.raises(ValueError, match="Unknown"):
        data.load(data.PREVIOUS[0], output)
