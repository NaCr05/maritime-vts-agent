"""Synthetic UTC panel construction and split integrity checks."""
import csv
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.agent_rl.concurrent import data

START = 200000000
DAY = data.TRAIN[0]
PREFIX = "3.3...3..3"


def _warm(vessel=START, minute=60, day=DAY):
    midnight = pd.Timestamp(day, tz="UTC")
    return [dict(mmsi=vessel, base_date_time=midnight + pd.Timedelta(minutes=minute + i),
                 latitude=35, longitude=-75, sog=3.0) for i in (0, 2, 6, 9)]


def test_utc_arrivals_and_warmup_location_ignore_future_reports():
    first = _warm()
    first[-1]["longitude"] = -122
    rows = first + _warm(START + 1, 1360) + _warm(START + 2, 1370)
    assert list(data.daily(pd.DataFrame(rows[::-1]), DAY)) == [
        (START, "N32W124", 7, PREFIX + "." * 70),
        (START + 1, "N32W076", 137, PREFIX + "." * 70)]
    # A later block with a different position can affect only its minute observations.
    altered = list(data.daily(pd.DataFrame(rows + _warm(minute=130)), DAY))
    assert altered[0] == (START, "N32W124", 7, PREFIX + "." * 60 + PREFIX)


def test_reject_first_hour_outside_region_and_bad_warmups():
    early = _warm(minute=50) + _warm()
    outside = _warm(START + 1)
    outside[-1]["longitude"] = 0
    stationary = _warm(START + 2)
    for row in stationary:
        row["sog"] = 1.9
    rows = early + outside + _warm(START + 1, 70) + stationary + _warm(START + 3)[:3]
    assert not list(data.daily(pd.DataFrame(rows), DAY))


def test_rank_before_chronological_order_and_pairing(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "MIN_CASES", 2)
    monkeypatch.setitem(data.LIMITS, DAY, 3)
    vessels = list(range(START, START + 10))
    rank = lambda v: sha256(f"concurrent-v1:{DAY}:{v}".encode()).digest()
    chosen = sorted(vessels[2:], key=rank)[:3]
    times = {v: 7 if v in chosen[1:] else 12 for v in vessels}
    first = [(v, "N32W076", times[v], PREFIX + "." * 70) for v in vessels]
    changed = [(v, zone, t, PREFIX + "4" * 70) for v, zone, t, _ in first[::-1]]
    for i, records in enumerate((first, changed)):
        folder = tmp_path / str(i)
        folder.mkdir()
        selected, stats = data.panel(records, DAY, {START}, {START + 1}, folder)
        assert selected == set(chosen)
        assert stats["available"] == 8 and stats["selected"] == 3
        assert stats["excluded_development"] == stats["excluded_previous_days"] == 1
        with (folder / f"{DAY}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["case_id"] for r in rows] == ["c202601140002", "c202601140003", "c202601140001"]
        assert [r["arrival"] for r in rows] == ["7", "7", "12"]
    with pytest.raises(ValueError, match="Too few"):
        data.panel(first[:1], DAY, set(), set(), tmp_path)


def _source(monkeypatch):
    opened = []

    def synthetic(scratch, source, days):
        day, = days
        assert source["files"][f"ais-{day}.parquet"] == data.SHA[day]
        opened.append(day)
        return pd.DataFrame([r for i in range(20) for r in _warm(START + i, 60 + 10 * i, day)])

    monkeypatch.setattr(data, "cleaned", synthetic)
    monkeypatch.setattr(data, "MIN_CASES", 2)
    monkeypatch.setattr(data, "LIMITS", dict.fromkeys(data.LIMITS, 2))
    return opened


def test_freeze_before_blind_read_and_disjoint_stages(monkeypatch, tmp_path):
    opened = _source(monkeypatch)
    scratch, output = tmp_path / "raw", tmp_path / "cases"
    data.prepare(scratch, output, "dev")
    assert opened == list(data.DEV)
    lock = tmp_path / "lock.json"
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    lock.write_text('{"dev_sha256": "wrong"}', encoding="utf-8")
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, output, "blind")
    stamp = data.digest(output / "dev.json")
    lock.write_text(json.dumps({"dev_sha256": stamp}), encoding="utf-8")
    ids = scratch / data.EXCLUSIONS
    expected = ids.read_bytes()
    ids.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="exclusions"):
        data.prepare(scratch, output, "blind")
    ids.write_bytes(expected)
    assert opened == list(data.DEV)
    data.prepare(scratch, output, "blind")
    assert opened == [*data.DEV, *data.DAYS]
    blind = json.loads((output / "blind.json").read_text(encoding="utf-8"))
    assert blind["dev_sha256"] == stamp and blind["distinct_panel_ids"] == 8
    assert not (output / data.EXCLUSIONS).exists()
    assert len(set(json.loads(expected))) == 6
    for i, day in enumerate(data.DAYS):
        info = blind["panels"][day]
        assert info["excluded_development"] == 6
        assert info["excluded_previous_days"] == 2 * i
        assert info["available"] == 14 - 2 * i
    records = [r for day in opened for r in data.load(day, output)]
    # The synthetic identity is recoverable from arrival only in this fixture.
    assert len({r.arrival for r in records}) == len({r.case_id for r in records}) == 14
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


def test_normalized_hash_and_reject_tampered_or_repeated_panel(monkeypatch, tmp_path):
    opened = _source(monkeypatch)
    scratch, output = tmp_path / "raw", tmp_path / "cases"
    data.prepare(scratch, output, "dev")
    path = output / f"{DAY}.csv"
    old = path.read_bytes()
    path.write_bytes(old.replace(b"\n", b"\r\n"))
    assert len(data.load(DAY, output)) == 2
    manifest = output / "dev.json"
    stamp = data.digest(manifest)
    (tmp_path / "lock.json").write_text(json.dumps({"dev_sha256": stamp}), encoding="utf-8")
    header, first, _ = old.splitlines(keepends=True)
    path.write_bytes(header + first + first)
    with pytest.raises(ValueError, match="checksum"):
        data.prepare(scratch, output, "blind")
    assert opened == list(data.DEV)
    # Even with a matching checksum the panel must still be well formed.
    audit = json.loads(manifest.read_text(encoding="utf-8"))
    audit["panels"][DAY]["csv_sha256"] = data.digest(path)
    manifest.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        data.load(DAY, output)
