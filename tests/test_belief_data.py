"""Synthetic, network-free tests for same-source two-mode AIS ingestion."""
from copy import deepcopy
import sys
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from src.agent_rl.belief import data as d


DEV, TEST = "2026-01-01", "2026-02-01"


def samples(day, vessel):
    return pd.DataFrame(dict(mmsi=vessel, sog=3., longitude=-74., latitude=35.,
                             base_date_time=pd.date_range(day, periods=1440, freq="min", tz="UTC")))


@pytest.fixture
def study(tmp_path, monkeypatch):
    scratch, public = tmp_path / "raw", tmp_path / "study" / "cases"
    scratch.mkdir()
    hashes = {}
    for i, day in enumerate((DEV, TEST)):
        path = scratch / f"ais-{day}.parquet"
        frame = pd.concat([samples(day, 201234567), samples(day, 301234567+i)], ignore_index=True)
        frame.to_parquet(path, engine="pyarrow", row_group_size=1000, index=False)
        hashes[day] = d.raw_digest(path)
    monkeypatch.setattr(d, "SHA", hashes)
    monkeypatch.setattr(d, "DEV", (DEV,))
    monkeypatch.setattr(d, "DAYS", (TEST,))
    calls = []
    monkeypatch.setitem(sys.modules, "src.agent_rl.belief.benchmark", SimpleNamespace(read_lock=calls.append))
    return scratch, public, calls


def test_full_day_joint_roster_and_blind_gate(study):
    scratch, public, calls = study
    initial = d.prepare(scratch, public, "dev", cache_only=True)
    p = initial["panels"][DEV]
    assert p["coverage"]["vessel_minutes"] == p["coverage"]["rows"] == 2880
    assert p["coverage"]["hourly_min"] == [2]*24
    assert p["day"]["scored"] == p["rush"]["scored"] == p["new_overlap"] == initial["distinct_ids"] == 2
    assert all(7 <= r.arrival <= 11 for r in d.load(DEV, "rush", public))
    lock = public.parent / "lock.json"
    lock.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="lock digest"):
        d.prepare(scratch, public, "blind", cache_only=True, lock_sha256="0"*64)
    assert not calls and not (public / "blind.json").exists()
    audit = d.prepare(scratch, public, "blind", cache_only=True, lock_sha256=d.digest(lock))
    assert calls == [public.parent] and audit["excluded_ids"] == 2 and audit["distinct_ids"] == 3
    assert audit == d.manifest(directory=public)
    for mode in d.MODES:
        rows = d.load(TEST, mode, public)
        assert len(rows) == 2 and sum(r.scored for r in rows) == 1
        assert all(len(r.minutes) == 80 for r in rows)
    assert not any("201234567" in f.read_text(encoding="utf-8") for f in public.rglob("*") if f.is_file())
    with pytest.raises(FileExistsError):
        d.prepare(scratch, public, "dev", cache_only=True)
    lock.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="lock"):
        d.load(TEST, "day", public)


def test_union_only_applied_after_both_modes(study):
    _, folder, _ = study
    for mode in d.MODES:
        (folder / mode).mkdir(parents=True)
    counts = d._coverage(np.ones(1440, int), 1440)
    def rows(*ids):
        return [(v, "N32W076", 8, "2"*80, "east") for v in ids]

    seen = {1}
    p = d._admit(DEV, dict(day=rows(1, 2, 3), rush=rows(1, 3, 4)), counts, seen, folder)
    assert (p["overlap"], p["new_overlap"], p["new_ids"], p["union"]) == (2, 1, 3, 4)
    assert p["day"]["scored"] == p["rush"]["scored"] == 2
    assert seen == {1, 2, 3, 4}
    q = d._admit(TEST, dict(day=rows(4), rush=rows(2, 5)), counts, seen, folder)
    assert q["day"]["scored"] == 0 and q["rush"]["scored"] == 1
    for field in ("new_overlap", "previous", "union", "new_ids", "overlap"):
        copy = deepcopy(p)
        copy[field] += 1
        with pytest.raises(ValueError, match="roster"):
            d._check(DEV, copy, 1)


def test_utc_coverage_rejects_gaps_wrong_day_and_duplicate_conflicts():
    frame = samples(DEV, 201234567)
    with pytest.raises(ValueError, match="outside"):
        d._extract([frame], TEST)
    for bad in (frame.iloc[:-1], pd.concat([frame, frame.iloc[[90]]])):
        with pytest.raises(ValueError, match="minute coverage"):
            d._extract([bad], DEV)


def test_no_blind_read_with_bad_roster(study, monkeypatch):
    scratch, public, _ = study
    d.prepare(scratch, public, cache_only=True)
    lock = public.parent / "lock.json"
    lock.write_text("{}", encoding="utf-8")
    (scratch / d.ROSTER).write_text("[]", encoding="utf-8")
    monkeypatch.setattr(d, "_source", lambda *_: pytest.fail("premature blind read"))
    with pytest.raises(ValueError, match="identity list"):
        d.prepare(scratch, public, "blind", lock_sha256=d.digest(lock))


def test_tampering_and_unknown_inputs(study):
    scratch, public, _ = study
    d.prepare(scratch, public, cache_only=True)
    (public / "rush" / f"{DEV}.csv").write_bytes(b"not a panel")
    with pytest.raises(ValueError, match="Changed anonymous"):
        d.load(DEV, "rush", public)
    for day, mode in ((DEV, "../"), ("unknown", "day")):
        with pytest.raises(ValueError, match="Unknown"):
            d.load(day, mode, public)
    with pytest.raises(ValueError, match="private"):
        d.prepare(scratch, scratch / "cases", cache_only=True)


def test_cached_and_mirror_integrity(study, monkeypatch):
    scratch, _, _ = study
    path = scratch / f"ais-{DEV}.parquet"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        d._source(scratch, DEV, False, True)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        d._source(scratch, DEV, False, True)

    attempts = []
    def fetch(folder, name, url, expected):
        attempts.append((url, expected))
        if len(attempts) == 1:
            raise HTTPError(url, 502, "upstream", {}, None)
        return folder / name

    monkeypatch.setattr(d, "obtain", fetch)
    assert d._source(scratch, DEV, True, False) == path
    assert [v for _, v in attempts] == [d.SHA[DEV]]*2
    assert all(url.startswith("https://hf-mirror.com/") for url, _ in attempts)
    assert attempts[-1][0].endswith(f"/resolve/main/clean/us/{path.name}?download=true")
