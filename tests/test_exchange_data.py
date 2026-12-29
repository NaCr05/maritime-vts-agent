"""Offline integrity and separation checks. No network or private identifiers needed."""
from base64 import b64encode
from hashlib import md5
import json

import pytest

from src.agent_rl.exchange import data, source


def rows(n, start=200000000):
    return [(start + i, "N20W156", 7 + i % 5, "2" * 80, "hawaii") for i in range(n)]


def test_checked_range_rejects_changed_file_content_and_offset(monkeypatch):
    day = data.TRAIN[0]
    tag, length, checksum = source.PINS[day]
    monkeypatch.setattr(source, "BLOCK", 4)
    chunk = b"noaa"
    headers = {"ETag": f'"{tag}"', "Content-Range": f"bytes 4-7/{length}",
               "Content-MD5": b64encode(md5(chunk).digest()).decode(),
               "x-ms-blob-content-md5": checksum}
    source.validate(day, 1, chunk, headers)
    for key in headers:
        with pytest.raises(ValueError):
            source.validate(day, 1, chunk, {**headers, key: "changed"})
    for i, payload in ((1, b"noab"), (0, chunk), (1, chunk[:-1])):
        with pytest.raises(ValueError):
            source.validate(day, i, payload, headers)


def test_resumable_cache_does_not_accept_corrupt_range(tmp_path, monkeypatch):
    day = data.TRAIN[0]
    tag, length, checksum = source.PINS[day]
    monkeypatch.setattr(source, "BLOCK", 4)
    monkeypatch.setattr(source, "COUNT", 1)
    cache = tmp_path / "blocks"
    cache.mkdir()
    path = cache / f"{day}.000"
    path.write_bytes(b"noaa")
    meta = (f'ETag: "{tag}"\nContent-Range: bytes 0-3/{length}\n'
            f'x-ms-blob-content-md5: {checksum}\n'
            f'Content-MD5: {b64encode(md5(path.read_bytes()).digest()).decode()}\n\n')
    (cache / f"{day}.000.headers").write_bytes(meta.encode())
    assert source.prefix(tmp_path, day) == b"noaa"
    path.write_bytes(b"noab")
    with pytest.raises(ValueError):
        source.prefix(tmp_path, day)


def test_excludes_both_prior_and_new_identities_before_anonymization(tmp_path):
    raw = rows(253)
    old, earlier = {raw[0][0]}, {raw[1][0], raw[2][0]}
    day = data.DAYS[0]
    chosen, meta = data.panel(raw, day, old, earlier, tmp_path)
    assert len(chosen) == 250 and not chosen & (old | earlier)
    assert meta["excluded_previous_days"] == 2 and meta["excluded_development"] == 1
    assert meta["regions"] == {"hawaii": 250}
    text = (tmp_path / f"{day}.csv").read_text()
    assert all(str(i) not in text for i in chosen)
    with pytest.raises(ValueError, match="Duplicate"):
        data.panel(raw + raw[:1], day, old, earlier, tmp_path)
    with pytest.raises(ValueError, match="Too few"):
        data.panel(raw[:102], day, old, earlier, tmp_path)


def test_blind_requires_intact_development_and_lock(tmp_path):
    published, scratch = tmp_path / "public/cases", tmp_path / "scratch"
    published.mkdir(parents=True)
    data._write(published / "dev.json", {})
    data._write(published.parent / "lock.json", {"dev_sha256": "other"})
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, published, "blind")
    assert not (published / "blind.json").exists()
    with pytest.raises(ValueError, match="outside"):
        data.prepare(published / "raw", published, "blind")


def test_round_trip_detects_tampering(tmp_path):
    day = data.VALID[0]
    _, meta = data.panel(rows(250), day, set(), set(), tmp_path)
    panels = {d: {"selected": 250} for d in data.DEV}
    panels[day] = dict(**meta, source=source.PINS[day])
    (tmp_path / "dev.json").write_text(json.dumps(dict(panels=panels, distinct_panel_ids=250 * len(panels))))
    loaded = data.load(day, tmp_path)
    assert len(loaded) == 250 and loaded[-1].arrival == 11
    path = tmp_path / f"{day}.csv"
    path.write_bytes(path.read_bytes().replace(b"N20", b"N24"))
    with pytest.raises(ValueError, match="checksum"):
        data.load(day, tmp_path)


def test_extension_rule_only_retries_coverage_errors(tmp_path, monkeypatch):
    from src.agent_rl.exchange import ingest

    day = data.TRAIN[0]
    calls = []
    def fetch(scratch, d, count):
        calls.append((d, count))
        return bytes(count)

    def extract(raw, d):
        if len(raw) == source.COUNT:
            raise ingest.CoverageError("Missing buffer")
        return [], {"stop": 180}

    monkeypatch.setattr(source, "prefix", fetch)
    monkeypatch.setattr(ingest, "candidates", extract)
    _, meta = data._candidates(tmp_path, day)
    assert calls == [(day, 14), (day, 18)] and meta["source_bytes"] == 18
    calls.clear()
    def broken(raw, d):
        raise ValueError("Corrupt")
    monkeypatch.setattr(ingest, "candidates", broken)
    with pytest.raises(ValueError, match="Corrupt"):
        data._candidates(tmp_path, day)
    assert calls == [(day, 14)]
