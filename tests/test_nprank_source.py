"""Verify the independent NOAA release pins and offline range cache."""
from base64 import b64encode
from email.message import Message
from hashlib import md5
from io import BytesIO

import pytest

from src.agent_rl.exchange import source as earlier
from src.agent_rl.nprank import source


def _metadata(day, index, data):
    tag, length, checksum = source.PINS[day]
    start = index * len(data)
    h = Message()
    h["Content-Length"] = str(len(data))
    h["Content-Range"] = f"bytes {start}-{start + len(data) - 1}/{length}"
    h["ETag"] = f'"{tag}"'
    h["x-ms-blob-content-md5"] = checksum
    h["Content-MD5"] = b64encode(md5(data).digest()).decode()
    return h


def test_new_dates_and_whole_object_pins():
    assert len(source.DAYS) == 6 and source.DAYS == tuple(sorted(source.DAYS))
    assert {d[:7] for d in source.DAYS} == {"2026-07", "2026-08", "2026-09"}
    assert set(source.DAYS).isdisjoint(earlier.PINS.keys() | earlier.REJECTED.keys())
    assert all(n > source.BLOCK * max(source.COUNTS) for _, n, _ in source.PINS.values())


def test_range_headers_and_payload(monkeypatch):
    monkeypatch.setattr(source, "BLOCK", 4)
    day = source.DAYS[1]
    body = b"test"
    h = dict(_metadata(day, 1, body).items())
    source.validate(day, 1, body, h)
    for field in h:
        with pytest.raises(ValueError):
            source.validate(day, 1, body, {**h, field: "corrupt"})
    for i, value in [(1, body[:-1]), (1, b"TEST"), (0, body), (-1, body), (58, body)]:
        with pytest.raises(ValueError):
            source.validate(day, i, value, h)


def test_prefix_checks_every_cached_block_and_only_fetches_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "BLOCK", 4)
    day = source.DAYS[0]
    calls = []

    def fetch(request, timeout):
        i = len(calls)
        calls.append(i)
        assert request.get_header("Range") == f"bytes={4*i}-{4*i+3}"
        assert request.get_header("If-match") == f'"{source.PINS[day][0]}"'
        raw = bytes([i]) * 4
        response = BytesIO(raw)
        response.status = 206
        response.headers = _metadata(day, i, raw)
        return response

    monkeypatch.setattr(source, "urlopen", fetch)
    first = source.prefix(tmp_path, day)
    assert len(calls) == 14 and first == b"".join(bytes([i])*4 for i in range(14))
    assert source.prefix(tmp_path, day, 18).startswith(first) and len(calls) == 18
    cache = tmp_path / "blocks"
    metadata = cache / f"{day}.013.headers"
    original = metadata.read_bytes()
    metadata.write_bytes(b"HTTP/1.1 206 Partial Content\r\n" + original)
    assert source.prefix(tmp_path, day) == first and len(calls) == 18
    metadata.write_bytes(b"HTTP/1.1 200 OK\r\n" + original)
    with pytest.raises(ValueError):
        source.prefix(tmp_path, day)
    metadata.write_bytes(original)
    payload = cache / f"{day}.013"
    payload.write_bytes(b"FAIL")
    with pytest.raises(ValueError):
        source.prefix(tmp_path, day)
    payload.unlink()
    with pytest.raises(ValueError):
        source.prefix(tmp_path, day)


def test_unsupported_ranges_do_not_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "urlopen", lambda *_a, **_kw: pytest.fail("unexpected request"))
    for day, count in [("2026-07-05", 14), (source.DAYS[0], 15), (source.DAYS[1], 14.)]:
        with pytest.raises(ValueError):
            source.prefix(tmp_path, day, count)


def test_cache_only_never_fetches_half_written_ranges(tmp_path, monkeypatch):
    day = source.DAYS[-1]
    monkeypatch.setattr(source, "urlopen", lambda *_a, **_kw: pytest.fail("unexpected request"))
    with pytest.raises(FileNotFoundError):
        source.prefix(tmp_path, day, cache_only=True)
    cache = tmp_path / "blocks"
    assert not cache.exists()
    cache.mkdir()
    (cache / f"{day}.000.headers").write_bytes(b"pending")
    (cache / f"{day}.000.tmp").write_bytes(b"partial")
    with pytest.raises(FileNotFoundError):
        source.prefix(tmp_path, day, cache_only=True)
