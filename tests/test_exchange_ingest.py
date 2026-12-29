"""Synthetic CSV prefixes, UTC coverage and causal candidate selection."""
import json
import struct

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.agent_rl.exchange import ingest
from src.agent_rl.stream.data import Case

DAY = "2025-07-12"
MMSI = 300000001


def _row(minute, vessel=MMSI, second=0, speed=4., lat=30., lon=-92.):
    return dict(mmsi=vessel, base_date_time=pd.Timestamp(DAY) + pd.Timedelta(minutes=minute, seconds=second),
                latitude=lat, longitude=lon, sog=speed)


def _compress(text):
    return pa.compress(text.encode(), codec="zstd", asbytes=True)


def _padded(text, size):
    # Zstd skippable frames align the synthetic stream to a block boundary.
    frame = _compress(text)
    gap = size - len(frame) - 8
    return frame + struct.pack("<II", 0x184D2A50, gap) + bytes(gap)


@pytest.mark.parametrize("count", [14, 18, 22, 26])
def test_complete_lines_only_and_buffer_check(monkeypatch, count):
    # Use two small concatenated Zstd frames in place of the two byte ranges.
    first = pd.DataFrame([_row(t) for t in range(ingest.FIRST, ingest.END)])
    block = 256
    monkeypatch.setattr(ingest, "BLOCK", block)
    early = _padded(first.to_csv(index=False), (count - 3) * block)
    raw = early + _padded(f"{MMSI},{DAY} 04:00:00,30,-92,4\ntruncated,row", 3 * block)
    monkeypatch.setattr(ingest, "MIN_VESSELS", 1)
    records, report = ingest.candidates(raw, DAY)
    assert records == [(MMSI, "N28W092", ingest._start(MMSI) // 10 + 1, "3" * 80, "gulf")]
    assert report["check_rows"] == len(first) and report["rows"] == len(first) + 1
    assert report["minute_vessels"] == report["check_minute_vessels"] == [1] * len(first)
    assert report["late_rate"] == report["changed_rate"] == 0
    json.dumps(report, allow_nan=False)
    for bad in (raw[:-1], raw[:-block], raw + bytes(block)):
        with pytest.raises(ValueError, match="size") as exc:
            ingest.candidates(bad, DAY)
        assert not isinstance(exc.value, ingest.CoverageError)
    with pytest.raises(ingest.CoverageError, match="coverage"):
        ingest.candidates(raw, "2025-07-13")
    report["check_minute_vessels"][-1] = 0
    with pytest.raises(ingest.CoverageError, match="buffer"):
        ingest._validate(report)


def test_truncated_stream_and_corrupt_frame_are_distinct():
    encoded = _compress("x" * 200000)
    prefix = b"".join(ingest._chunks(encoded[:-1]))
    assert len(prefix) < 200000 and prefix == b"x" * len(prefix)
    with pytest.raises(OSError):
        list(ingest._chunks(b"not a Zstd frame" * 12))


def test_late_arrivals_and_timestamp_conflicts_affect_coverage(monkeypatch):
    monkeypatch.setattr(ingest, "MIN_VESSELS", 1)
    early = [_row(t, vessel) for t in range(ingest.FIRST, ingest.END)
             for vessel in (MMSI, MMSI + 1)]
    extra = [_row(t, MMSI + 2) for t in range(100, 110)]
    # Duplicate at the same timestamp removes both copies for one vessel.
    # A report at 03:00 lies in the buffer, outside the late-rate denominator.
    extra.extend([_row(112, speed=7.), _row(180, MMSI + 2)])
    _, report = ingest._extract(pd.DataFrame(early + extra), DAY, len(early))
    assert report["added_minutes"] == 10 and report["removed_minutes"] == 1
    assert report["late_rows"] == 11 and report["late_rate"] == pytest.approx(11 / 251)
    assert report["changed_rate"] == pytest.approx(11 / 249)
    with pytest.raises(ingest.CoverageError, match="Unstable"):
        ingest._validate(report)


def test_staggered_search_starts_before_last_allowed_admission():
    assert {ingest._start(v) for v in range(MMSI, MMSI + 100)} == {60, 70, 80}
    vessel = next(m for m in range(MMSI, MMSI + 100) if ingest._start(m) == 80)
    records = [_row(t, vessel) for t in range(60, 70)] + [_row(t, vessel) for t in range(90, 94)]
    windows, _ = ingest._extract(pd.DataFrame(records), DAY, len(records))
    assert windows == [(vessel, "N28W092", 10, "3333" + "." * 76, "gulf")]


def test_first_moving_warmup_uses_final_valid_report_and_freezes_geography():
    vessel = next(m for m in range(MMSI, MMSI + 100) if ingest._start(m) == 70)
    rows = [_row(t, vessel) for t in range(60, 70)]  # before the hashed start
    rows.extend(_row(t, vessel, speed=1.) for t in range(70, 80))
    rows.extend(_row(t, vessel) for t in range(80, 84))
    rows.extend([_row(83, vessel, second=30, speed=2., lat=60., lon=-150.),
                 _row(83, vessel, second=40, speed=102.3), _row(83, vessel, second=50, lat=91.)])
    records, _ = ingest._extract(pd.DataFrame(rows), DAY, len(rows))
    assert records == [(vessel, "N60W152", 9, "3332" + "." * 76, "alaska")]
    Case("synthetic", records[0][3])
    future = [_row(t, vessel, speed=10.) for t in range(90, 161)]
    updated, _ = ingest._extract(pd.DataFrame(rows + future), DAY, len(rows))
    assert updated == [(vessel, "N60W152", 9, "3332" + "." * 6 + "4" * 70, "alaska")]
    rows[-3]["latitude"] = 0.
    outside, _ = ingest._extract(pd.DataFrame(rows + future), DAY, len(rows))
    assert not outside


@pytest.mark.parametrize("lat,lon,region", [(38., -75., "east"), (29., -90., "gulf"),
                                          (24., -80., "east"), (24., -85., "gulf"),
                                          (50., -128., "pacific"), (42., -81., "great_lakes"),
                                          (59., -152., "alaska"), (20., -156., "hawaii"),
                                          (18., -66., "caribbean"), (36., -90., "inland")])
def test_geography_and_latest_admission(lat, lon, region):
    t = np.arange(100, 110)
    values = np.full(10, 2.)
    record = ingest._window(MMSI, t, values, np.full(10, lat), np.full(10, lon))
    assert record[2] == 11 and record[-1] == region
    assert ingest._window(MMSI, t + 10, values, values, values) is None
