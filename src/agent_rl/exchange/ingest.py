"""Audit two NOAA Zstd prefixes before extracting warm-up-selected AIS windows."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from ..stream.data import encode
from ..stream.prepare import BIN, LENGTH, _minutes
from .source import BLOCK, COUNTS

FIRST, LAST = 60, 100
STARTS = (60, 70, 80)
STOP = LAST + LENGTH
BUFFER = 30
END = STOP + BUFFER
MIN_VESSELS = 500
MAX_LATE = .02

# Cross-border service areas, not jurisdictional boundaries. Prioritize the lakes.
# Only the last warm-up position is used for both stratum and service cell.
REGIONS = {
    "great_lakes": (41, 49, -93, -76),
    "east": (24, 46, -83, -65),
    "gulf": (24, 31, -98, -83),
    "pacific": (32, 50, -128, -116),
    "alaska": (50, 73, -180, -129),
    "hawaii": (18, 23, -161, -154),
    "caribbean": (16, 21, -70, -63),
    "inland": (31, 49, -116, -83),
}


class CoverageError(ValueError):
    """A longer approved prefix is needed to audit the same UTC window."""


def _chunks(raw):
    """Keep complete reads. A range normally ends inside a Zstd frame."""
    with pa.CompressedInputStream(pa.BufferReader(raw), "zstd") as stream:
        try:
            while block := stream.read(8192):
                yield block
        except OSError as exc:
            if "Truncated compressed stream" not in str(exc):
                raise


def _read(raw):
    if len(raw) % BLOCK or len(raw) // BLOCK not in COUNTS:
        raise ValueError("Incorrect NOAA prefix size")
    # Count complete records at the first cutoff, then parse only once. NOAA
    # stores one row per line. Fail closed if the CSV parser disagrees.
    cutoff = len(raw) - 3 * BLOCK
    earlier = sum(chunk.count(b"\n") for chunk in _chunks(memoryview(raw)[:cutoff])) - 1
    content = bytearray()
    for chunk in _chunks(raw):
        content.extend(chunk)
    del content[content.rfind(b"\n") + 1:]
    n = content.count(b"\n") - 1
    if not 0 < earlier < n:
        raise ValueError("Missing records in a NOAA prefix")
    columns = dict(mmsi=pa.float64(), base_date_time=pa.timestamp("s"),
                   longitude=pa.float64(), latitude=pa.float64(), sog=pa.float64())
    table = csv.read_csv(pa.BufferReader(content), read_options=csv.ReadOptions(use_threads=False),
                         convert_options=csv.ConvertOptions(include_columns=list(columns), column_types=columns))
    if table.num_rows != n:
        raise ValueError("Expected one complete NOAA record per line")
    return table.to_pandas(use_threads=False), earlier


def _start(vessel):
    """Independent of the day, sample rank, vessel history and outcomes."""
    key = sha256(f"exchange-start-v1:{vessel}".encode()).digest()
    return STARTS[int.from_bytes(key[:4], "big") % len(STARTS)]


def _window(vessel, minutes, speeds, lat, lon):
    for start in range(_start(vessel), LAST + 1, BIN):
        left, right = minutes.searchsorted([start, start + BIN])
        if right - left < 4 or not np.any(speeds[left:right] >= 2):
            continue
        # The first eligible warm-up fixes the location even if it falls
        # outside the study area. Never search again using a future position.
        y, x = lat[right - 1], lon[right - 1]
        for region, (south, north, west, east) in REGIONS.items():
            if south <= y <= north and west <= x <= east:
                zone = f"N{int(y // 4) * 4:02}W{-int(x // 4) * 4:03}"
                trace = np.full(LENGTH, -1, dtype=np.int16)
                ix = slice(left, minutes.searchsorted(start + LENGTH))
                trace[minutes[ix] - start] = np.rint(speeds[ix] * 10)
                return vessel, zone, start // BIN + 1, "".join(map(encode, trace.tolist())), region
        return None
    return None


def _extract(frame, day, earlier):
    origin = pd.Timestamp(day, tz="UTC")
    minute = (frame.base_date_time.to_numpy() - origin.to_datetime64()) // np.timedelta64(1, "m")
    positions = np.flatnonzero((minute >= FIRST) & (minute < END))
    split = positions.searchsorted(earlier)
    selected = frame.iloc[positions]
    raw = np.bincount(minute[positions], minlength=END)
    check_raw = np.bincount(minute[positions[:split]], minlength=END)

    # Use the same conflict removal and final valid report per UTC minute
    # independently at both cutoffs. New duplicates can also erase a report.
    check, final, common = np.zeros((3, END), dtype=np.int64)
    masks = {}
    for vessel, times, *_ in _minutes(selected.iloc[:split], origin):
        check[times] += 1
        mask = masks[vessel] = np.zeros(END, dtype=bool)
        mask[times] = True
    records = []
    for vessel, times, speeds, lat, lon in _minutes(selected, origin):
        final[times] += 1
        if vessel in masks:
            common[times[masks[vessel][times]]] += 1
        record = _window(vessel, times, speeds, lat, lon)
        if record is not None:
            records.append(record)

    period = slice(FIRST, STOP)
    reports = int(raw[period].sum())
    observed = int(final[period].sum())
    late = int((raw - check_raw)[period].sum())
    added = int((final - common)[period].sum())
    removed = int((check - common)[period].sum())
    audit = dict(first=FIRST, stop=STOP, buffer=BUFFER, rows=len(frame), check_rows=earlier,
                 minute_rows=raw[FIRST:].tolist(), check_minute_rows=check_raw[FIRST:].tolist(),
                 minute_vessels=final[FIRST:].tolist(), check_minute_vessels=check[FIRST:].tolist(),
                 late_rows=late, late_rate=late / max(1, reports),
                 added_minutes=added, removed_minutes=removed,
                 changed_rate=(added + removed) / max(1, observed))
    return records, audit


def _validate(audit):
    for field in ("minute_vessels", "check_minute_vessels"):
        counts = audit[field]
        if min(counts) < max(MIN_VESSELS, .4 * np.median(counts)):
            raise CoverageError("Incomplete NOAA minute coverage or buffer")
    if max(audit["late_rate"], audit["changed_rate"]) > MAX_LATE:
        raise CoverageError("Unstable NOAA prefix coverage")


def candidates(raw: bytes, day: str) -> tuple[list[tuple[int, str, int, str, str]], dict]:
    """Return eligible vessels and a public coverage audit, without sampling."""
    frame, earlier = _read(raw)
    records, audit = _extract(frame, day, earlier)
    _validate(audit)
    return records, audit
