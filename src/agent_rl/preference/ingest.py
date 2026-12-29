"""Causal, staggered admissions from UTC-day Parquet files."""
from hashlib import sha256

import numpy as np
import pandas as pd

from ..exchange.ingest import REGIONS
from ..stream.data import encode
from ..stream.prepare import BIN, LENGTH, _minutes

COLUMNS = ("mmsi", "base_date_time", "sog", "latitude", "longitude")
FIRST, LAST_SCREEN = 6, 123
LAST = (24 * 60 - LENGTH) // BIN


def _start(day, vessel):
    """Assign the first screening tick independently of the sampling rank."""
    key = sha256(f"preference-start-v1:{day}:{vessel}".encode()).digest()
    return FIRST + int.from_bytes(key[:4], "big") % (LAST_SCREEN - FIRST + 1)


def _window(day, vessel, minutes, speeds, lat, lon):
    first = _start(day, vessel)
    # Consider only eligible warm-up bins with a full 80-minute UTC horizon.
    # No report after the chosen warm-up is required, even for moving vessels.
    bins = minutes // BIN
    counts = np.bincount(bins)
    moving = np.bincount(bins[speeds >= 2], minlength=len(counts))
    eligible = np.flatnonzero((counts[first:LAST + 1] >= 4) & (moving[first:LAST + 1] > 0))
    if not len(eligible):
        return None
    tick = first + int(eligible[0])
    last = bins.searchsorted(tick, side="right") - 1
    y, x = lat[last], lon[last]
    # Do not revisit a rejected location after observing later movement.
    for region, (south, north, west, east) in REGIONS.items():
        if south <= y <= north and west <= x <= east:
            zone = f"N{int(y // 4) * 4:02}W{-int(x // 4) * 4:03}"
            start = tick * BIN
            lo, hi = minutes.searchsorted([start, start + LENGTH])
            trace = np.full(LENGTH, -1, dtype=np.int16)
            trace[minutes[lo:hi] - start] = np.rint(speeds[lo:hi] * 10)
            return vessel, zone, tick + 1, "".join(map(encode, trace.tolist())), region
    return None


def candidates(frame, day):
    """Yield one eligible record per vessel using the common UTC minute rules."""
    origin = pd.Timestamp(day, tz="UTC")
    for row in _minutes(frame, origin):
        record = _window(day, *row)
        if record is not None:
            yield record


def _frames(parquet):
    """Bound memory while keeping duplicate timestamps and entire ships together."""
    col = parquet.schema_arrow.get_field_index("mmsi")
    groups = [parquet.metadata.row_group(i).column(col).statistics for i in range(parquet.num_row_groups)]
    # The pinned files have ordered MMSI ranges. If statistics are missing or
    # ranges overlap beyond a boundary key, sort the complete day in _minutes.
    if (any(s is None or not s.has_min_max for s in groups)
            or any(a.max > b.min for a, b in zip(groups, groups[1:]))):
        yield parquet.read(columns=list(COLUMNS), use_threads=False).to_pandas(use_threads=False)
        return
    carry = None
    for i, group in enumerate(groups):
        block = parquet.read_row_group(i, columns=list(COLUMNS), use_threads=False)
        frame = block.to_pandas(use_threads=False)
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
            carry = None
        if i + 1 < len(groups) and group.max == groups[i + 1].min:
            last = frame.mmsi == group.max
            carry = frame.loc[last].copy()
            frame = frame.loc[~last]
        if not frame.empty:
            yield frame


def read(path, day):
    """Read only the five raw AIS fields, single-threaded and one day at a time."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        return [r for frame in _frames(parquet) for r in candidates(frame, day)]
