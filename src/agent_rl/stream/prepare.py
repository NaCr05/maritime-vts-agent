"""Causal 80-minute replays from the pinned, UTC-partitioned AIS files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..hierarchical.data import DATA
from ..hierarchical.prepare import cleaned

DATES = {
    "january": ("2026-01-14", "2026-01-15", "2026-01-16"),
    "june": ("2026-06-17", "2026-06-18", "2026-06-19"),
}
WINDOW = 72 * 60
BIN = 10
LENGTH = 80


def _region(lat, lon, january):
    if (25 <= lat <= 46 and -83 <= lon <= -65) or (25 <= lat <= 31 and -98 <= lon <= -83):
        return "east_gulf"
    if january and 32 <= lat <= 49 and -125 <= lon <= -116:
        return "pacific"
    return None


def _minutes(frame, start):
    """Resolve conflicts before taking the final valid report of each UTC minute."""
    stamps = pd.to_datetime(frame.base_date_time, utc=True)
    good = (frame.mmsi.between(200000000, 799999999) & (frame.mmsi % 1 == 0)
            & frame.sog.between(0, 102.2) & frame.latitude.between(-90, 90)
            & frame.longitude.between(-180, 180)
            & (stamps >= start) & (stamps < start + pd.Timedelta(minutes=WINDOW)))
    # Sort row indices once. For millions of rows per day the two adjacent
    # comparisons below avoid building two large hash tables of compound keys.
    valid = np.flatnonzero(good.to_numpy(dtype=bool, na_value=False))
    if not len(valid):
        return
    ids = frame.mmsi.to_numpy()
    stamp = stamps.array.asi8
    order = valid[np.lexsort((stamp[valid], ids[valid]))]
    vessels, times = ids[order], stamp[order]
    duplicate = (vessels[1:] == vessels[:-1]) & (times[1:] == times[:-1])
    # Remove both sides, including all members of a run longer than two.
    order = order[~(np.r_[duplicate, False] | np.r_[False, duplicate])]
    if not len(order):
        return
    vessels = ids[order]
    minutes = ((stamps.array[order] - start) // pd.Timedelta(minutes=1)).astype("int16")
    last = np.r_[(vessels[1:] != vessels[:-1]) | (minutes[1:] != minutes[:-1]), True]
    order, minutes = order[last], minutes[last]
    vessels = ids[order]
    boundaries = np.r_[0, np.flatnonzero(vessels[1:] != vessels[:-1]) + 1, len(order)]
    speeds = frame.sog.to_numpy()
    lat, lon = frame.latitude.to_numpy(), frame.longitude.to_numpy()
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        ix = order[left:right]
        yield (int(vessels[left]), minutes[left:right], speeds[ix].astype(float), lat[ix], lon[ix])


def _assemble(frames, start):
    # Input chunks run in order and end on bin boundaries. Keep only a short
    # trace per selected vessel so an episode may straddle midnight.
    start = pd.to_datetime(start, utc=True)
    seen, records = set(), {}
    for frame in frames:
        for vessel, times, speeds, lat, lon in _minutes(frame, start):
            if vessel not in seen:
                bins = times // BIN
                counts = np.bincount(bins)
                moving = np.bincount(bins[speeds >= 2], minlength=len(counts))
                eligible = np.flatnonzero((counts >= 4) & (moving > 0))
                if not len(eligible) or eligible[0] > (WINDOW - LENGTH) // BIN:
                    continue
                # Freeze eligibility and geography even if all later reports
                # disappear or a later warm-up would land in another region.
                seen.add(vessel)
                first = int(eligible[0])
                last = bins.searchsorted(first, side="right") - 1
                region = _region(lat[last], lon[last], start.month == 1)
                if region:
                    records[vessel] = region, first, np.full(LENGTH, -1, dtype=np.int16)
            if vessel in records:
                _, first, trace = records[vessel]
                offset = times - first * BIN
                keep = (offset >= 0) & (offset < LENGTH)
                trace[offset[keep]] = np.rint(speeds[keep] * 10)
        del frame
    for vessel in sorted(records):
        region, first, trace = records[vessel]
        yield vessel, region, first, tuple(trace.tolist())


def streams(frame, start):
    """Replay a single 72-hour frame, using UTC midnight as the window origin."""
    yield from _assemble((frame,), start)


def extract(folder: Path, season: str):
    """Read and verify one daily Parquet at a time. Raw IDs are for splitting only."""
    dates = DATES[season]
    source = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["cleaned"]
    folder.mkdir(parents=True, exist_ok=True)
    frames = (cleaned(folder, source, (date,)) for date in dates)
    yield from _assemble(frames, dates[0])
