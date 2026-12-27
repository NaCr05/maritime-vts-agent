"""Compact, location-free AIS evidence for the two long-horizon tasks.

Only the simulator may access the encoded counts. For each section they
suffice to reproduce every scan, join and backup under any failure seed.
"""
import numpy as np
import pandas as pd

from ..hybrid.horizon import WIDTH
from ..multitool.env import Case, PARTS, Question


_FIELDS = {
    "anomaly": ("alerts", "at_least_10kn", "overlap"),
    "voyage": ("gaps_30min", "same_trip_legs", "overlap"),
}
COLUMNS = ("n",) + tuple(f"{kind}_{section}_{field}" for kind, fields in _FIELDS.items()
                         for section in range(1, WIDTH + 1) for field in fields)


def _sizes(n):
    """Split each chronological third in half, matching hybrid.horizon.build."""
    thirds = [(i + 1) * n // PARTS - i * n // PARTS for i in range(PARTS)]
    return tuple(m for t in thirds for m in (t // 2, t - t // 2))


def _signals(times, speeds):
    """Vectorized defaults from speed_anomaly and voyage_segmentation."""
    stopped = speeds < 0.5
    edges = np.flatnonzero(np.diff(stopped, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2] - 1  # Both endpoints inclusive.

    # Anomaly filtering depends on run length in observations.
    keep = np.ones(len(times), dtype=bool)
    for start, end in zip(starts, ends):
        if end - start + 1 >= 3:
            keep[start:end + 1] = False
    clean = speeds[keep]
    alerts = np.zeros_like(keep)
    if len(clean) >= 5:
        std = clean.std(ddof=1)
        if std >= 1e-6:
            alerts[keep] = np.abs((clean - clean.mean()) / std) > 2.5

    # Voyage boundaries depend on elapsed stop time. The first stopped
    # point closes the incoming voyage and the last opens the outgoing one.
    boundary = times[ends] - times[starts] >= np.timedelta64(3, "h")
    legs = np.zeros_like(keep)
    for a, b in zip(np.r_[0, ends[boundary]], np.r_[starts[boundary], len(times) - 1]):
        if times[b] - times[a] >= np.timedelta64(1, "h") and not stopped[a:b + 1].all():
            legs[a + 1:b + 1] = True
    gaps = np.r_[False, np.diff(times) >= np.timedelta64(30, "m")]
    return (alerts, speeds >= 10), (gaps, legs)


def encode(times, speeds):
    """Index one deduplicated vessel window in UTC order, with SOG in knots."""
    times = pd.to_datetime(times, utc=True).to_numpy(dtype="datetime64[us]")
    speeds = np.asarray(speeds, dtype=float)
    n = len(times)
    if n < WIDTH or speeds.shape != (n,):
        raise ValueError("Expected aligned times and speeds with six nonempty sections")
    if np.isnat(times).any() or np.any(times[1:] <= times[:-1]):
        raise ValueError("Expected strictly increasing UTC timestamps")
    if not np.all((speeds >= 0) & (speeds <= 102.2)):
        raise ValueError("Expected valid AIS speeds in [0, 102.2] knots")
    offsets = np.cumsum((0,) + _sizes(n)[:-1])
    values = [n]
    for left, right in _signals(times, speeds):
        flags = np.column_stack((left, right, left & right))
        values.extend(np.add.reduceat(flags, offsets, axis=0, dtype=np.int64).ravel().tolist())
    return tuple(values)


def decode(values, vessel, period):
    """Return anomaly and voyage cases for hybrid.horizon.build or joint.

    Canonical masks align exactly the recorded number of matching rows in
    each section. They preserve horizon responses but carry no row identities.
    """
    if len(values) != len(COLUMNS) or any(type(x) is not int for x in values) or values[0] < WIDTH:
        raise ValueError("Expected a row count and two sets of six integer triples")
    sizes = _sizes(values[0])
    thirds = tuple(a + b for a, b in zip(sizes[::2], sizes[1::2]))
    counts = iter(values[1:])
    cases = []
    for kind in _FIELDS:
        left, right = [], []
        for size in sizes:
            a, b, overlap = next(counts), next(counts), next(counts)
            if not max(0, a + b - size) <= overlap <= min(a, b):
                raise ValueError("Impossible marginal counts or overlap")
            left.append((1 << a) - 1)
            right.append(((1 << b) - 1) << (a - overlap))
        masks = tuple(side[i] | (side[i + 1] << sizes[i])
                      for side in (left, right) for i in range(0, WIDTH, 2))
        cases.append(Case((vessel,), period, Question(kind, thirds * 2), masks))
    return tuple(cases)
