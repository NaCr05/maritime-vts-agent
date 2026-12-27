"""Cross-check the NOAA section summaries with the original AIS services."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.ais_loader import DATASET_DIR, read_points
from src.agent_rl.hierarchical.events import COLUMNS, decode, encode
from src.agent_rl.hybrid.horizon import joint
from src.agent_rl.multitool.data import index_month
from src.agent_rl.multitool.env import SOURCES, Case, Question


def _check(frame):
    period = "sample"
    vessel = 1
    monthly = index_month(vessel, period, frame)
    raw = []
    for kind in ("anomaly", "voyage"):
        signals = tuple(bits for source in SOURCES[kind] for bits in monthly.events[source])
        raw.append(Case((vessel,), period, Question(kind, monthly.sizes * 2), signals))
    values = encode(frame.time.to_list(), frame.sog.to_list())
    assert values[0] == len(frame) and len(values) == len(COLUMNS) == len(set(COLUMNS)) == 37
    assert all(type(x) is int for x in values)
    reconstructed = decode(values, vessel, period)
    # Joint proof only tests whether overlap is nonzero, but the stored
    # overlap counts must also conserve every matching observation.
    for actual, compact in zip(raw, reconstructed):
        for third in range(3):
            a = actual.events[third] & actual.events[third + 3]
            b = compact.events[third] & compact.events[third + 3]
            assert a.bit_count() == b.bit_count()
    # Compare every conditional response, including failed joins and backup.
    for failure in (0, 0.2, 1):
        assert joint(*reconstructed, failure=failure) == joint(*raw, failure=failure)
    return values


def test_inclusive_berth_endpoints_cross_section_gaps_and_odd_thirds():
    # First trip lasts exactly one hour, followed by a three-hour stop.
    # The 30-minute gap ending at index 2 crosses a section boundary.
    minutes = [0, 15, 45, 60, 90, 240, 270, 280, 290, 300, 330, 340, 350, 360, 370, 380, 390]
    times = [datetime(2024, 1, 1, 23) + timedelta(minutes=m) for m in minutes]
    speeds = [3, 3, 3, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 10, 3]
    values = _check(pd.DataFrame(dict(vessel_id=1, time=times, sog=speeds, lat=30, lon=-120)))
    assert sum(values[3:19:3]) == 1
    # The two gaps wholly inside the berth are not voyage legs.
    assert sum(values[19::3]) == 5
    assert sum(values[21::3]) == 3


@pytest.mark.parametrize("vessel", [18330, 18344, 18352, 18419])
def test_compact_windows_match_bundled_vessels(vessel):
    points, _ = read_points(DATASET_DIR / f"{vessel}.csv")
    points = points.sort_values("time", kind="stable").drop_duplicates("time")
    for _, window in points.groupby(points.time.dt.to_period("M")):
        _check(window)


@pytest.mark.parametrize("n", range(6, 13))
def test_small_and_all_stopped_windows(n):
    rows = pd.DataFrame(dict(vessel_id=1, time=pd.date_range("2024-01-01", periods=n, freq="30min"),
                             sog=0.0, lat=30, lon=-120))
    values = _check(rows)
    assert sum(values[19::3]) == n - 1
    assert sum(values[20::3]) == 0


def test_reject_bad_or_unaligned_inputs():
    times = list(pd.date_range("2024-01-01", periods=7, freq="min"))
    for bad in ([-1], [float("nan")], [102.3], []):
        with pytest.raises(ValueError):
            encode(times, [0] * 6 + bad)
    for bad in (times[:5], times[::-1], times[:6] + [times[5]], times[:6] + [None]):
        with pytest.raises(ValueError):
            encode(bad, [0] * len(bad))
    values = encode(times, [102.2] * len(times))
    for bad in (values[:-1], (5,) + values[1:], (7, 1, 1, 0) + values[4:],
                (7, 0, 1, 1) + values[4:], (7, 1.0) + values[2:]):
        with pytest.raises(ValueError):
            decode(bad, 1, "sample")
