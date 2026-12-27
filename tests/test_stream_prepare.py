"""Check the UTC replay against short hand-constructed message streams."""
import pandas as pd
import pytest

from src.agent_rl.stream import prepare

START = pd.Timestamp("2026-01-14", tz="UTC")
ID = 200000000


def report(minute, speed=2.0, *, vessel=ID, second=0, lat=32, lon=-80):
    stamp = START + pd.Timedelta(minutes=minute, seconds=second)
    return dict(mmsi=vessel, base_date_time=stamp, latitude=lat, longitude=lon, sog=speed)


def warmup(minute, **kwargs):
    return [report(minute + j, **kwargs) for j in (0, 2, 4, 9)]


def replay(rows):
    return list(prepare.streams(pd.DataFrame(rows), START))


def test_first_warmup_uses_only_last_reports_and_freezes_region_without_future():
    # One minute with multiple reports still counts once, and only the last
    # speed in that minute can satisfy the movement criterion.
    rows = [report(i, 1.99) for i in (0, 1, 2, 3)] + [report(1, 5, second=1), report(1, 0, second=2)]
    rows += warmup(10) + [report(19, 3.16, second=59, lat=45, lon=-125)]
    expected = (20, -1, 20, -1, 20, -1, -1, -1, -1, 32)
    assert replay(rows) == [(ID, "pacific", 1, expected + (-1,) * 70)]
    future = warmup(20) + [report(89, 102.2), report(90, 99)]
    full = replay(rows + future)
    assert full == replay((rows + future)[::-1])
    assert full[0][:3] == (ID, "pacific", 1)
    assert full[0][3][:10] == expected
    assert full[0][3][-1] == 1022
    assert len(full[0][3]) == 80


def test_discard_duplicate_timestamps_and_invalid_reports():
    rows = warmup(0) + [report(2, 8), report(1, -1), report(3, 102.3),
                       report(5, lat=91), report(6, lon=-181), report(9, second=1)]
    rows += warmup(10, vessel=ID - 1) + warmup(10, vessel=800000000) + warmup(10, vessel=ID + 0.5)
    assert not replay(rows)
    assert replay(rows + warmup(10))[0][:3] == (ID, "east_gulf", 1)


def test_empty_or_ambiguous_input_and_fallback_to_earlier_valid_point():
    assert not replay([report(-1)])
    assert not replay([report(0), report(0, 4), report(0, 6)])
    rows = warmup(0) + [report(0, 999), report(0, 7, second=15), report(0, 8, second=15)]
    [(vessel, region, first, trace)] = replay(rows)
    assert (vessel, region, first, trace[0]) == (ID, "east_gulf", 0, 20)


def test_last_complete_bin_and_geography():
    rows = warmup(-10) + warmup(4240, lat=25, lon=-98) + [report(4319, 0), report(4320, 8)]
    rows += warmup(4250, vessel=ID + 1)
    rows += warmup(0, vessel=ID + 2, lat=0, lon=0) + warmup(10, vessel=ID + 2)
    [(vessel, region, first, trace)] = replay(rows)
    assert (vessel, region, first, trace[-1]) == (ID, "east_gulf", 424, 0)


@pytest.mark.parametrize("season, regions", [
    ("january", ["east_gulf", "pacific"]),
    ("june", ["east_gulf"]),
])
def test_extract_spans_midnight_and_matches_full_replay(tmp_path, monkeypatch, season, regions):
    dates = prepare.DATES[season]
    start = pd.Timestamp(dates[0], tz="UTC")
    rows = warmup(1430) + warmup(1430, vessel=ID + 1, lat=35, lon=-120)
    rows += warmup(1440) + [report(1509, 5)] + warmup(2880)
    frame = pd.DataFrame(rows)
    frame["base_date_time"] += start - START
    frame["base_date_time"] = frame.base_date_time.dt.tz_convert("America/New_York")

    def day(folder, source, days):
        assert folder == tmp_path and len(days) == 1
        return frame[frame.base_date_time.dt.tz_convert("UTC").dt.strftime("%Y-%m-%d") == days[0]]

    monkeypatch.setattr(prepare, "cleaned", day)
    records = list(prepare.extract(tmp_path, season))
    assert records == list(prepare.streams(frame, dates[0]))
    assert [record[1] for record in records] == regions
    assert records[0][2] == 143
    assert records[0][3][-1] == 50
