"""Synthetic checks for panel boundaries, disjointness and reproducibility."""
import csv
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.agent_rl.fleet import prepare
from src.agent_rl.stream.data import Case, _rank

DAY = prepare.DAYS[0]
VESSEL = 200000000


def warm(start=0, *, vessel=VESSEL, pacific=False, day=DAY):
    origin = pd.Timestamp(day, tz="UTC")
    return [dict(mmsi=vessel, base_date_time=origin + pd.Timedelta(minutes=start + i),
                 latitude=35, longitude=-122 if pacific else -75, sog=3.0)
            for i in (0, 2, 6, 9)]


def test_single_day_boundary_geography_and_missing_future():
    rows = warm(1360, pacific=True)
    rows += warm(1370, vessel=VESSEL + 1)
    rows += warm(1440, vessel=VESSEL + 2)
    rows += warm(vessel=VESSEL + 3)
    base = list(prepare.daily(pd.DataFrame(rows[::-1]), DAY))
    assert base == [(VESSEL, "pacific", "3.3...3..3" + "." * 70),
                    (VESSEL + 3, "east_gulf", "3.3...3..3" + "." * 70)]
    # Later movement cannot relocate the vessel or select a new warm-up.
    changed = list(prepare.daily(pd.DataFrame(rows + warm(1430)), DAY))
    assert changed[0] == (VESSEL, "pacific", base[0][2][:70] + "3.3...3..3")
    assert changed[1] == base[1]


def test_outside_first_region_or_bad_warmup_not_eligible():
    outside = warm()
    outside[-1]["longitude"] = 0
    stationary = warm(vessel=VESSEL + 1)
    for row in stationary:
        row["sog"] = 1.9
    rows = outside + warm(10) + stationary + warm(vessel=VESSEL + 2)[:3]
    assert not list(prepare.daily(pd.DataFrame(rows), DAY))


def january():
    east = sorted(range(VESSEL, VESSEL + 3), key=_rank)
    ids = [*east, VESSEL + 3]
    bins = [2, 3, 4, 2]
    published = {name: [Case(f"s{i:05}", str(bins[i]) * 80)]
                 for i, name in enumerate(prepare.JANUARY)}
    speeds = [20, 30, 80, 20]
    records = [(m, "pacific" if i == 3 else "east_gulf", 0, [speeds[i]] * 80)
               for i, m in enumerate(ids)]
    return records, published


def test_january_exact_match_before_reading_blind_data(monkeypatch, tmp_path):
    records, published = january()
    assert prepare.january_ids(records[::-1], published) == set(range(VESSEL, VESSEL + 4))
    published["validation"] = [Case("changed", "3" * 79 + ".")]
    monkeypatch.setattr(prepare, "load", lambda: published)
    monkeypatch.setattr(prepare, "extract", lambda *_: records)
    monkeypatch.setattr(prepare, "cleaned", lambda *_: pytest.fail("read holdout too early"))
    with pytest.raises(ValueError, match="January reconstruction mismatch"):
        prepare.prepare(tmp_path, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_panel_order_exclusions_and_audit(monkeypatch, tmp_path):
    records, published = january()
    monkeypatch.setattr(prepare, "PER_DAY", 2)
    monkeypatch.setattr(prepare, "load", lambda: published)
    monkeypatch.setattr(prepare, "extract", lambda *_: records)

    def synthetic(folder, source, dates):
        assert len(dates) == 1
        assert source["files"][f"ais-{dates[0]}.parquet"] == prepare.FILES[f"ais-{dates[0]}.parquet"]
        return pd.DataFrame([row for i in range(10) for row in warm(vessel=VESSEL + i, day=dates[0])])

    monkeypatch.setattr(prepare, "cleaned", synthetic)
    output = tmp_path / "new"
    prepare.prepare(tmp_path, output)
    audit = json.loads((output / "audit.json").read_text())
    assert audit["distinct_panel_ids"] == 6
    for i, day in enumerate(prepare.DAYS):
        entry = audit["panels"][day]
        assert (entry["rows"], entry["candidates"], entry["excluded_january"]) == (40, 10, 4)
        assert entry["excluded_earlier_days"] == 2 * i and entry["available"] == 6 - 2 * i
        path = output / f"{day}.csv"
        assert entry["csv_sha256"] == sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            assert list(csv.reader(f)) == [["case_id", "minutes"]] + [
                [f"f{2 * i + j:05}", "3.3...3..3" + "." * 70] for j in (1, 2)]
    assert str(VESSEL) not in json.dumps(audit)
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path, output)


def test_sampling_ignores_future_and_rejects_underfull_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare, "PER_DAY", 2)
    with pytest.raises(ValueError, match="Too few"):
        prepare.panel([], DAY, set(), set(), tmp_path)
    alt = tmp_path / "swapped"
    alt.mkdir()
    records = [(v, "east_gulf", "3" * 10 + "." * 70) for v in range(10)]
    changed = [(v, loc, "3" * 10 + "0" * 70) for v, loc, _ in records[::-1]]
    a, _ = prepare.panel(records, DAY, {9}, {8}, tmp_path)
    b, _ = prepare.panel(changed, DAY, {9}, {8}, alt)
    assert a == b and not a & {8, 9}
