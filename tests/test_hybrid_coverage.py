"""Aggregated coverage of the bundled raw CSVs and edge cases."""
import csv
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agent_rl.hybrid.coverage import audit, main


def test_bundled_coverage_csv(capsys):
    main([])
    rows = csv.reader(StringIO(capsys.readouterr().out))
    assert next(rows) == ["key", "value"]
    counts = dict(rows)
    assert counts.pop("first_date") == "2016-11-01"
    assert counts.pop("last_date") == "2020-11-01"
    counts = {key: int(value) for key, value in counts.items()}
    assert counts["observations"] == 131907 and counts["duplicate_rows"] == 19
    assert counts["vessels"] == 100 and counts["vessels_median_interval_600s"] == 97
    assert counts["active_months"] == 40 and counts["active_dates"] == 626
    assert counts["vessel_months"] == 129 and counts["median_active_days_per_vessel_month"] == 7
    assert [counts[f"vessel_months_at_least_{n}_days"] for n in (7, 14, 28)] == [72, 13, 2]
    assert sum(v for k, v in counts.items() if k.startswith("vessel_months_exactly_")) == 129
    assert [counts[f"vessels_with_{n}_months"] for n in (1, 2, 3)] == [72, 27, 1]
    assert counts["same_month_pairs"] == 52 and counts["pairs_positive_overlap"] == 24
    assert counts["pairs_overlap_24h_or_more"] == 20


def test_disjoint_dates_and_duplicate_semantics():
    data = """渔船ID,lat,lon,速度,方向,time
1,30,122,1,0,2019-02-01 00:00:00
1,30,122,1,0,2019-02-01 00:00:00
1,30,122,2,0,2019-02-01 00:00:00
1,30,122,2,0,2019-02-03 00:00:00
2,30,122,1,0,2019-02-03 00:00:00
3,30,122,1,0,2019-02-03 00:00:00
"""
    with patch.object(Path, "glob", return_value=[Path("test.csv")]), patch.object(
        Path, "open", return_value=StringIO(data)
    ):
        result = audit()
    assert result["observations"] == 6 and result["duplicate_rows"] == 1
    assert result["active_dates"] == 2 and result["calendar_days_inclusive"] == 3
    assert result["vessel_days"] == 4 and result["vessel_months_exactly_2_days"] == 1
    assert result["same_month_pairs"] == 1 and result["pairs_positive_overlap"] == 0


def test_empty_directory_exits_without_partial_csv(capsys):
    with patch.object(Path, "glob", return_value=[]), pytest.raises(SystemExit) as err:
        main(["empty"])
    assert err.value.code == 2
    assert not capsys.readouterr().out
