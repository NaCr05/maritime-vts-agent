"""Cross-check the application's data against an independent CSV reader."""
import csv
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.ais_loader import AISLoader, DATASET_DIR
from src.ais_query import AISQuery

HEADER = " Ship_ID , Latitude ,LongITUDE,Speed,HEADING,timestamp\n"


def make_loader(folder, rows):
    (folder / "sample.csv").write_text(HEADER + rows, encoding="utf-8")
    return AISLoader(folder)


def test_real_month_counts_and_vessel_totals():
    expected = Counter()
    stopped = Counter()
    for path in DATASET_DIR.glob("*.csv"):
        with path.open(encoding="utf-8-sig") as src:
            for row in csv.DictReader(src):
                key = row["time"][:7], int(row["渔船ID"])
                expected[key] += 1
                stopped[key] += float(row["速度"]) < 0.5

    loader = AISLoader()
    months = sorted({key[0] for key in expected})
    assert len(months) == 40
    assert loader.months == months
    assert len(loader.all_data) == sum(expected.values()) == 131907
    assert len(loader.registry) == 100
    counts = {}
    for month in months:
        for record in loader.get_vessels_by_month(*map(int, month.split("-"))):
            key = month, record["vessel_id"]
            assert record["time_start"][:7] == record["time_end"][:7] == month
            assert record["n_stopped_points"] == stopped[key]
            counts[key] = record["n_points"]
    assert counts == expected


def test_custom_dir_merge_time_and_course(tmp_path):
    loader = make_loader(tmp_path,
        "12,30,121,6,359,2021-03-01T01:00:00+01:00\n"
        "12,30,121,1,1,2021-01-31 23:59:59.999\n"
        "13,10,101,1,90,2021-01-01\n"
        "13,10,101,1,270,2021-01-02\n")
    query = AISQuery(loader).load()
    assert loader.months == ["2021-01", "2021-03"]
    assert loader.get_vessels_by_month(2021, 2) == []
    assert loader.get_vessels_by_month(2021, 3)[0]["time_start"] == "2021-03-01T00:00:00"
    assert query.vessel_summary(12)["cog_mean"] == 0
    assert query.vessel_summary(13)["cog_mean"] is None
    assert "None" not in query.generate_rag_knowledge(13)
    assert query.vessel_summary(12)["speed_buckets"]["高速 (≥6kn)"] == 1
    assert query.get_trajectory(12, month="2021-01").shape[0] == 1
    (tmp_path / "extra.csv").write_text(HEADER + "12,30,121,1,1,2021-02-01\n")
    loader.load_all()
    assert loader.months == ["2021-01", "2021-02", "2021-03"]
    assert query.vessel_summary(12)["n_points"] == 3
    assert query.vessel_summary(12, month="2021-02")["n_points"] == 1
    assert query.get_trajectory(12).time.is_monotonic_increasing


@pytest.mark.parametrize("bad", ["1.5,0,0,0,0", "inf,0,0,0,0", "2,91,0,0,0",
                                 "2,0,-181,0,0", "2,0,0,-1,0", "2,0,0,2,nan"])
def test_data_quality_counts_discarded_rows(tmp_path, bad):
    loader = make_loader(tmp_path, f"{bad},2020-01-01\n5,0,0,0,0,2020-01-01\n")
    assert loader.all_data["vessel_id"].tolist() == [5]
    assert loader.rejected_rows == {"sample.csv": 1}


def test_empty_and_invalid_data_have_actionable_errors(tmp_path):
    with pytest.raises(ValueError, match="CSV"):
        AISLoader(tmp_path).load_all()
    (tmp_path / "bad.csv").write_text("some,columns\n1,2\n")
    with pytest.raises(ValueError, match="bad.csv"):
        AISLoader(tmp_path).load_all()


def test_distance_and_timestamp_endpoints(tmp_path):
    loader = make_loader(tmp_path, "9,0,-179,2,0,2020-01-01 00:05\n9,0,179,2,0,2020-01-01 00:00\n")
    query = AISQuery(loader)
    assert query.vessel_summary(9)["total_distance_nm"] == 120.0
    assert loader.get_vessels_by_time(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01")) == [9]


def test_scanner_and_snapshot_export_use_current_files(tmp_path):
    import json
    from src.ais_knowledge_exporter import export_vessel_knowledge
    from src.scan_dataset import export_summary
    loader = make_loader(tmp_path, "17,28,120,6,1,2020-02-29\n")
    summary = tmp_path / "out" / "summary.json"
    export_summary(loader, summary)
    assert json.loads(summary.read_text()) == loader.registry
    query = AISQuery(loader)
    assert export_vessel_knowledge(query, summary.parent, [17, 17]) == 1
    target = summary.parent / "vessel_17.txt"
    assert target.read_text(encoding="utf-8") == query.generate_rag_knowledge(17)
    with pytest.raises(ValueError):
        export_vessel_knowledge(query, summary.parent, [99])
    assert not (summary.parent / "vessel_99.txt").exists()


def test_month_table_has_identical_summary_metrics(tmp_path):
    loader = make_loader(tmp_path, "17,28,120,6,1,2020-02-29\n17,28,121,0,2,2020-03-01\n")
    query = AISQuery(loader)
    row = query.vessel_rows(loader.month_points("2020-02"))[0]
    summary = query.vessel_summary(17, month="2020-02")
    assert row == {k: summary[k] for k in row}
