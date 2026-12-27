"""Audit the six-column bundled AIS CSV schema, retaining all observations.

Use python -m src.agent_rl.hybrid.coverage [dataset_directory]. Dates use the
recorded wall clock. An active day needs only one point, not continuous coverage.
The output contains aggregates only. No provider, application loader or model runs.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
import sys

DATASET = Path(__file__).resolve().parents[3] / "dataset"
HEADER = ["渔船ID", "lat", "lon", "速度", "方向", "time"]


def audit(directory=DATASET):
    """Count raw rows and distinct calendar units across all files together."""
    by_month = defaultdict(lambda: defaultdict(list))
    by_ship = defaultdict(list)
    seen = set()
    dates = set()
    files = sorted(Path(directory).glob("*.csv"))
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != HEADER:
                raise ValueError(f"{path.name} must use the bundled six-column schema")
            for row in reader:
                if len(row) != len(HEADER):
                    raise ValueError(f"Invalid column count in {path.name} at line {reader.line_num}")
                vessel, stamp = int(row[0]), datetime.fromisoformat(row[-1])
                if stamp.tzinfo is not None:
                    raise ValueError("Expected local timestamps without timezone offsets")
                # Duplicate means all six parsed values agree, not just the timestamp.
                seen.add((vessel, stamp, *map(float, row[1:5])))
                dates.add(stamp.date())
                by_ship[vessel].append(stamp)
                by_month[stamp.year, stamp.month][vessel].append(stamp)
    if not dates:
        raise ValueError("No AIS observations found")

    days, months = [], Counter()
    pairs = overlap = full_day = 0
    for ships in by_month.values():
        months.update(ships.keys())
        days.extend(len({t.date() for t in times}) for times in ships.values())
        # Match multitool.data.load_tasks. Overlapping observation spans do not
        # imply simultaneous observations or proximity between the two ships.
        ids = sorted(ships)
        for a, b in zip(ids[::2], ids[1::2]):
            left, right = ships[a], ships[b]
            span = min(max(left), max(right)) - max(min(left), min(right))
            pairs += 1
            overlap += span.total_seconds() > 0
            full_day += span.total_seconds() >= 86400

    # The sampling statistic includes month boundaries and zero-length gaps.
    ten_minutes = 0
    for times in by_ship.values():
        times.sort()
        if len(times) > 1:
            ten_minutes += median((b - a).total_seconds() for a, b in zip(times, times[1:])) == 600
    count = sum(map(len, by_ship.values()))
    return {
        "csv_files": len(files), "observations": count, "duplicate_rows": count - len(seen),
        "first_date": min(dates).isoformat(), "last_date": max(dates).isoformat(),
        "calendar_days_inclusive": (max(dates) - min(dates)).days + 1,
        "active_dates": len(dates), "active_months": len(by_month),
        "vessels": len(by_ship), "vessel_months": len(days), "vessel_days": sum(days),
        "vessels_median_interval_600s": ten_minutes,
        **{f"vessels_with_{n}_months": k for n, k in sorted(Counter(months.values()).items())},
        "median_active_days_per_vessel_month": median(days),
        **{f"vessel_months_at_least_{n}_days": sum(d >= n for d in days) for n in (7, 14, 28)},
        **{f"vessel_months_exactly_{n}_days": k for n, k in sorted(Counter(days).items())},
        "same_month_pairs": pairs, "pairs_positive_overlap": overlap, "pairs_overlap_24h_or_more": full_day,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=DATASET, type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.directory)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("key", "value"))
    writer.writerows(result.items())


if __name__ == "__main__":
    main()
