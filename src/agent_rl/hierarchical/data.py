"""Shared, fixed splits. Only derived simulator statistics are distributed."""
from collections import defaultdict
import csv
from pathlib import Path

from .events import COLUMNS, decode

DATA = Path(__file__).resolve().parents[3] / "docs" / "hierarchical"
HEADER = ("split", "case_id", "period", *COLUMNS)
# The high-level learner never trains on the ships used by its workers.
WINTER = "2026-01-14_16"
SUMMER = "2026-06-17_19"
DIRECT = "2024-01-17_00-03"
SPLITS = {
    "worker": (480, WINTER), "manager": (240, WINTER), "validation": (120, WINTER),
    "winter": (240, WINTER), "pacific": (240, WINTER), "summer": (240, SUMMER),
    "historical": (240, DIRECT),
}
HELD_OUT = ("winter", "pacific", "summer", "historical")


def load(directory=DATA):
    result, seen = defaultdict(list), set()
    for split, (size, period) in SPLITS.items():
        with (directory / "cases" / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            if tuple(next(reader, ())) != HEADER:
                raise ValueError("Incompatible NOAA case header")
            for name, number, window, *counts in reader:
                key = int(number)
                if name != split or key in seen or window != period:
                    raise ValueError("Overlapping or misplaced NOAA investigation")
                seen.add(key)
                result[name].append(decode(tuple(map(int, counts)), key, period))
        if len(result[split]) != size:
            raise ValueError(f"Incomplete split {split}")
    return dict(result)
