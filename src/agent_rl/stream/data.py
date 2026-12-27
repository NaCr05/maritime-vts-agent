"""Publish minute bins and opaque identifiers only. Never split by outcome."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "docs" / "stream"
SIZES = {"train": 2400, "validation": 500, "winter": 700, "pacific": 700, "summer": 700}
HELD_OUT = ("winter", "pacific", "summer")


@dataclass(frozen=True)
class Case:
    case_id: str
    minutes: str

    def __post_init__(self):
        if (not self.case_id or len(self.minutes) != 80 or set(self.minutes) - set(".01234")
                or self.minutes[:10].count(".") > 6 or max(self.minutes[:10]) < "2"):
            raise ValueError("Invalid AIS stream or warm-up")


def encode(speed):
    """Tenths of knots, with -1 indicating an unobserved minute."""
    if speed == -1:
        return "."
    if not 0 <= speed <= 1022:
        raise ValueError(speed)
    return str(sum(speed >= cut for cut in (10, 20, 30, 80)))


def load(directory=DATA):
    splits, index = {}, 0
    for name, size in SIZES.items():
        with (directory / "cases" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            rows = csv.reader(f)
            if next(rows, []) != ["case_id", "minutes"]:
                raise ValueError("Unexpected stream header")
            cases = [Case(*row) for row in rows]
        if len(cases) != size:
            raise ValueError(f"Incomplete {name} split")
        for case in cases:
            index += 1
            if case.case_id != f"s{index:05}":
                raise ValueError("Overlapping or misplaced stream")
        splits[name] = cases
    return splits


def _rank(mmsi):
    return sha256(f"stream-v1:{mmsi}".encode()).digest()


def write(candidates, directory):
    directory.mkdir(parents=True, exist_ok=False)
    seen, audit = set(), {}
    for name, size in SIZES.items():
        season = "june" if name == "summer" else "january"
        region = "pacific" if name == "pacific" else "east_gulf"
        pool = {m: trace for m, loc, _, trace in candidates[season] if loc == region}
        eligible = pool.keys() - seen
        if len(eligible) < size:
            raise ValueError(f"Insufficient data for {name}")
        observed = 0
        with (directory / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["case_id", "minutes"])
            for key in sorted(eligible, key=_rank)[:size]:
                seen.add(key)
                case = Case(f"s{len(seen):05}", "".join(map(encode, pool[key])))
                observed += 80 - case.minutes.count(".")
                writer.writerow([case.case_id, case.minutes])
        audit[name] = dict(season=season, region=region, candidates=len(pool),
                           available=len(eligible), selected=size, observed_minutes=observed)
    with (directory / "audit.json").open("x", encoding="utf-8") as f:
        print(json.dumps(audit, indent=2), file=f)


if __name__ == "__main__":
    from .prepare import DATES, extract

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    write({season: list(extract(args.scratch, season)) for season in DATES}, args.output)
