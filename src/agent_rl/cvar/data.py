"""Recover earlier selections, then build five disjoint held-out AIS streams."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent import data as concurrent
from ..concurrent.data import HEADER, MIN_CASES, Record, _case_id, daily, digest
from ..hierarchical.prepare import cleaned
from ..stream.data import Case
from ..stream.prepare import LENGTH
from ..world import data as world
from ..world.data import BASE, LIMIT, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "cvar" / "cases"
PREVIOUS = (*world.PREVIOUS, *world.DEV, *world.DAYS)
PREVIOUS_IDS = 16611
EXCLUSIONS = "cvar-exclusions.json"
# LFS SHA-256 at the same BigRatz/ais-2026-clean revision as the two archives.
SHA = {
    "2026-04-22": "8931a83f236753fe39805e3cab36ac6a041e22912f44241a0da179e9d15ac41d",
    "2026-05-04": "0a63de445218450b873604664e5b4cb69a07343d02e21fcdd97a1a7ed517d620",
    "2026-05-23": "21905235ca7807de586fc38a19ba4644a1f55ffea8bbb8bd8f9b6c76ebdd0d5c",
    "2026-06-09": "26649151c651172614627721109cf2733475e11af23da334bced083c93ad07e8",
    "2026-06-27": "31178adcb390f4b903bda9b4925f37123d921527ab22197dd9f74911284bf231",
}
DAYS = tuple(SHA)


def archived():
    """Map each historical date to the LF-normalized anonymous CSV digest."""
    return {day: digest((concurrent.DATA if day in world.PREVIOUS else world.DATA) / f"{day}.csv")
            for day in PREVIOUS}


def recover(scratch, mirror=False):
    """Reproduce both generations of selection without opening any new date."""
    excluded, verified = world.recover(scratch, mirror)
    source = world._source((*world.DEV, *world.DAYS), mirror)
    with TemporaryDirectory(dir=scratch) as temp:
        for days in (world.DEV, world.DAYS):
            earlier = set()
            for day in days:
                frame = cleaned(scratch, source, (day,))
                chosen, stats = world.panel(daily(frame, day), day, excluded, earlier, Path(temp))
                del frame
                if stats["csv_sha256"] != digest(world.DATA / f"{day}.csv"):
                    raise ValueError(f"Previous panel reconstruction differs on {day}")
                verified[day] = stats["csv_sha256"]
                earlier.update(chosen)
                print(f"Verified previous selection for {day}", flush=True)
            excluded.update(earlier)
    if len(excluded) != PREVIOUS_IDS or verified != archived():
        raise ValueError("Incomplete historical reconstruction")
    return excluded, verified


def panel(records, day, excluded, earlier, output):
    """Preserve the concurrent benchmark's sampling seed and arrival order."""
    candidates = {v: row for v, *row in records}
    available = candidates.keys() - excluded - earlier
    if len(available) < MIN_CASES:
        raise ValueError(f"Too few distinct arrivals for {day}")

    def rank(vessel):
        return sha256(f"concurrent-v1:{day}:{vessel}".encode()).digest()

    chosen = sorted(available, key=rank)[:LIMIT]
    rows = [Record(_case_id(day, i), *candidates[v]) for i, v in enumerate(chosen, 1)]
    path = output / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for r in sorted(rows, key=lambda x: (x.arrival, x.case_id)):
            Case(r.case_id, r.minutes)
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes))
    stats = dict(candidates=len(candidates), excluded_development=len(candidates.keys() & excluded),
                 excluded_previous_days=len(candidates.keys() & earlier), available=len(available),
                 selected=len(rows), zones=dict(Counter(r.zone for r in rows)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 source_sha256=SHA[day], csv_sha256=digest(path))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    """Validate the full roster, timestamps, grid and published file hashes."""
    if day not in SHA:
        raise ValueError("Unknown CVaR panel date")
    path = directory / f"{day}.csv"
    audit = _read(directory / "blind.json")
    panels = audit["panels"]
    if set(panels) != set(DAYS) or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]:
        raise ValueError("Incomplete CVaR archive")
    info = panels[day]
    if digest(path) != info["csv_sha256"] or SHA[day] != info["source_sha256"]:
        raise ValueError(f"Panel checksum mismatch for {day}")
    records = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("Invalid panel header")
        for case_id, zone, tick, minutes in reader:
            Case(case_id, minutes)
            if (not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(24, 49, 4)
                    or int(zone[4:]) not in range(68, 129, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid zone or arrival tick")
            records.append(Record(case_id, zone, int(tick), minutes))
    n = len(records)
    if (n < MIN_CASES or n != info["selected"] or n != min(LIMIT, info["available"])
            or info["available"] + info["excluded_development"] + info["excluded_previous_days"]
            != info["candidates"]
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or sum(LENGTH - r.minutes.count(".") for r in records) != info["observed_minutes"]
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Inconsistent or repeated records for {day}")
    return records


def _development(scratch, output):
    stamp = digest(output / "dev.json")
    if _read(output.parent / "lock.json").get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    audit = _read(output / "dev.json")
    if audit["verified_previous"] != archived():
        raise ValueError("Previous selections changed")
    ids = scratch / EXCLUSIONS
    if digest(ids) != audit["exclusion_sha256"]:
        raise ValueError("Historical exclusions changed")
    vessels = set(_read(ids))
    if len(vessels) != PREVIOUS_IDS or len(vessels) != audit["previous_ids"]:
        raise ValueError("Incomplete historical exclusions")
    return vessels, stamp


def prepare(scratch, output, stage, *, mirror=False):
    if stage not in ("dev", "blind"):
        raise ValueError("Unknown stage")
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    audit_path = output / f"{stage}.json"
    if audit_path.exists() or any((output / f"{day}.csv").exists() for day in DAYS):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if stage == "dev":
        ids = scratch / EXCLUSIONS
        if ids.exists():
            raise FileExistsError(ids)
        excluded, verified = recover(scratch, mirror)
        _write(ids, sorted(excluded))
        _write(audit_path, dict(base=BASE, previous_ids=len(excluded), verified_previous=verified,
                                exclusion_sha256=digest(ids)))
        return

    excluded, stamp = _development(scratch, output)
    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    source = dict(base=base, files={f"ais-{day}.parquet": SHA[day] for day in DAYS})
    earlier, panels = set(), {}
    with TemporaryDirectory(dir=scratch) as temp:
        for day in DAYS:
            frame = cleaned(scratch, source, (day,))
            selected, stats = panel(daily(frame, day), day, excluded, earlier, Path(temp))
            panels[day] = dict(rows=len(frame), **stats)
            del frame
            earlier.update(selected)
            print(f"Selected {len(selected)} arrivals on {day}", flush=True)
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((Path(temp) / f"{day}.csv").read_bytes())
    _write(audit_path, dict(base=BASE, dev_sha256=stamp, panels=panels, distinct_panel_ids=len(earlier)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for uncached files")
    args = parser.parse_args()
    prepare(args.scratch, args.output, args.stage, mirror=args.mirror)
