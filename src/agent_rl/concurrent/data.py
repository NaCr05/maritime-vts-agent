"""Build separate development and locked blind UTC panels from pinned NOAA AIS days."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..hierarchical.data import DATA as SOURCES
from ..hierarchical.prepare import cleaned
from ..stream.data import Case, encode
from ..stream.prepare import BIN, LENGTH, _minutes, _region

DATA = Path(__file__).resolve().parents[3] / "docs" / "concurrent" / "cases"
TRAIN = ("2026-01-14", "2026-01-15")
VALID = "2026-01-16"
DAYS = ("2026-03-11", "2026-04-18", "2026-05-21", "2026-06-30")
DEV = (*TRAIN, VALID)
LIMITS = {**dict.fromkeys(TRAIN, 1400), VALID: 700, **dict.fromkeys(DAYS, 1200)}
MIN_CASES = 300
HEADER = ["case_id", "zone", "arrival", "minutes"]
EXCLUSIONS = "concurrent-exclusions.json"
# LFS digests at BigRatz/ais-2026-clean revision 1b24c8213765517918f8089015a19f05e36b11ba.
SHA = {
    "2026-01-14": "deffb2195230e51b1481fdc4fc452ab13f8f4707c3753bc08395b400f4cefdde",
    "2026-01-15": "8c97f3ed594a8c330af42dbb81aa192e1c73157da4ad4bac339512ca10ba03a6",
    "2026-01-16": "127e402b99c089a3011b2a454eb54beb820e52ec51334f39f1a04d30f3ffd4e4",
    "2026-03-11": "d371f42058503de399a633eaea210d6bd5d9d809ff8286f3fba1ab10d82a2816",
    "2026-04-18": "1e3f2247c61012a3d00679557c1b4900b1de0edfe3338c7f6c195431da7cd14f",
    "2026-05-21": "b88801edad1760815a820a570c6d6e91e3abfadad6b1787cdcf35a50f828f5f0",
    "2026-06-30": "889359e8f84198038daf67e50c5c19cea4b3efc98efd187ba2c947e368c0b177",
}


@dataclass(frozen=True)
class Record:
    case_id: str
    zone: str
    arrival: int  # UTC ten-minute tick at the end of the warm-up
    minutes: str


def digest(path):
    """Normalize text checkouts on Windows. Parquet uses its raw byte checksum."""
    return sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(obj, indent=2, sort_keys=True), file=f)


def daily(frame, day):
    """Use the first eligible block, even if it is too early or outside the region."""
    for vessel, times, speeds, lat, lon in _minutes(frame, pd.Timestamp(day, tz="UTC")):
        bins = times // BIN
        count = np.bincount(bins)
        moving = np.bincount(bins[speeds >= 2], minlength=len(count))
        eligible = np.flatnonzero((count >= 4) & (moving > 0))
        if not len(eligible):
            continue
        first = int(eligible[0])
        start = first * BIN
        if start < 60 or start + LENGTH > 24 * 60:
            continue
        last = bins.searchsorted(first, side="right") - 1
        if not _region(lat[last], lon[last], january=True):
            continue
        # Southwest corner of a four-degree cell, fixed at the last warm-up report.
        south, west = int(lat[last] // 4) * 4, -int(lon[last] // 4) * 4
        zone = f"N{south:02}W{west:03}"
        offsets = times - start
        keep = (offsets >= 0) & (offsets < LENGTH)
        minutes = np.full(LENGTH, -1, dtype=np.int16)
        minutes[offsets[keep]] = np.rint(speeds[keep] * 10)
        yield vessel, zone, first + 1, "".join(map(encode, minutes.tolist()))


def _case_id(day, rank):
    return f"c{day.replace('-', '')}{rank:04}"


def panel(records, day, development, earlier, output):
    """Sample by ID before sorting arrivals. Earlier dates have priority."""
    candidates = {v: (zone, t, minutes) for v, zone, t, minutes in records}
    available = candidates.keys() - development - earlier
    if len(available) < MIN_CASES:
        raise ValueError(f"Too few distinct arrivals for {day}")

    def rank(v):
        return sha256(f"concurrent-v1:{day}:{v}".encode()).digest()

    chosen = sorted(available, key=rank)[:LIMITS[day]]
    rows = [Record(_case_id(day, i), *candidates[v]) for i, v in enumerate(chosen, 1)]
    path = output / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for r in sorted(rows, key=lambda x: (x.arrival, x.case_id)):
            Case(r.case_id, r.minutes)
            writer.writerow([r.case_id, r.zone, r.arrival, r.minutes])
    stats = dict(candidates=len(candidates), excluded_development=len(candidates.keys() & development),
                 excluded_previous_days=len(candidates.keys() & earlier), available=len(available),
                 selected=len(chosen), zones=dict(Counter(r.zone for r in rows)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 source_sha256=SHA[day], csv_sha256=digest(path))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    """Validate panel membership, UTC order, schema, checksums and warm-ups."""
    if day not in LIMITS:
        raise ValueError("Unknown panel date")
    manifest = "dev.json" if day in DEV else "blind.json"
    info = _read(directory / manifest)["panels"][day]
    path = directory / f"{day}.csv"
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
    if (not MIN_CASES <= n <= LIMITS[day] or n != info["selected"]
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Incomplete, repeated or misplaced record for {day}")
    return records


def _development(scratch, output):
    """Verify the dev manifest and all its inputs before opening any blind day."""
    stamp = digest(output / "dev.json")
    if _read(output.parent / "lock.json").get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    audit = _read(output / "dev.json")
    ids = scratch / EXCLUSIONS
    if digest(ids) != audit["exclusion_sha256"]:
        raise ValueError("Development exclusions changed")
    vessels = set(_read(ids))
    if len(vessels) != sum(len(load(day, output)) for day in DEV):
        raise ValueError("Incomplete development exclusions")
    return vessels, stamp


def prepare(scratch, output, stage):
    """Build development first, retaining the temporary exclusion list only in scratch."""
    if stage not in ("dev", "blind"):
        raise ValueError("Unknown stage")
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    days = DEV if stage == "dev" else DAYS
    audit_path = output / f"{stage}.json"
    if audit_path.exists() or any((output / f"{day}.csv").exists() for day in days):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    dev, earlier, panels = set(), set(), {}
    source = dict(base=_read(SOURCES / "sources.json")["cleaned"]["base"],
                  files={f"ais-{d}.parquet": SHA[d] for d in days})
    audit = dict(base=source["base"], panels=panels)
    ids = scratch / EXCLUSIONS
    if stage == "blind":
        dev, audit["dev_sha256"] = _development(scratch, output)
    elif ids.exists():
        raise FileExistsError(ids)
    for day in days:
        frame = cleaned(scratch, source, (day,))
        chosen, stats = panel(daily(frame, day), day, dev, earlier, output)
        panels[day] = dict(rows=len(frame), **stats)
        del frame
        earlier.update(chosen)
        print(f"Selected {len(chosen)} arrivals on {day}", flush=True)
    if stage == "dev":
        _write(ids, sorted(earlier))
        audit["exclusion_sha256"] = digest(ids)
    audit["distinct_panel_ids"] = len(earlier)
    _write(audit_path, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    args = parser.parse_args()
    prepare(args.scratch, args.output, args.stage)
