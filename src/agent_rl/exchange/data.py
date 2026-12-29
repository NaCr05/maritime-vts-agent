"""Chronological, vessel-disjoint exchange panels with a separate blind release."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import HEADER, Record, _case_id, digest
from ..credit import data as prior
from ..stream.data import Case
from ..stream.prepare import LENGTH
from ..world.data import _read, _write

from . import source

DATA = Path(__file__).resolve().parents[3] / "docs" / "exchange" / "cases"
TRAIN = ("2025-07-12", "2025-08-20", "2025-09-09", "2025-10-24", "2025-11-16", "2025-12-10")
VALID = ("2026-04-29", "2026-06-22")
DEV = (*TRAIN, *VALID)
DAYS = tuple(d for d in source.PINS if d not in DEV)
PREVIOUS_IDS = 32852
EXCLUSIONS = "exchange-exclusions.json"
DEVELOPMENT = "exchange-development.json"
MIN_CASES = 250
MIN_BLIND = 100
LIMIT = {d: 2400 if d in TRAIN else 1200 for d in source.PINS}


def archived():
    """LF-normalized public CSV digests for all five earlier cohorts."""
    return {**prior.archived(), **{d: digest(prior.DATA / f"{d}.csv") for d in prior.DAYS}}


def recover(scratch, mirror=False):
    """Reconstruct all previously selected MMSIs without reading the new dates."""
    excluded, verified = prior.recover(scratch, mirror)
    with TemporaryDirectory(dir=scratch) as temp:
        chosen, panels = prior.prior._select(scratch, Path(temp), excluded, prior.SHA, prior.panel, mirror)
    verified.update({d: stats["csv_sha256"] for d, stats in panels.items()})
    seen = excluded | chosen
    if len(seen) != PREVIOUS_IDS or verified != archived():
        raise ValueError("Historical selection or CSV digest changed")
    return seen, verified


def panel(records, day, excluded, earlier, output):
    candidates = {v: row for v, *row in records}
    if len(candidates) != len(records) or excluded & earlier:
        raise ValueError("Duplicate candidate or overlapping exclusion sets")
    available = candidates.keys() - excluded - earlier
    if len(available) < (MIN_BLIND if day in DAYS else MIN_CASES):
        raise ValueError(f"Too few distinct arrivals for {day}")

    def rank(vessel):
        return sha256(f"exchange-v1:{day}:{vessel}".encode()).digest()

    chosen = sorted(available, key=rank)[:LIMIT[day]]
    rows = [Record(_case_id(day, i), *candidates[v][:3]) for i, v in enumerate(chosen, 1)]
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
                 regions=dict(Counter(candidates[v][3] for v in chosen)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 csv_sha256=digest(path))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    """Validate roster, timestamps, four-degree grid and file hashes on read."""
    if day not in source.PINS:
        raise ValueError("Unknown panel date")
    path = directory / f"{day}.csv"
    dev = day in DEV
    audit = _read(directory / ("dev.json" if dev else "blind.json"))
    panels = audit["panels"]
    if (set(panels) != set(DEV if dev else DAYS)
            or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]):
        raise ValueError("Incomplete archive")
    info = panels[day]
    if digest(path) != info["csv_sha256"] or info["source"] != list(source.PINS[day]):
        raise ValueError(f"Panel checksum mismatch for {day}")
    records = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("Invalid panel header")
        for case_id, zone, tick, minutes in reader:
            Case(case_id, minutes)
            if (not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 11 or str(int(tick)) != tick):
                raise ValueError("Invalid zone or arrival tick")
            records.append(Record(case_id, zone, int(tick), minutes))
    n = len(records)
    if (n < (MIN_CASES if dev else MIN_BLIND) or n != info["selected"]
            or n != min(LIMIT[day], info["available"])
            or info["available"] + info["excluded_development"] + info["excluded_previous_days"]
            != info["candidates"]
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or sum(LENGTH - r.minutes.count(".") for r in records) != info["observed_minutes"]
            or sum(info["regions"].values()) != n
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Inconsistent or repeated records for {day}")
    return records


def _candidates(scratch, day):
    from .ingest import CoverageError, candidates

    for count in source.COUNTS:
        raw = source.prefix(scratch, day, count)
        try:
            records, coverage = candidates(raw, day)
        except CoverageError:
            if count == source.COUNTS[-1]:
                raise
            print(f"Extending {day} after coverage audit at {count} blocks", flush=True)
            continue
        return records, dict(coverage=coverage, source=source.PINS[day],
                             source_bytes=len(raw), source_sha256=sha256(raw).hexdigest())


def _select(scratch, output, days, historical):

    earlier, panels = set(), {}
    for d in days:
        records, provenance = _candidates(scratch, d)
        # Old workers may share identities with the new training data. Validation
        # and testing exclude all historical releases and every earlier split.
        ban = set() if d in TRAIN else historical - earlier
        chosen, meta = panel(records, d, ban, earlier, output)
        panels[d] = dict(**meta, **provenance, historical_overlap=len(chosen & historical))
        earlier.update(chosen)
        print(f"{d} selected {len(chosen)} from {len(records)}", flush=True)
    return earlier, panels


def _development(scratch, output):
    from . import benchmark

    stamp = digest(output / "dev.json")
    lock = _read(output.parent / "lock.json")
    if lock.get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    fits = lock.pop("fits", [])
    if (lock != benchmark.protocol(output.parent) or
            [(m["task"], m["seed"]) for m in fits] !=
            [(t, s) for t in benchmark.TASKS for s in benchmark.SEEDS]):
        raise ValueError("Missing fits or protocol changed before blind release")
    audit = _read(output / "dev.json")
    if audit["verified_previous"] != archived():
        raise ValueError("Previous selections changed")
    ids = scratch / EXCLUSIONS
    dev = scratch / DEVELOPMENT
    if digest(ids) != audit["exclusion_sha256"] or digest(dev) != audit["development_sha256"]:
        raise ValueError("Exclusions changed")
    old, new = _read(ids), _read(dev)
    if (old != sorted(set(old)) or len(old) != PREVIOUS_IDS or len(old) != audit["previous_ids"]
            or new != sorted(set(new)) or len(new) != audit["distinct_panel_ids"]):
        raise ValueError("Incomplete exclusions")
    for day in DEV:
        load(day, output)
    return set(old) | set(new), stamp


def develop(scratch, output, verified):
    ids = scratch / EXCLUSIONS
    old = _read(ids)
    if verified != archived() or old != sorted(set(old)) or len(old) != PREVIOUS_IDS:
        raise ValueError("Incomplete historical archive")
    chosen, panels = _select(scratch, output, DEV, set(old))
    dev = scratch / DEVELOPMENT
    _write(dev, sorted(chosen))
    _write(output / "dev.json", dict(base=source.BASE, verified_previous=verified,
                                     previous_ids=len(old), exclusion_sha256=digest(ids),
                                     development_sha256=digest(dev), panels=panels,
                                     distinct_panel_ids=len(chosen)))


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
        excluded, verified = recover(scratch, mirror)
        _write(scratch / EXCLUSIONS, sorted(excluded))
        develop(scratch, output, verified)
        return

    excluded, stamp = _development(scratch, output)
    with TemporaryDirectory(dir=scratch) as tmp:
        chosen, panels = _select(scratch, Path(tmp), DAYS, excluded)
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((Path(tmp) / f"{day}.csv").read_bytes())
    _write(audit_path, dict(base=source.BASE, dev_sha256=stamp, excluded_ids=len(excluded),
                            lock_sha256=digest(output.parent / "lock.json"),
                            panels=panels, distinct_panel_ids=len(chosen)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for uncached files")
    args = parser.parse_args()
    prepare(args.scratch, args.output, args.stage, mirror=args.mirror)
