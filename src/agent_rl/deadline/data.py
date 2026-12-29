"""Rebuild three frozen AIS archives before admitting new deadline-control dates."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..cvar import data as prior
from ..concurrent.data import HEADER, MIN_CASES, Record, _case_id, daily, digest
from ..hierarchical.prepare import cleaned
from ..stream.data import Case
from ..stream.prepare import LENGTH
from ..world.data import BASE, LIMIT, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "deadline" / "cases"
PREVIOUS = (*prior.PREVIOUS, *prior.DAYS)
PREVIOUS_IDS = 22611
EXCLUSIONS = "deadline-exclusions.json"
# Raw LFS SHA-256 values at the fixed BigRatz/ais-2026-clean revision in BASE.
SHA = {
    "2026-05-16": "d8363c798776c788968ab6cc175562d2035f366c2f8f74ae6c51d6102860b28f",
    "2026-05-27": "79548bc6365b0ab888128db04356eaeeb6e59cd0f070a1a4ca0b1a61e740ed17",
    "2026-06-05": "25b42ca6f6cd7b29c1ab7b64cc16d83828e2e18c7525a97e3aa505f1ecc72ffe",
    "2026-06-14": "f5d374d95f9de475bc73ddd5a4486c0f4b97dfd7974ddf25d676a25beb7d8be0",
    "2026-06-25": "3cd475555a94f7193a928abac4b3d4ca881af76206b806dee463540a1e326b6a"
}
DAYS = tuple(SHA)


def archived():
    """LF-normalized public CSV digests for all three earlier cohorts."""
    return {**prior.archived(), **{d: digest(prior.DATA / f"{d}.csv") for d in prior.DAYS}}


def _select(scratch, directory, excluded, hashes, sample, mirror):
    """Stream one UTC day at a time. Earlier selections take priority."""
    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    source = dict(base=base, files={f"ais-{d}.parquet": sha for d, sha in hashes.items()})
    seen, panels = set(), {}
    for day in hashes:
        frame = cleaned(scratch, source, (day,))
        selected, stats = sample(daily(frame, day), day, excluded, seen, directory)
        panels[day] = dict(rows=len(frame), **stats)
        del frame
        if selected & (excluded | seen):
            raise ValueError(f"Repeated selection on {day}")
        seen.update(selected)
        print(f"Selected {len(selected)} arrivals on {day}", flush=True)
    return seen, panels


def recover(scratch, mirror=False):
    """Reconstruct all previously selected MMSIs without reading the new dates."""
    excluded, verified = prior.recover(scratch, mirror)
    with TemporaryDirectory(dir=scratch) as temp:
        chosen, panels = _select(scratch, Path(temp), excluded, prior.SHA, prior.panel, mirror)
    verified.update({d: stats["csv_sha256"] for d, stats in panels.items()})
    seen = excluded | chosen
    if len(seen) != PREVIOUS_IDS or verified != archived():
        raise ValueError("Historical selection or CSV digest changed")
    return seen, verified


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
        raise ValueError("Unknown deadline panel date")
    path = directory / f"{day}.csv"
    audit = _read(directory / "blind.json")
    panels = audit["panels"]
    if set(panels) != set(DAYS) or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]:
        raise ValueError("Incomplete deadline archive")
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
    with TemporaryDirectory(dir=scratch) as temp:
        earlier, panels = _select(scratch, Path(temp), excluded, SHA, panel, mirror)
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
