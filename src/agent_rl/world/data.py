"""Reconstruct prior exclusions, then sample new development and locked UTC panels."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent import data as previous
from ..concurrent.data import HEADER, MIN_CASES, Record, _case_id, daily, digest
from ..hierarchical.prepare import cleaned
from ..stream.data import Case
from ..stream.prepare import LENGTH

DATA = Path(__file__).resolve().parents[3] / "docs" / "world" / "cases"
TRAIN_WORLD = "2026-01-24"
VALID = "2026-02-03"
DEV = (TRAIN_WORLD, VALID)
DAYS = ("2026-02-08", "2026-03-24", "2026-04-07", "2026-05-09", "2026-06-11")
PREVIOUS = (*previous.DEV, *previous.DAYS)
LIMIT = 1200
EXCLUSIONS = "world-exclusions.json"
BASE = ("https://huggingface.co/datasets/BigRatz/ais-2026-clean/resolve/"
        "1b24c8213765517918f8089015a19f05e36b11ba/clean/us/")
SHA = {
    "2026-01-24": "3ef8b53d426974ac10697f1657ede47f87c7f01028415352703e874687f6331b",
    "2026-02-03": "6bd8d757ef1e2508459b02de9f6cabe4ee7961cebca1a6173794014c21c8637a",
    "2026-02-08": "a80243a20fe197d3fc69172af9b27d1697a003c85ea79ac2e07b624d538a078f",
    "2026-03-24": "12a14a43785bad7959b471b251ff00ae76617cdd1a1b434c5f78a5a4e68862b7",
    "2026-04-07": "ba9aaf259a2f6b6b17993cbdd44ea586b85ab0972270e06751f4605d8e3d8ef7",
    "2026-05-09": "3389857f3585173736a1175307bdb701df4ef1fcb9061a96a0e5f9bfbf4fb765",
    "2026-06-11": "ba928967b9d2881f380a87abca4b6e70fb510b0f3b9684670bb9249e485c2072",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(obj, indent=2, sort_keys=True), file=f)


def _source(days, mirror):
    # Both download routes and warm caches must pass the same raw LFS checksums.
    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    hashes = {**previous.SHA, **SHA}
    return dict(base=base, files={f"ais-{d}.parquet": hashes[d] for d in days})


def recover(scratch, mirror=False):
    """Rebuild the exact old selection solely to exclude its broadcast identifiers."""
    source = _source(PREVIOUS, mirror)
    verified, seen = {}, set()
    with TemporaryDirectory(dir=scratch) as temp:
        for day in PREVIOUS:
            frame = cleaned(scratch, source, (day,))
            chosen, stats = previous.panel(daily(frame, day), day, set(), seen, Path(temp))
            del frame
            published = digest(previous.DATA / f"{day}.csv")
            if stats["csv_sha256"] != published:
                raise ValueError(f"Previous panel reconstruction differs on {day}")
            verified[day] = published
            seen.update(chosen)
            print(f"Verified previous selection for {day}", flush=True)
    return seen, verified


def panel(records, day, excluded, earlier, output):
    """Keep the concurrent benchmark's ID sampling, chronology and tie breaking."""
    candidates = {v: (zone, tick, minutes) for v, zone, tick, minutes in records}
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
            writer.writerow([r.case_id, r.zone, r.arrival, r.minutes])
    stats = dict(candidates=len(candidates), excluded_development=len(candidates.keys() & excluded),
                 excluded_previous_days=len(candidates.keys() & earlier), available=len(available),
                 selected=len(rows), zones=dict(Counter(r.zone for r in rows)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 source_sha256=SHA[day], csv_sha256=digest(path))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    """Read a verified, single-day arrival stream. Historical holdouts are excluded."""
    if day not in SHA:
        raise ValueError("Unknown world panel date")
    path = directory / f"{day}.csv"
    filename = "dev.json" if day in DEV else "blind.json"
    info = _read(directory / filename)["panels"][day]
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
    if audit["verified_previous"] != {d: digest(previous.DATA / f"{d}.csv") for d in PREVIOUS}:
        raise ValueError("Previous selections changed")
    ids = scratch / EXCLUSIONS
    if digest(ids) != audit["exclusion_sha256"]:
        raise ValueError("Development exclusions changed")
    vessels = set(_read(ids))
    count = sum(len(load(day, output)) for day in DEV)
    if count != audit["distinct_panel_ids"] or len(vessels) != count + audit["previous_ids"]:
        raise ValueError("Incomplete development exclusions")
    return vessels, stamp


def prepare(scratch, output, stage, *, mirror=False):
    if stage not in ("dev", "blind"):
        raise ValueError("Unknown stage")
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    days = DEV if stage == "dev" else DAYS
    ids = scratch / EXCLUSIONS
    audit_path = output / f"{stage}.json"
    if audit_path.exists() or any((output / f"{day}.csv").exists() for day in days):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    earlier, panels = set(), {}
    audit = dict(base=BASE, panels=panels)
    if stage == "dev":
        if ids.exists():
            raise FileExistsError(ids)
        excluded, audit["verified_previous"] = recover(scratch, mirror)
        audit["previous_ids"] = len(excluded)
    else:
        excluded, audit["dev_sha256"] = _development(scratch, output)
    source = _source(days, mirror)
    with TemporaryDirectory(dir=scratch) as temp:
        # Delay publication until the complete stage is available.
        for day in days:
            frame = cleaned(scratch, source, (day,))
            selected, stats = panel(daily(frame, day), day, excluded, earlier, Path(temp))
            panels[day] = dict(rows=len(frame), **stats)
            del frame
            earlier.update(selected)
            print(f"Selected {len(selected)} arrivals on {day}", flush=True)
        for day in days:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((Path(temp) / f"{day}.csv").read_bytes())
    if stage == "dev":
        _write(ids, sorted(excluded | earlier))
        audit["exclusion_sha256"] = digest(ids)
    audit["distinct_panel_ids"] = len(earlier)
    _write(audit_path, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for uncached files")
    args = parser.parse_args()
    prepare(args.scratch, args.output, args.stage, mirror=args.mirror)
