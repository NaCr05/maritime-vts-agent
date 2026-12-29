"""Reconstruct anonymous 01:00–03:00 UTC traffic after the scheduling freeze."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory, NamedTemporaryFile

from ..concurrent.data import _case_id, digest
from ..exchange import ingest
from ..scheduling import data as previous
from ..traffic import data as traffic
from ..world.data import _read, _write
from . import history, source

DATA = Path(__file__).resolve().parents[3] / "docs" / "nprank" / "cases"
DAYS = source.DAYS
PROGRESS = "nprank-prefix-progress"


def _provenance(directory):
    return dict(base=source.BASE, lock_sha256=digest(directory.parent / "lock.json"),
                history_sha256=digest(previous.DATA / "blind.json"),
                scheduling_lock_sha256=digest(previous.DATA.parent / "lock.json"),
                excluded_ids=history.manifest()["distinct_ids"],
                pins={d: list(source.PINS[d]) for d in DAYS})


def _frozen(directory):
    from .benchmark import read_lock

    read_lock(directory.parent)
    return _provenance(directory)


def _save(path, body):
    """Private, atomic resume point. Vessel identifiers never enter the public audit."""
    raw = json.dumps(body, allow_nan=False, separators=(",", ":"), sort_keys=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        json.dump(dict(data=raw, sha256=sha256(raw.encode()).hexdigest()), f)
    Path(f.name).replace(path)


def _restore(path, day, stamp):
    if path.is_symlink():
        raise ValueError("Unexpected private link")
    if not path.exists():
        return dict(day=day, stamp=stamp, failures=[])
    saved = _read(path)
    if sha256(saved["data"].encode()).hexdigest() != saved["sha256"]:
        raise ValueError("Changed private progress")
    item = json.loads(saved["data"])
    if item["stamp"] != stamp or item["day"] != day:
        raise ValueError("Progress belongs to a different freeze or day")
    return item


def _prefix(sources, day, count, cache_only):
    try:
        return source.prefix(sources, day, count, cache_only=cache_only)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Need {day} {count} blocks") from exc


def _extract(sources, day, checkpoint, stamp, cache_only):
    item = _restore(checkpoint, day, stamp)
    failures = item["failures"]
    for count in source.COUNTS[len(failures):]:
        raw = _prefix(sources, day, count, cache_only)
        checksum = sha256(raw).hexdigest()
        # Every resumed attempt authenticates shorter, rejected prefixes as well.
        for i, failed in enumerate(failures):
            n = source.COUNTS[i]
            if (failed["blocks"] != n or
                    sha256(memoryview(raw)[:n * source.BLOCK]).hexdigest() != failed["sha256"]):
                raise ValueError("Changed rejected prefix")
        if "records" in item:
            if item["blocks"] != count or item["prefix_sha256"] != checksum:
                raise ValueError("Changed completed prefix")
        else:
            try:
                records, coverage = ingest.candidates(raw, day)
            except ingest.CoverageError as exc:
                failures.append(dict(blocks=count, reason=str(exc), sha256=checksum))
                _save(checkpoint, item)
                print("Rejected", day, count, str(exc), flush=True)
                del raw
                continue
            item.update(records=records, coverage=coverage, prefix_sha256=checksum, blocks=count)
            _save(checkpoint, item)
        return item["records"], {k: item[k] for k in ("blocks", "prefix_sha256", "coverage", "failures")}
    raise ingest.CoverageError(f"Exhausted approved prefixes for {day}")


def _panel(records, day, seen, folder):
    by_id = {v: row for v, *row in records}
    if not records or len(by_id) != len(records):
        raise ValueError("Empty or duplicate vessel list")
    order = sorted(by_id, key=lambda v: previous.prior._rank(day, v))
    rows = [traffic.Record(_case_id(day, i), *by_id[v][:3], v not in seen)
            for i, v in enumerate(order, 1)]
    rows.sort(key=lambda r: (r.arrival, r.case_id))
    path = folder / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(traffic.HEADER)
        for r in rows:
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes, int(r.scored)))
    ids = set(by_id)
    info = dict(**traffic._counts(rows), previous=len(seen), repeats=len(ids & seen),
                regions=dict(Counter(r[3] for r in by_id.values())), csv_sha256=digest(path))
    return ids, info


def _check_panel(p, n):
    c, k, coverage = p["candidates"], p["blocks"], p["coverage"]
    if (c <= 0 or p["previous"] != n or not 0 <= p["repeats"] <= min(n, c)
            or p["scored"] != c - p["repeats"] or set(p["regions"]) - ingest.REGIONS.keys()
            or k not in source.COUNTS or not re.fullmatch("[0-9a-f]{64}", p["prefix_sha256"])
            or [f["blocks"] for f in p["failures"]] != list(source.COUNTS[:source.COUNTS.index(k)])
            or any(not f["reason"] or not re.fullmatch("[0-9a-f]{64}", f["sha256"])
                   for f in p["failures"])):
        raise ValueError("Changed identity or prefix accounting")
    if (coverage["first"], coverage["stop"], coverage["buffer"]) != (
            ingest.FIRST, ingest.STOP, ingest.BUFFER):
        raise ValueError("Wrong NOAA interval")
    for key in ("minute_rows", "minute_vessels", "check_minute_rows", "check_minute_vessels"):
        if len(coverage[key]) != ingest.END - ingest.FIRST or min(coverage[key]) < 0:
            raise ValueError("Changed NOAA minute audit")
    width = ingest.STOP - ingest.FIRST
    rows = sum(coverage["minute_rows"][:width])
    observed = sum(coverage["minute_vessels"][:width])
    late = rows - sum(coverage["check_minute_rows"][:width])
    added, removed = coverage["added_minutes"], coverage["removed_minutes"]
    if (not 0 < coverage["check_rows"] < coverage["rows"] or min(added, removed, late) < 0
            or observed - sum(coverage["check_minute_vessels"][:width]) != added - removed
            or coverage["late_rows"] != late or coverage["late_rate"] != late / max(rows, 1)
            or coverage["changed_rate"] != (added + removed) / max(observed, 1)):
        raise ValueError("Inconsistent NOAA coverage statistics")
    ingest._validate(coverage)


def manifest(directory=DATA):
    stamp = _provenance(directory)
    audit = _read(directory / "blind.json")
    if (any(audit[k] != v for k, v in stamp.items()) or set(audit["panels"]) != set(DAYS)
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Changed freeze, history or date set")
    n = audit["excluded_ids"]
    for day in DAYS:
        p = audit["panels"][day]
        _check_panel(p, n)
        n += p["scored"]
    if audit["distinct_ids"] != n:
        raise ValueError("Changed identity total")
    return audit


def _read_panel(path, day, info):
    rows = previous._read_panel(path, day, info)
    if any(not 7 <= row.arrival <= 11 for row in rows):
        raise ValueError("Unexpected admission time")
    return rows


def load(day, directory=DATA):
    if day not in DAYS:
        raise ValueError("Unknown blind day")
    return _read_panel(directory / f"{day}.csv", day, manifest(directory)["panels"][day])


def prepare(scratch, sources, output=DATA, *, cache_only=False):
    """Publish anonymous panels only when every required day passes the same checks."""
    scratch = Path(scratch).resolve()
    sources, output = Path(sources).resolve(), Path(output).resolve()
    if scratch.is_relative_to(output) or sources.is_relative_to(output):
        raise ValueError("Keep raw tables outside the panel directory")
    progress = history.development.private(scratch, PROGRESS)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    stamp = _frozen(output)
    seen = history.load(scratch)
    progress.mkdir(mode=0o700, exist_ok=True)
    panels = {}
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for day in DAYS:
            records, evidence = _extract(sources, day, progress / f"{day}.json", stamp, cache_only)
            ids, info = _panel(records, day, seen, folder)
            info.update(evidence)
            _check_panel(info, len(seen))
            _read_panel(folder / f"{day}.csv", day, info)
            seen.update(ids)
            panels[day] = info
            print("Admitted", day, info["blocks"], len(ids), info["scored"], len(seen), flush=True)
        private = folder / "ids.json"
        _write(private, sorted(seen))
        if stamp != _frozen(output):
            raise ValueError("Freeze changed during extraction")
        output.mkdir(parents=True, exist_ok=True)
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((folder / f"{day}.csv").read_bytes())
        _write(output / "blind.json", dict(**stamp, panels=panels, distinct_ids=len(seen),
                                         identities_sha256=digest(private)))
    return manifest(output)


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    try:
        prepare(args.scratch, args.sources, args.output, cache_only=args.cache_only)
    except FileNotFoundError as exc:
        if not args.cache_only or not str(exc).startswith("Need "):
            raise
        print(str(exc), flush=True)
        raise SystemExit(2)
