"""Replay the complete admission stream and only mark previously unseen vessels for scoring."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import Record as Window, _case_id, digest
from ..hierarchical.prepare import obtain
from ..stream.data import Case
from ..world.data import BASE, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "traffic" / "cases"
HEADER = ["case_id", "zone", "arrival", "minutes", "scored"]
EXCLUSIONS = "traffic-dev-ids.json"
# SHA-256 of full Parquet objects, not the Git LFS pointer files.
SHA = {
    "2026-01-14": "deffb2195230e51b1481fdc4fc452ab13f8f4707c3753bc08395b400f4cefdde",
    "2026-01-24": "3ef8b53d426974ac10697f1657ede47f87c7f01028415352703e874687f6331b",
    "2026-02-03": "6bd8d757ef1e2508459b02de9f6cabe4ee7961cebca1a6173794014c21c8637a",
    "2026-02-08": "a80243a20fe197d3fc69172af9b27d1697a003c85ea79ac2e07b624d538a078f",
    "2026-02-11": "461fc58e34609c549c40fb59c158126e97c83f2a3841574d51342b5341c62f28",
    "2026-02-22": "8db413656c13d02dd0a3934f2872b8ac4b54eb38f9a6a9c866b58c446edc7856",
    "2026-03-03": "fbffe7190c35e63d382f311610e8eb818688ee764abd3525851d011688b12df4",
    "2026-03-21": "ab57e3c6ebccb845d53c0e7a53f2c1af5eaba148e229899cecd9ea7ff84dcb4b",
    "2026-03-25": "4e6d4c34d90cf1bc2476fffca3e2b576050416aa382a460181e46472daf7dfb4",
    "2026-03-29": "cfcab4800787c907ecace2e1707076f454503e138a791596f0ee07a2f0cb284f",
    "2026-04-14": "1b7dc422d5653c7e5391447b23aaf5018441ab36815fa815a43133e2a74da785",
    "2026-04-25": "dbd787bba6a22dcfe660925e32d004e59e9fea1bbfee4bb6f38e50d3b5925ffb",
    "2026-05-03": "ab516e238baf9cb42c6a249659b6a01a3dbf720059852523da694ef40fadc385",
    "2026-05-05": "46b7fc2861ac57cd43915a7c5c0362ee236bf7e975c9d33051928be6d8ecf136",
}
TRAIN, VALID, DAYS = tuple(SHA)[:6], tuple(SHA)[6:8], tuple(SHA)[8:]
DEV = TRAIN + VALID


@dataclass(frozen=True)
class Record(Window):
    scored: bool  # Evaluation metadata only. Never a policy input or a resource priority.


def _candidates(scratch, day, mirror):
    from ..preference.ingest import read

    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    name = f"ais-{day}.parquet"
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def _counts(rows):
    return dict(candidates=len(rows), scored=sum(r.scored for r in rows),
                arrivals=dict(Counter(str(r.arrival) for r in rows)),
                zones=dict(Counter(r.zone for r in rows)),
                observed_minutes=sum(80 - r.minutes.count(".") for r in rows))


def panel(records, day, seen, output):
    """An identity mask never changes membership, rank, case IDs, or arrival order."""
    candidates = {v: row for v, *row in records}
    if day not in SHA or not records or len(candidates) != len(records):
        raise ValueError("Unknown date, empty roster or duplicate vessel")
    order = sorted(candidates, key=lambda v: sha256(f"preference-v1:{day}:{v}".encode()).digest())
    rows = [Record(_case_id(day, i), *candidates[v][:3], day in TRAIN or v not in seen)
            for i, v in enumerate(order, 1)]
    rows.sort(key=lambda r: (r.arrival, r.case_id))
    path = output / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for r in rows:
            Case(r.case_id, r.minutes)
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes, int(r.scored)))
    ids = set(candidates)
    info = dict(**_counts(rows), regions=dict(Counter(r[3] for r in candidates.values())),
                previous=len(seen), repeats=len(ids & seen), csv_sha256=digest(path),
                source_sha256=SHA[day])
    return ids, info


def read_panel(path, day, info):
    if digest(path) != info["csv_sha256"] or info["source_sha256"] != SHA[day]:
        raise ValueError("Changed traffic or source checksum")
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("Unexpected traffic header")
        for ident, zone, tick, trace, flag in reader:
            Case(ident, trace)
            if (flag not in ("0", "1") or not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid mask, zone or arrival")
            rows.append(Record(ident, zone, int(tick), trace, flag == "1"))
    if (not rows or any(info[k] != v for k, v in _counts(rows).items())
            or sum(info["regions"].values()) != len(rows)
            or rows != sorted(rows, key=lambda r: (r.arrival, r.case_id))
            or {r.case_id for r in rows} != {_case_id(day, i) for i in range(1, len(rows) + 1)}):
        raise ValueError("Invalid fleet counts or order")
    return rows


def _check_audit(audit, days, initial):
    panels = audit["panels"]
    if (audit["base"] != BASE or set(panels) != set(days)
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Changed traffic cohort")
    prior = initial
    for day in days:
        m = panels[day]
        n, repeat = m["candidates"], m["repeats"]
        if (n <= 0 or m["previous"] != prior or not 0 <= repeat <= min(prior, n)
                or m["scored"] != (n if day in TRAIN else n - repeat)
                or m["source_sha256"] != SHA[day]):
            raise ValueError("Changed identity mask or source")
        prior += n - repeat
    if prior != audit["distinct_ids"]:
        raise ValueError("Changed identity accounting")


def load(day, directory=DATA):
    if day not in SHA:
        raise ValueError("Unknown traffic date")
    dev = _read(directory / "dev.json")
    _check_audit(dev, DEV, 0)
    audit = dev
    if day in DAYS:
        audit = _read(directory / "blind.json")
        if (audit["dev_sha256"] != digest(directory / "dev.json")
                or audit["lock_sha256"] != digest(directory.parent / "lock.json")):
            raise ValueError("Blind roster belongs to another freeze")
        _check_audit(audit, DAYS, dev["distinct_ids"])
    return read_panel(directory / f"{day}.csv", day, audit["panels"][day])


def _frozen(scratch, output):
    from . import benchmark

    lock = output.parent / "lock.json"
    stamp = digest(output / "dev.json")
    if _read(lock).get("dev_sha256") != stamp:
        raise ValueError("Development manifest not frozen")
    benchmark.read_lock(output.parent)
    dev = _read(output / "dev.json")
    _check_audit(dev, DEV, 0)
    for day in DEV:
        load(day, output)
    path = scratch / EXCLUSIONS
    if digest(path) != dev["identities_sha256"]:
        raise ValueError("Changed private development identities")
    ids = _read(path)
    if ids != sorted(set(ids)) or len(ids) != dev["distinct_ids"]:
        raise ValueError("Missing development identities")
    return set(ids), dict(lock_sha256=digest(lock), dev_sha256=stamp)


def prepare(scratch, output, stage, mirror=False):
    """A blind run may download inputs only after validating the entire freeze."""
    if stage not in ("dev", "blind") or scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Expected separate private storage and a valid stage")
    days = DEV if stage == "dev" else DAYS
    manifest = output / f"{stage}.json"
    if (manifest.exists() or any((output / f"{d}.csv").exists() for d in days)
            or stage == "dev" and (scratch / EXCLUSIONS).exists()):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    seen, freeze = _frozen(scratch, output) if stage == "blind" else (set(), {})
    panels, initial = {}, len(seen)
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for day in days:
            rows = _candidates(scratch, day, mirror)
            ids, info = panel(rows, day, seen, folder)
            read_panel(folder / f"{day}.csv", day, info)
            panels[day] = info
            seen.update(ids)
            print("Traffic", day, info["candidates"], "scored", info["scored"], flush=True)
        path = folder / EXCLUSIONS
        _write(path, sorted(seen))
        audit = dict(base=BASE, panels=panels, identities_sha256=digest(path),
                     distinct_ids=len(seen), **freeze)
        _check_audit(audit, days, initial)
        if stage == "dev":
            path.replace(scratch / EXCLUSIONS)
        for d in days:
            with (output / f"{d}.csv").open("xb") as f:
                f.write((folder / f"{d}.csv").read_bytes())
        _write(manifest, audit)


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror)
