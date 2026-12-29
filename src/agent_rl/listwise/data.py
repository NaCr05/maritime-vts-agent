"""Reuse six full-day panels and publish only disjoint additions to the archive."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import HEADER, Record, _case_id, digest
from ..hierarchical.prepare import obtain
from ..preference import data as prior
from ..stream.data import Case
from ..stream.prepare import LENGTH
from ..world.data import BASE, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "listwise" / "cases"
TRAIN = prior.TRAIN
VALID = ("2026-05-22", prior.VALID[0])
DEV = TRAIN + VALID
REUSED = TRAIN + (VALID[1],)
# LFS object hashes at the same immutable revision as preference.
SHA = {
    "2026-05-22": "396b0de06f6a93d32497658865446c9da93908c049dbbfbfd8f7f05a7f73b4cb",
    "2026-05-25": "1d5dcbe00d64049a64c7b110f9ab1a7f26abf03b75955b0ad085adc9b1f0d1e5",
    "2026-05-26": "da4c7f086bca743145b3333de41cbee40ce412de6a9f58a48191b514a3cec19c",
    "2026-05-29": "cc5768cd8f934a3b0e78c47518b8356204d5252c1de847d7e49f818e9fefdbfc",
    "2026-05-31": "9e6ac16db1e6cdc37612154d7fe770895543dac7b607be19fe5d3254be0b02cb",
    "2026-06-02": "ed560af34a8e3c6d198a9120ddc425596cd6fa64423f0af15c685e5c8dac510d",
    "2026-06-04": "88b555ec68a3d7888f1203edfb082cdca930d40a3a4325b31bf49ae6bb74eaa0",
}
DAYS = tuple(SHA)[1:]
LIMIT = {VALID[0]: 900, **dict.fromkeys(DAYS, 1200)}
MIN_CASES = 80
PREVIOUS_IDS = 44279
EXCLUSIONS = "listwise-exclusions.json"


def archived():
    """All 29 earlier and 18 preference CSV digests, including the reused days."""
    return {**prior.archived(), **{d: digest(prior.DATA / f"{d}.csv") for d in prior.SHA}}


def recover(scratch, mirror=False):
    """Rebuild the preference selections under their original overlap rules."""
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / prior.EXCLUSIONS
    if not path.exists():
        identities, verified = prior.prior.recover(scratch, mirror)
        if verified != prior.archived():
            raise ValueError("Earlier reconstruction differs from the archive")
        _write(path, sorted(identities))
    seen = prior._historical(scratch)  # validates the fixed digest and 32,852 IDs
    dev = _read(prior.DATA / "dev.json")
    blind = _read(prior.DATA / "blind.json")
    verified = archived()
    if (dev["verified_previous"] != prior.archived() or dev["previous_ids"] != len(seen)
            or dev["exclusion_sha256"] != prior.EXCLUSION_SHA256
            or blind["dev_sha256"] != digest(prior.DATA / "dev.json")
            or blind["lock_sha256"] != digest(prior.DATA.parent / "lock.json")):
        raise ValueError("Preference provenance changed")
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for days, audit in ((prior.DEV, dev), (prior.DAYS, blind)):
            if days == prior.DAYS and len(seen) != blind["excluded_ids"]:
                raise ValueError("Historical overlap mismatch")
            chosen, panels = prior._select(scratch, folder, days, seen, mirror)
            if (panels != audit["panels"] or len(chosen) != audit["distinct_panel_ids"]
                    or any(panels[d]["csv_sha256"] != verified[d] for d in days)
                    or len(chosen & seen) != sum(p["historical_overlap"] for p in panels.values())):
                raise ValueError("Preference panel or overlap mismatch")
            if days == prior.DEV:
                _write(folder / prior.DEVELOPMENT, sorted(chosen))
                if digest(folder / prior.DEVELOPMENT) != dev["development_sha256"]:
                    raise ValueError("Preference development identities changed")
            seen.update(chosen)
    if len(seen) != PREVIOUS_IDS:
        raise ValueError("Incomplete prior exclusions")
    return seen, verified


def _candidates(scratch, day, mirror):
    from ..preference.ingest import read

    name = f"ais-{day}.parquet"
    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def panel(records, day, excluded, earlier, output):
    """Apply the original sampling key and order with the new per-day limits."""
    candidates = {v: row for v, *row in records}
    if len(candidates) != len(records) or excluded & earlier:
        raise ValueError("Duplicate vessel or overlapping exclusions")
    available = candidates.keys() - excluded - earlier
    if len(available) < MIN_CASES:
        raise ValueError(f"Too few distinct arrivals for {day}")

    def rank(vessel):
        return sha256(f"preference-v1:{day}:{vessel}".encode()).digest()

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
                 arrivals=dict(Counter(str(r.arrival) for r in rows)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 source_sha256=SHA[day], csv_sha256=digest(path), historical_overlap=len(set(chosen) & excluded))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    if day in REUSED:
        return prior.load(day, prior.DATA)
    if day not in SHA:
        raise ValueError("Unknown listwise panel date")
    dev = day == VALID[0]
    audit = _read(directory / ("dev.json" if dev else "blind.json"))
    panels = audit["panels"]
    if (set(panels) != set(DEV if dev else DAYS)
            or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]):
        raise ValueError("Incomplete listwise archive")
    path, info = directory / f"{day}.csv", panels[day]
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
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid zone or arrival tick")
            records.append(Record(case_id, zone, int(tick), minutes))
    n = len(records)
    if (n < MIN_CASES or n != info["selected"] or n != min(LIMIT[day], info["available"])
            or info["available"] + info["excluded_development"] + info["excluded_previous_days"]
            != info["candidates"] or info["historical_overlap"]
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or sum(LENGTH - r.minutes.count(".") for r in records) != info["observed_minutes"]
            or sum(info["regions"].values()) != n
            or Counter(str(r.arrival) for r in records) != info["arrivals"]
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Inconsistent or repeated records for {day}")
    return records


def _development(scratch, output):
    stamp = digest(output / "dev.json")
    lock = _read(output.parent / "lock.json")
    if lock.get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    from . import benchmark

    fits = lock.pop("fits", [])
    if (lock != benchmark.protocol(output.parent)
            or [(m["task"], m["seed"]) for m in fits]
            != [(t, s) for t in benchmark.TASKS for s in benchmark.SEEDS]):
        raise ValueError("Missing fits or changed protocol")
    benchmark.read_lock(output.parent)
    audit = _read(output / "dev.json")
    path = scratch / EXCLUSIONS
    if (audit["verified_previous"] != archived() or audit["previous_ids"] != PREVIOUS_IDS
            or digest(path) != audit["exclusion_sha256"]):
        raise ValueError("Changed archive or exclusions")
    ids = _read(path)
    if ids != sorted(set(ids)) or len(ids) != PREVIOUS_IDS + audit["panels"][VALID[0]]["selected"]:
        raise ValueError("Incomplete private exclusions")
    for day in DEV:
        load(day, output)
    return set(ids), stamp


def prepare(scratch, output, stage, mirror=False):
    if stage not in ("dev", "blind"):
        raise ValueError("Unknown stage")
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    manifest = output / f"{stage}.json"
    dev = stage == "dev"
    days = VALID[:1] if dev else DAYS
    private = scratch / EXCLUSIONS
    if (manifest.exists() or (dev and private.exists())
            or any((output / f"{d}.csv").exists() for d in (SHA if dev else days))):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if dev:
        excluded, verified = recover(scratch, mirror)
        old = _read(prior.DATA / "dev.json")["panels"]
        panels = {day: old[day] for day in REUSED}
        audit = dict(previous_ids=len(excluded), verified_previous=verified, reused=list(REUSED))
    else:
        excluded, stamp = _development(scratch, output)
        panels = {}
        audit = dict(dev_sha256=stamp, excluded_ids=len(excluded),
                     lock_sha256=digest(output.parent / "lock.json"))
    with TemporaryDirectory(dir=scratch) as tmp:
        selected = set()
        for day in days:
            records = _candidates(scratch, day, mirror)
            chosen, panels[day] = panel(records, day, excluded, selected, Path(tmp))
            selected.update(chosen)
            print(f"{day} selected {len(chosen)} from {len(records)}", flush=True)
        for day in days:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((Path(tmp) / f"{day}.csv").read_bytes())
    if dev:
        _write(private, sorted(excluded | selected))
        audit["exclusion_sha256"] = digest(private)
    _write(manifest, dict(base=BASE, **audit, panels=panels,
                          distinct_panel_ids=sum(p["selected"] for p in panels.values())))


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror)
