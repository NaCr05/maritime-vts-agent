"""Reconstruct prior identities, then admit six unused retrospective full days."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import HEADER, Record, _case_id, digest
from ..fleet import prepare as fleet
from ..hierarchical.prepare import cleaned, obtain
from ..listwise import data as prior
from ..stream import data as stream
from ..stream.prepare import DATES, LENGTH, _assemble
from ..world.data import BASE, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "asymmetric" / "cases"
TRAIN, VALID, DEV = prior.TRAIN, prior.VALID, prior.DEV
PREVIOUS_IDS = 46259
EXCLUSIONS = "asymmetric-exclusions.json"
BLIND_IDS = "asymmetric-blind.json"
# LFS SHA-256 values at the fixed revision in BASE. One weekday and one weekend
# day in each month. These holdouts precede the May development period.
SHA = {
    "2026-02-11": "461fc58e34609c549c40fb59c158126e97c83f2a3841574d51342b5341c62f28",
    "2026-02-22": "8db413656c13d02dd0a3934f2872b8ac4b54eb38f9a6a9c866b58c446edc7856",
    "2026-03-03": "fbffe7190c35e63d382f311610e8eb818688ee764abd3525851d011688b12df4",
    "2026-03-21": "ab57e3c6ebccb845d53c0e7a53f2c1af5eaba148e229899cecd9ea7ff84dcb4b",
    "2026-04-09": "34e5dea03209d66db2674a66b1f6b78b8d0168f04c74e7f6f4f6d73e4c2e4967",
    "2026-04-26": "baf305e260981882ab748fee8254d06a2fd2bd8da0691f84c26b45b3d7baeb3c",
}
DAYS = tuple(SHA)


def archived():
    """Published selections from the 54-day full-day lineage."""
    return {**prior.archived(), **{d: digest(prior.DATA / f"{d}.csv") for d in prior.SHA}}


def recover(scratch, mirror=False):
    """Match the previous new validation day and all six blind CSVs exactly."""
    seen, verified = prior.recover(scratch, mirror)
    dev = _read(prior.DATA / "dev.json")
    blind = _read(prior.DATA / "blind.json")
    if (verified != prior.archived() or verified != dev["verified_previous"]
            or dev["previous_ids"] != len(seen) or dev["reused"] != list(prior.REUSED)
            or blind["dev_sha256"] != digest(prior.DATA / "dev.json")
            or blind["lock_sha256"] != digest(prior.DATA.parent / "lock.json")):
        raise ValueError("Inconsistent previous archive")
    published = archived()
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for days, audit in ((prior.VALID[:1], dev), (prior.DAYS, blind)):
            if audit is blind and blind["excluded_ids"] != len(seen):
                raise ValueError("Unexpected listwise exclusions")
            selected = set()
            for day in days:
                records = prior._candidates(scratch, day, mirror)
                chosen, info = prior.panel(records, day, seen, selected, folder)
                if (info != audit["panels"][day] or info["csv_sha256"] != published[day]
                        or chosen & (selected | seen)):
                    raise ValueError(f"Listwise selection changed on {day}")
                selected.update(chosen)
            seen.update(selected)
            if audit is dev:
                _write(folder / prior.EXCLUSIONS, sorted(seen))
                if digest(folder / prior.EXCLUSIONS) != dev["exclusion_sha256"]:
                    raise ValueError("Changed listwise development identities")
            elif len(selected) != blind["distinct_panel_ids"]:
                raise ValueError("Incomplete listwise evaluation")
    if len(seen) != PREVIOUS_IDS:
        raise ValueError("Missing historical identities")
    return seen, published


def _auxiliary_files():
    return {f"{folder}/{name}": digest(DATA.parents[1] / folder / "cases" / name)
            for folder, parts in (("stream", stream.SIZES), ("fleet", fleet.DAYS))
            for name in ["audit.json", *(f"{d}.csv" for d in parts)]}


def _auxiliary(scratch, mirror):
    """Exclude stream and fleet panels. Their identity sets can overlap."""
    source = _read(fleet.SOURCES / "sources.json")["cleaned"]
    source["files"].update(fleet.FILES)
    if mirror:
        source["base"] = source["base"].replace("huggingface.co", "hf-mirror.com")

    def spans(season):
        dates = DATES[season]
        return _assemble((cleaned(scratch, source, (d,)) for d in dates), dates[0])

    public = stream.load()
    january = fleet.january_ids(spans("january"), public)
    pool = {v: trace for v, region, _, trace in spans("june") if region == "east_gulf"}
    summer = sorted(pool.keys() - january, key=stream._rank)[:len(public["summer"])]
    for v, row in zip(summer, public["summer"], strict=True):
        if "".join(map(stream.encode, pool[v])) != row.minutes:
            raise ValueError("Changed summer stream selection")
    earlier = set()
    cases = DATA.parents[1] / "fleet" / "cases"
    audit = _read(cases / "audit.json")
    with TemporaryDirectory(dir=scratch) as tmp:
        for day in fleet.DAYS:
            frame = cleaned(scratch, source, (day,))
            chosen, info = fleet.panel(fleet.daily(frame, day), day, january, earlier, Path(tmp))
            if (dict(rows=len(frame), **info) != audit["panels"][day]
                    or info["csv_sha256"] != digest(cases / f"{day}.csv")):
                raise ValueError(f"Fleet selection changed on {day}")
            earlier.update(chosen)
            del frame
    return january.union(summer), earlier


def _dev(verified, excluded, aux_count):
    return dict(verified_previous=verified, previous_ids=PREVIOUS_IDS,
                auxiliary_files=_auxiliary_files(), stream_ids=sum(stream.SIZES.values()),
                fleet_ids=fleet.PER_DAY * len(fleet.DAYS), distinct_auxiliary=aux_count,
                excluded_ids=excluded, reused=list(DEV),
                prior_lock_sha256=digest(prior.DATA.parent / "lock.json"))


def _check_dev(output):
    """Verify public fingerprints without loading a scheduler or any blind input."""
    audit = _read(output / "dev.json")
    n, a = audit["excluded_ids"], audit["distinct_auxiliary"]
    expected = _dev(archived(), n, a)
    if (not max(expected["stream_ids"], expected["fleet_ids"]) <= a <=
            expected["stream_ids"] + expected["fleet_ids"]
            or not PREVIOUS_IDS <= n <= PREVIOUS_IDS + a
            or not re.fullmatch("[0-9a-f]{64}", audit["exclusion_sha256"])
            or audit != dict(expected, exclusion_sha256=audit["exclusion_sha256"])):
        raise ValueError("Inconsistent full-day or auxiliary archive")
    for day in DEV:
        load(day, output)
    return audit


def _candidates(scratch, day, mirror):
    from ..preference.ingest import read

    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    name = f"ais-{day}.parquet"
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def panel(records, day, excluded, earlier, output, *, source_sha=None):
    """Keep all eligible identities, in the original identity-based tie order."""
    candidates = {v: row for v, *row in records}
    if len(candidates) != len(records) or excluded & earlier:
        raise ValueError("Duplicate vessel or overlapping exclusions")
    available = candidates.keys() - excluded - earlier
    if not available:
        raise ValueError(f"No distinct arrivals for {day}")
    order = sorted(available, key=lambda v: sha256(f"preference-v1:{day}:{v}".encode()).digest())
    rows = [Record(_case_id(day, i), *candidates[v][:3]) for i, v in enumerate(order, 1)]
    path = output / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for r in sorted(rows, key=lambda x: (x.arrival, x.case_id)):
            stream.Case(r.case_id, r.minutes)
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes))
    stats = dict(candidates=len(candidates), excluded_development=len(candidates.keys() & excluded),
                 excluded_previous_days=len(candidates.keys() & earlier), available=len(available),
                 selected=len(rows), zones=dict(Counter(r.zone for r in rows)),
                 regions=dict(Counter(candidates[v][3] for v in order)),
                 arrivals=dict(Counter(str(r.arrival) for r in rows)),
                 observed_minutes=sum(LENGTH - r.minutes.count(".") for r in rows),
                 source_sha256=source_sha if source_sha is not None else SHA[day],
                 csv_sha256=digest(path), historical_overlap=0)
    return available, stats


def load(day, directory=DATA) -> list[Record]:
    if day in DEV:
        return prior.load(day, prior.DATA)
    if day not in SHA:
        raise ValueError("Unknown retrospective date")
    audit = _read(directory / "blind.json")
    panels = audit["panels"]
    if (set(panels) != set(DAYS)
            or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]
            or audit["lock_sha256"] != digest(directory.parent / "lock.json")
            or audit["dev_sha256"] != digest(directory / "dev.json")
            or audit["excluded_ids"] != _read(directory / "dev.json")["excluded_ids"]
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Inconsistent retrospective archive")
    return read_panel(directory / f"{day}.csv", day, panels[day], SHA[day])


def read_panel(path, day, info, expected_sha):
    """Check one anonymous dispatch roster against its source and selection audit."""
    if digest(path) != info["csv_sha256"] or expected_sha != info["source_sha256"]:
        raise ValueError(f"Panel checksum mismatch for {day}")
    records = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("Invalid panel header")
        for case_id, zone, tick, minutes in reader:
            stream.Case(case_id, minutes)
            if (not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid zone or arrival tick")
            records.append(Record(case_id, zone, int(tick), minutes))
    n = len(records)
    if (not n or n != info["selected"] or n != info["available"]
            or n + info["excluded_development"] + info["excluded_previous_days"] != info["candidates"]
            or info["historical_overlap"]
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or sum(LENGTH - r.minutes.count(".") for r in records) != info["observed_minutes"]
            or sum(info["regions"].values()) != n
            or Counter(str(r.arrival) for r in records) != info["arrivals"]
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Inconsistent or repeated records for {day}")
    return records


def _development(scratch, output):
    from . import benchmark

    stamp = digest(output / "dev.json")
    if _read(output.parent / "lock.json").get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    benchmark.read_lock(output.parent)
    audit = _check_dev(output)
    path = scratch / EXCLUSIONS
    if digest(path) != audit["exclusion_sha256"]:
        raise ValueError("Modified exclusion file")
    ids = _read(path)
    if ids != sorted(set(ids)) or len(ids) != audit["excluded_ids"]:
        raise ValueError("Incomplete private exclusions")
    return set(ids), stamp


def prepare(scratch, output, stage, mirror=False, *, save_ids=False):
    if stage not in ("dev", "blind") or (stage == "dev" and save_ids):
        raise ValueError("Unexpected stage or identity export")
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    manifest = output / f"{stage}.json"
    if (manifest.exists() or (stage == "dev" and (scratch / EXCLUSIONS).exists())
            or (save_ids and (scratch / BLIND_IDS).exists())
            or any((output / f"{d}.csv").exists() for d in DAYS)):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if stage == "dev":
        seen, verified = recover(scratch, mirror)
        stream_ids, fleet_ids = _auxiliary(scratch, mirror)
        if len(stream_ids) != sum(stream.SIZES.values()) or len(fleet_ids) != fleet.PER_DAY * len(fleet.DAYS):
            raise ValueError("Incomplete auxiliary exclusions")
        auxiliary = stream_ids | fleet_ids
        ids = seen | auxiliary
        _write(scratch / EXCLUSIONS, sorted(ids))
        _write(manifest, dict(_dev(verified, len(ids), len(auxiliary)),
                              exclusion_sha256=digest(scratch / EXCLUSIONS)))
        return

    excluded, stamp = _development(scratch, output)
    lock = digest(output.parent / "lock.json")
    selected, panels = set(), {}
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for day in DAYS:
            chosen, panels[day] = panel(_candidates(scratch, day, mirror), day, excluded, selected, folder)
            selected.update(chosen)
            print(f"{day} selected {len(chosen)}", flush=True)
        _write(folder / BLIND_IDS, sorted(selected))
        if save_ids:
            _write(scratch / BLIND_IDS, sorted(selected))
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((folder / f"{day}.csv").read_bytes())
        _write(manifest, dict(base=BASE, dev_sha256=stamp, lock_sha256=lock, excluded_ids=len(excluded),
                              identities_sha256=digest(folder / BLIND_IDS), panels=panels,
                              distinct_panel_ids=len(selected)))


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--save-ids", action="store_true",
                        help="Retain sorted blind identifiers only in the private scratch directory")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror, save_ids=args.save_ids)
