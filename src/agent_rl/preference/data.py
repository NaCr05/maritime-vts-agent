"""Prepare disjoint full-day AIS panels before and after a policy freeze."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import HEADER, Record, _case_id, digest
from ..exchange import data as prior
from ..hierarchical.prepare import obtain
from ..stream.data import Case
from ..stream.prepare import LENGTH
from ..world.data import BASE, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "preference" / "cases"
# Reuse only the pre-exchange identity reconstruction, not exchange policies
# or its subsequent selection. The private file never enters the release.
PREVIOUS_IDS = 32852
EXCLUSION_SHA256 = "f9000f68aee7439bdfb662f5a4c37d24d7626b948addd4df189f524028f2c0de"
EXCLUSIONS = prior.EXCLUSIONS
DEVELOPMENT = "preference-development.json"
MIN_CASES = 100
# Raw Parquet LFS hashes at the fixed BigRatz/ais-2026-clean revision in BASE.
SHA = {
  "2026-05-06": "45424e3f3c22a5f633b83e7d7f33435ea31f79687b7a3cab6d58f2149d077b83",
  "2026-05-10": "c134a758586397afd0deb9895db3ce9710cea7a48bbef033fee2c4f026ddb319",
  "2026-05-13": "455f0f0c18ef7224d5647950274f463103bb642137f782ae89e93a7336d4c410",
  "2026-05-17": "c667a859ca9c0e8181416003e91269a4233ac691309ebe62ecd5e83901311b8a",
  "2026-05-20": "c835461fc278142574e344c88279fd98166833a45763bfe3c3aacd6f6714a80a",
  "2026-05-24": "d3a79112f932e5c680057f1f000d2667bc054a039c8ab20f812d67b021919b6c",
  "2026-05-28": "df24d66edafa70c35aa7fe00f3a395aef2eaed9b721ec00063fd6d688a53a5d7",
  "2026-06-01": "b4179b4cb4882e05bfae270eadc82e13458129b9f5eb93f2b7c9b73c1719d4fa",
  "2026-06-03": "0cf1959d4c478de3507768bed4b27639551ab1a6a591e95fb5c03d62e078f08a",
  "2026-06-06": "4efa46774fce1087bb8ebc6a65e19c9bd13e01ef9d84122b541ea72aa479ef2b",
  "2026-06-07": "9807d3303993c21d3e498862e6ec7a821328689735967eb3b89083bc33b6d9e9",
  "2026-06-10": "55cf6fae016bf59ac82b0115e45035aa7785dedd169a1f1b8544149ca0bd3dc9",
  "2026-06-12": "b6cb8b508725438f5e6e2b53e2ad2c8232a98f2d8988b28f2791e02386923576",
  "2026-06-13": "96c5de40bf2c75c3eb53280861b674ca27259f427319a9cf8d70e0ab1e49962f",
  "2026-06-15": "3c9df53fdfff0aa63d0b6e3e69874347c93775318d1421f6a719640913c84ad9",
  "2026-06-20": "aa94c3c6924f07712b913e86d3c755289f81d7478dbf868432f1a30dee55747a",
  "2026-06-21": "15e88fe18d1e6f3806b8a3b8c87da17c5be06f01fa3beed30b02b8cb2362f2f7",
  "2026-06-24": "ff5852ec5fec36704368640f014312f07e341f5813f0c01411f55c8f965be5dc"
}
TRAIN = tuple(SHA)[:5]
VALID = tuple(SHA)[5:7]
DEV = TRAIN + VALID
DAYS = tuple(SHA)[7:]
LIMIT = {d: 1800 if d in TRAIN else 900 if d in VALID else 1200 for d in SHA}


def archived():
    """Digests of the historical selections up to and including credit."""
    return prior.archived()


def _historical(scratch):
    path = scratch / EXCLUSIONS
    audit = _read(prior.DATA / "dev.json")
    if (audit["exclusion_sha256"] != EXCLUSION_SHA256 or digest(path) != EXCLUSION_SHA256
            or audit["previous_ids"] != PREVIOUS_IDS):
        raise ValueError("Changed historical exclusions")
    ids = _read(path)
    if len(ids) != PREVIOUS_IDS or ids != sorted(set(ids)):
        raise ValueError("Incomplete historical exclusions")
    return set(ids)


def panel(records, day, excluded, earlier, output):
    """Rank by identity only, independent of screening and prediction labels."""
    candidates = {v: row for v, *row in records}
    if len(candidates) != len(records) or excluded & earlier:
        raise ValueError("Duplicate vessel or overlapping exclusion sets")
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
                 source_sha256=SHA[day], csv_sha256=digest(path))
    return set(chosen), stats


def load(day, directory=DATA) -> list[Record]:
    """Verify the complete stage and this day's pseudonymous roster."""
    if day not in SHA:
        raise ValueError("Unknown preference panel date")
    path = directory / f"{day}.csv"
    dev = day in DEV
    audit = _read(directory / ("dev.json" if dev else "blind.json"))
    panels = audit["panels"]
    if (set(panels) != set(DEV if dev else DAYS)
            or sum(p["selected"] for p in panels.values()) != audit["distinct_panel_ids"]):
        raise ValueError("Incomplete preference archive")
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
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid zone or arrival tick")
            records.append(Record(case_id, zone, int(tick), minutes))
    n = len(records)
    if (n < MIN_CASES or n != info["selected"] or n != min(LIMIT[day], info["available"])
            or info["available"] + info["excluded_development"] + info["excluded_previous_days"]
            != info["candidates"]
            or (day not in TRAIN and info["historical_overlap"] != 0)
            or {r.case_id for r in records} != {_case_id(day, i) for i in range(1, n + 1)}
            or records != sorted(records, key=lambda r: (r.arrival, r.case_id))
            or sum(LENGTH - r.minutes.count(".") for r in records) != info["observed_minutes"]
            or sum(info["regions"].values()) != n
            or Counter(str(r.arrival) for r in records) != info["arrivals"]
            or Counter(r.zone for r in records) != info["zones"]):
        raise ValueError(f"Inconsistent or repeated records for {day}")
    return records


def _candidates(scratch, day, mirror):
    from .ingest import read

    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    name = f"ais-{day}.parquet"
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def _select(scratch, output, days, historical, mirror=False):
    earlier, panels = set(), {}
    for day in days:
        records = _candidates(scratch, day, mirror)
        # Historical overlap is permitted only in the five training panels.
        ban = set() if day in TRAIN else historical - earlier
        chosen, info = panel(records, day, ban, earlier, output)
        panels[day] = dict(**info, historical_overlap=len(chosen & historical))
        earlier.update(chosen)
        print(f"{day} selected {len(chosen)} from {len(records)}", flush=True)
    return earlier, panels


def _development(scratch, output):
    """Check the locked protocol and both private ID files before any blind read."""
    stamp = digest(output / "dev.json")
    lock = _read(output.parent / "lock.json")
    if lock.get("dev_sha256") != stamp:
        raise ValueError("Development data differs from freeze")
    from . import benchmark

    fits = lock.pop("fits", [])
    if (lock != benchmark.protocol(output.parent)
            or [(m["task"], m["seed"]) for m in fits]
            != [(t, s) for t in benchmark.TASKS for s in benchmark.SEEDS]):
        raise ValueError("Missing fits or protocol changed before blind release")
    audit = _read(output / "dev.json")
    if (audit["verified_previous"] != archived() or audit["previous_ids"] != PREVIOUS_IDS
            or audit["exclusion_sha256"] != EXCLUSION_SHA256):
        raise ValueError("Previous selections changed")
    old = _historical(scratch)
    path = scratch / DEVELOPMENT
    if digest(path) != audit["development_sha256"]:
        raise ValueError("Development exclusions changed")
    new = _read(path)
    if new != sorted(set(new)) or len(new) != audit["distinct_panel_ids"]:
        raise ValueError("Incomplete development exclusions")
    for day in DEV:
        load(day, output)
    return old | set(new), stamp


def _check(scratch, output, stage):
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch must be outside the published panels")
    if (output / f"{stage}.json").exists() or any(
            (output / f"{day}.csv").exists() for day in (SHA if stage == "dev" else DAYS)):
        raise FileExistsError(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)


def _publish(scratch, output, days, excluded, mirror):
    # A short or corrupt late day must not leave earlier dates half-published.
    with TemporaryDirectory(dir=scratch) as temp:
        stage = Path(temp)
        selected, panels = _select(scratch, stage, days, excluded, mirror)
        for day in days:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((stage / f"{day}.csv").read_bytes())
    return selected, panels


def develop(scratch, output, verified, *, mirror=False):
    _check(scratch, output, "dev")
    if verified != archived():
        raise ValueError("Changed historical archive")
    dev = scratch / DEVELOPMENT
    if dev.exists():
        raise FileExistsError(dev)
    old = _historical(scratch)
    chosen, panels = _publish(scratch, output, DEV, old, mirror)
    _write(dev, sorted(chosen))
    _write(output / "dev.json", dict(base=BASE, verified_previous=verified,
                                     previous_ids=len(old), exclusion_sha256=EXCLUSION_SHA256,
                                     development_sha256=digest(dev), panels=panels,
                                     distinct_panel_ids=len(chosen)))


def prepare(scratch, output, stage, *, mirror=False):
    if stage not in ("dev", "blind"):
        raise ValueError("Unknown stage")
    _check(scratch, output, stage)
    if stage == "dev":
        path = scratch / EXCLUSIONS
        if path.exists():
            verified = archived()
        else:
            excluded, verified = prior.recover(scratch, mirror)
            _write(path, sorted(excluded))
        develop(scratch, output, verified, mirror=mirror)
        return

    excluded, stamp = _development(scratch, output)
    chosen, panels = _publish(scratch, output, DAYS, excluded, mirror)
    _write(output / "blind.json", dict(base=BASE, dev_sha256=stamp, excluded_ids=len(excluded),
                                       lock_sha256=digest(output.parent / "lock.json"),
                                       panels=panels, distinct_panel_ids=len(chosen)))


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", choices=("dev", "blind"), required=True)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com for uncached files")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, mirror=args.mirror)
