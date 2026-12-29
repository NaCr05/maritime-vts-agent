"""Reconstruct chronological training masks and append seven new complete AIS days."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import _case_id, digest
from ..hierarchical.prepare import obtain
from ..stream.data import Case
from ..traffic import data as parent
from ..world.data import BASE, _read, _write

DATA = Path(__file__).resolve().parents[3] / "docs" / "recurrent" / "cases"
TRAIN, VALID, DEV = parent.TRAIN, parent.VALID, parent.DEV
HISTORY = DEV + parent.DAYS
Record = parent.Record
EXCLUSIONS = "recurrent-history-ids.json"
TRAIN_IDS = "recurrent-training-ids.json"
MASKS = "train_masks.json"
# All unreferenced dates after the last traffic day in the pinned US archive.
SHA = {
    "2026-05-07": "712df0c2b4fb5fa2ec670cdbdfb95f308d3ecbf12e7236ecfef8d8208b9fc8e3",
    "2026-05-08": "54a65a691123f71a37b3644fcc28aabffc909cace9ccafe658977a41709bac65",
    "2026-05-11": "e4fc2b22e039f628a9313538080e941a1dd569e2e2ba31c1f340d976404449e0",
    "2026-05-12": "b5d252d8d5cd3a3523d792c24c13f18e6163bedf252ccb510ba9c8ab06f7ac72",
    "2026-05-14": "3d1bfd4fc68a388dbd7234a250a1ff4885e8ed8a56c852c7ecbbd52b970ffa0b",
    "2026-05-15": "94edfb8be67c99270c6b1ed83ba68557b8fa29b896f34e8e79df8eee6da56b5a",
    "2026-05-18": "fb8925d2dfe0ac183376261664a33bec6fd06a0ac96e07a6dc176a6771a477e4",
}
DAYS = tuple(SHA)


def _rank(day, vessel):
    return sha256(f"preference-v1:{day}:{vessel}".encode()).digest()


def _mask(records, day, earlier):
    order = sorted((r[0] for r in records), key=lambda v: _rank(day, v))
    return "".join("0" if v in earlier else "1" for v in order)


def _rebuild(day, scratch, earlier, folder, mirror):
    rows = parent._candidates(scratch, day, mirror)
    ids, info = parent.panel(rows, day, earlier, folder)
    previous = parent.DATA / ("dev.json" if day in DEV else "blind.json")
    if (info != _read(previous)["panels"][day] or
            info["csv_sha256"] != digest(parent.DATA / f"{day}.csv")):
        raise ValueError("Historical traffic changed")
    bits = _mask(rows, day, earlier)
    if bits.count("1") != len(ids - earlier):
        raise ValueError("Missing historical identities")
    earlier.update(ids)
    print("Rebuilt", day, len(rows), bits.count("1"), len(earlier), flush=True)
    return bits


def _manifest(directory):
    prior = _read(parent.DATA / "dev.json")
    previous = _read(parent.DATA / "blind.json")
    masks = _read(directory / MASKS)
    if set(masks) != set(TRAIN):
        raise ValueError("Incomplete training masks")
    for d in TRAIN:
        info = prior["panels"][d]
        if (not re.fullmatch("[01]+", masks[d]) or len(masks[d]) != info["candidates"]
                or masks[d].count("0") != info["repeats"]):
            raise ValueError("Invalid chronological training mask")
    return dict(base=BASE, train=list(TRAIN), validation=list(VALID), exclusions=list(HISTORY),
                previous_dev_sha256=digest(parent.DATA / "dev.json"),
                previous_blind_sha256=digest(parent.DATA / "blind.json"),
                masks_sha256=digest(directory / MASKS), distinct_ids=previous["distinct_ids"],
                identities_sha256=previous["identities_sha256"],
                train_seen=sum(bits.count("1") for bits in masks.values()),
                train_scored={day: bits.count("1") for day, bits in masks.items()})


def _check_dev(directory):
    actual = _read(directory / "dev.json")
    sha = actual["training_ids_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", sha) or actual != dict(_manifest(directory), training_ids_sha256=sha):
        raise ValueError("Development manifest changed")
    return actual


def _development(scratch, output, mirror):
    if any((output / name).exists() for name in (MASKS, "dev.json")):
        raise FileExistsError(output)
    seen = set()
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        masks = {day: _rebuild(day, scratch, seen, folder, mirror) for day in TRAIN}
        _write(folder / MASKS, masks)
        manifest = _manifest(folder)
        if manifest["train_seen"] != len(seen):
            raise ValueError("Inconsistent training support")
        _write(folder / TRAIN_IDS, sorted(seen))
        manifest["training_ids_sha256"] = digest(folder / TRAIN_IDS)
        (folder / TRAIN_IDS).replace(scratch / TRAIN_IDS)
        (folder / MASKS).replace(output / MASKS)
        _write(output / "dev.json", manifest)


def _read_ids(path, sha, n):
    if digest(path) != sha:
        raise ValueError("Private identity list changed")
    ids = _read(path)
    if ids != sorted(set(ids)) or len(ids) != n:
        raise ValueError("Wrong private identity list")
    return set(ids)


def _history(scratch, output, mirror):
    dev = _check_dev(output)
    path = scratch / EXCLUSIONS
    if path.exists():
        return _read_ids(path, dev["identities_sha256"], dev["distinct_ids"])
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        if (scratch / TRAIN_IDS).exists():
            seen = _read_ids(scratch / TRAIN_IDS, dev["training_ids_sha256"], dev["train_seen"])
        else:
            seen = set()
            for d in TRAIN:
                if _rebuild(d, scratch, seen, folder, mirror) != _read(output / MASKS)[d]:
                    raise ValueError("Training identities no longer match")
        for days, name in ((VALID, "dev"), (parent.DAYS, "blind")):
            for day in days:
                _rebuild(day, scratch, seen, folder, mirror)
            check = _read(parent.DATA / f"{name}.json")
            stamp = folder / f"{name}-ids.json"
            _write(stamp, sorted(seen))
            _read_ids(stamp, check["identities_sha256"], check["distinct_ids"])
        stamp.replace(path)
    return seen


def _candidates(scratch, day, mirror):
    from ..preference.ingest import read

    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    name = f"ais-{day}.parquet"
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def panel(records, day, seen, directory):
    values = {v: row for v, *row in records}
    if day not in DAYS or not values or len(values) != len(records):
        raise ValueError("Unknown day, empty roster or duplicate vessel")
    order = sorted(values, key=lambda v: _rank(day, v))
    rows = [Record(_case_id(day, i), *values[v][:3], v not in seen) for i, v in enumerate(order, 1)]
    rows.sort(key=lambda r: (r.arrival, r.case_id))
    path = directory / f"{day}.csv"
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(parent.HEADER)
        for r in rows:
            Case(r.case_id, r.minutes)
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes, int(r.scored)))
    ids = set(values)
    info = dict(**parent._counts(rows), previous=len(seen), repeats=len(ids & seen),
                regions=dict(Counter(r[3] for r in values.values())),
                source_sha256=SHA[day], csv_sha256=digest(path))
    return ids, info


def read_panel(path, day, info):
    if info["source_sha256"] != SHA[day] or digest(path) != info["csv_sha256"]:
        raise ValueError("Changed blind traffic checksum")
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != parent.HEADER:
            raise ValueError("Unexpected traffic header")
        for ident, zone, tick, minutes, flag in reader:
            Case(ident, minutes)
            if (flag not in ("0", "1") or not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid mask, zone or arrival")
            rows.append(Record(ident, zone, int(tick), minutes, flag == "1"))
    if (not rows or any(info[k] != v for k, v in parent._counts(rows).items())
            or sum(info["regions"].values()) != len(rows)
            or rows != sorted(rows, key=lambda r: (r.arrival, r.case_id))
            or {r.case_id for r in rows} != {_case_id(day, i) for i in range(1, len(rows) + 1)}):
        raise ValueError("Invalid fleet counts or order")
    return rows


def _check_blind(directory, dev):
    audit = _read(directory / "blind.json")
    if (audit["base"] != BASE or audit["dev_sha256"] != digest(directory / "dev.json")
            or audit["lock_sha256"] != digest(directory.parent / "lock.json")
            or set(audit["panels"]) != set(DAYS) or audit["excluded_ids"] != dev["distinct_ids"]
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Wrong cohort or freeze")
    n = dev["distinct_ids"]
    for day in DAYS:
        p = audit["panels"][day]
        if (p["previous"] != n or p["candidates"] <= 0 or p["source_sha256"] != SHA[day]
                or not 0 <= p["repeats"] <= min(n, p["candidates"])
                or p["scored"] != p["candidates"] - p["repeats"]):
            raise ValueError("Inconsistent blind identity accounting")
        n += p["scored"]
    if n != audit["distinct_ids"]:
        raise ValueError("Changed blind population")
    return audit


def load(day, directory=DATA):
    if day not in DEV + DAYS:
        raise ValueError("Unknown recurrent date")
    dev = _check_dev(directory)
    if day in DEV:
        rows = parent.load(day)
        if day in TRAIN:
            masks = _read(directory / MASKS)[day]
            lookup = {_case_id(day, i): c == "1" for i, c in enumerate(masks, 1)}
            return [replace(r, scored=lookup[r.case_id]) for r in rows]
        return rows
    info = _check_blind(directory, dev)["panels"][day]
    return read_panel(directory / f"{day}.csv", day, info)


def _blind(scratch, output, mirror):
    from . import benchmark

    if (output / "blind.json").exists() or any((output / f"{d}.csv").exists() for d in DAYS):
        raise FileExistsError(output)
    lock = output.parent / "lock.json"
    dev = _check_dev(output)
    stamp = digest(output / "dev.json")
    if _read(lock).get("dev_sha256") != stamp:
        raise ValueError("Development manifest not frozen")
    benchmark.read_lock(output.parent)
    for day in DEV:
        load(day, output)
    seen = _history(scratch, output, mirror)
    excluded = len(seen)
    panels = {}
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for day in DAYS:
            ids, info = panel(_candidates(scratch, day, mirror), day, seen, folder)
            read_panel(folder / f"{day}.csv", day, info)
            panels[day] = info
            seen.update(ids)
            print("Recurrent", day, info["candidates"], info["scored"], flush=True)
        _write(folder / EXCLUSIONS, sorted(seen))
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((folder / f"{day}.csv").read_bytes())
        _write(output / "blind.json", dict(base=BASE, panels=panels, excluded_ids=excluded,
              distinct_ids=len(seen), identities_sha256=digest(folder / EXCLUSIONS),
              lock_sha256=digest(lock), dev_sha256=stamp))
    _check_blind(output, dev)


def prepare(scratch, output, stage, mirror=False):
    if stage not in ("dev", "history", "blind") or scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Use separate private storage and a valid stage")
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if stage == "dev":
        _development(scratch, output, mirror)
    elif stage == "history":
        _history(scratch, output, mirror)
    else:
        _blind(scratch, output, mirror)


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "history", "blind"), required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror)
