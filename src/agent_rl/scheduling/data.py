"""Admit a chronological seven-day policy gate followed by ten new full UTC days."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..concurrent.data import _case_id, digest
from ..hierarchical.prepare import obtain
from ..recurrent import data as prior
from ..stream.data import Case
from ..traffic import data as traffic
from ..world.data import BASE, _read, _write
from . import history

DATA = Path(__file__).resolve().parents[3] / "docs" / "scheduling" / "cases"
EXCLUSIONS = "scheduling-gate-ids.json"
# Full BigRatz NOAA Parquet checksums at the revision pinned by BASE.
SHA = {
    "2026-03-22": "dfc1246a29e3f61a9eeee4e853fefba4a0a638d2ec9e5f28e36879c7a5e3397c",
    "2026-03-23": "9c55fdcb9042f4e319cd66f397923eaca7081681b79fd5eb44c7cb0efc5a0017",
    "2026-03-25": traffic.SHA["2026-03-25"],
    "2026-03-26": "b1cb11b64debd8afa5350b72459408f70b520efee2e1d6f16bcbeb731f6d4bd9",
    "2026-03-27": "7e6853b6029b125d272bf4849dcd2fdc62bc01658488ebf549ced6015198388e",
    "2026-03-28": "690cc23f6039439b5b4899302a7838c0cda1136425ab099560c356c61e5dbbc9",
    "2026-03-29": traffic.SHA["2026-03-29"],
    "2026-03-30": "6dac328c57645ba1303b854e13c4d2e57be1d27506c2f80c4d7121eae2be866d",
    "2026-03-31": "9b377a5b44470fe118e01b6c482d10726c90c0409ed06cb334501ea9c3900412",
    "2026-04-05": "a0307ca01b8ca09df28d48f6fe5e0425d60345b66a3339e78d3c32f3c088d33b",
    "2026-04-10": "2c6c38e51df47c100e9360fbe6238642866c557d3af9d7e5fd06a262809895f8",
    "2026-04-16": "abb5c2519602be64a47d0a159eb77890d755d58bede1f1a0cbed8af36d422824",
    "2026-04-19": "88b4299096de28fc3b3ab75d62e890c491749d4223e01f4a22da907e05b43fb4",
    "2026-04-21": "61c2e8c10a848547cbbb327ebe3794f85d8123a9046ad5f84eae7eb0a0a96022",
    "2026-04-28": "0f3e3799b8b3500a44cde537c353f01fc0f084191e084fae4b9c72f91518120e",
    "2026-05-01": "6a42b9c4030e8a6fa76ca4e426e9cede0ca102424db494f8d5434298a4e4e2cb",
    "2026-05-02": "e64777d7a525736fd4fa580b15a12bf5ce24cd807c4192b3ab256385b0e40a8c",
}
GATE, DAYS = tuple(SHA)[:7], tuple(SHA)[7:]


def _candidates(scratch, day, mirror):
    if day in traffic.SHA:
        return traffic._candidates(scratch, day, mirror)
    from ..preference.ingest import read

    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    name = f"ais-{day}.parquet"
    return read(obtain(scratch, name, base + name, SHA[day]), day)


def _panel(rows, day, seen, folder):
    by_id = {v: record for v, *record in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError("Missing or duplicate vessel")
    order = sorted(by_id, key=lambda v: prior._rank(day, v))
    public = [traffic.Record(_case_id(day, i), *by_id[v][:3], v not in seen)
              for i, v in enumerate(order, 1)]
    public.sort(key=lambda r: (r.arrival, r.case_id))
    path = folder / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(traffic.HEADER)
        for r in public:
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes, int(r.scored)))
    ids = set(by_id)
    panel = dict(**traffic._counts(public), previous=len(seen), repeats=len(ids & seen),
                 regions=dict(Counter(r[3] for r in by_id.values())),
                 source_sha256=SHA[day], csv_sha256=digest(path))
    return ids, panel


def _read_panel(path, day, info):
    if digest(path) != info["csv_sha256"]:
        raise ValueError("Changed anonymous window file")
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != traffic.HEADER:
            raise ValueError("Unexpected window header")
        for ident, zone, tick, minutes, flag in reader:
            Case(ident, minutes)
            if (flag not in ("0", "1") or not re.fullmatch(r"N\d{2}W\d{3}", zone)
                    or int(zone[1:3]) not in range(16, 73, 4)
                    or int(zone[4:]) not in range(64, 181, 4)
                    or not 7 <= int(tick) <= 137 or str(int(tick)) != tick):
                raise ValueError("Invalid mask, zone or arrival")
            rows.append(traffic.Record(ident, zone, int(tick), minutes, flag == "1"))
    if (not rows or any(info[k] != v for k, v in traffic._counts(rows).items())
            or sum(info["regions"].values()) != len(rows)
            or rows != sorted(rows, key=lambda r: (r.arrival, r.case_id))
            or {r.case_id for r in rows} != {_case_id(day, i) for i in range(1, len(rows) + 1)}):
        raise ValueError("Invalid fleet counts or order")
    return rows


def _provenance(directory, stage):
    if stage == "gate":
        return dict(history_sha256=digest(traffic.DATA / "dev.json"),
                    masks_sha256=digest(prior.DATA / prior.MASKS),
                    excluded_ids=history.manifest()["distinct_ids"])
    if stage == "blind":
        return dict(lock_sha256=digest(directory.parent / "lock.json"),
                    gate_sha256=digest(directory / "gate.json"),
                    excluded_ids=manifest(directory, "gate")["distinct_ids"])
    raise ValueError("Unknown scheduling stage")


def manifest(directory=DATA, stage="blind"):
    origin = _provenance(directory, stage)
    days = GATE if stage == "gate" else DAYS
    audit = _read(directory / f"{stage}.json")
    if (audit["base"] != BASE or set(audit["panels"]) != set(days)
            or any(audit[k] != v for k, v in origin.items())
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Changed study freeze or dates")
    n = audit["excluded_ids"]
    for day in days:
        p = audit["panels"][day]
        if (p["source_sha256"] != SHA[day] or p["previous"] != n
                or p["candidates"] <= 0 or not 0 <= p["repeats"] <= min(n, p["candidates"])
                or p["scored"] != p["candidates"] - p["repeats"]):
            raise ValueError("Inconsistent daily source or identity accounting")
        n += p["scored"]
    if audit["distinct_ids"] != n:
        raise ValueError("Changed cumulative identity count")
    return audit


def load(day, directory=DATA):
    if day not in SHA:
        raise ValueError("Unknown scheduling date")
    info = manifest(directory, "gate" if day in GATE else "blind")["panels"][day]
    return _read_panel(directory / f"{day}.csv", day, info)


def _initial(scratch, directory, stage, mirror):
    if stage == "gate":
        if not history.private(scratch, history.EXCLUSIONS).exists():
            history.rebuild(scratch, mirror)
        return history.load(scratch)
    from .benchmark import read_lock

    read_lock(directory.parent)
    gate = manifest(directory, "gate")
    for day in GATE:
        load(day, directory)
    return prior._read_ids(history.private(scratch, EXCLUSIONS),
                           gate["identities_sha256"], gate["distinct_ids"])


def prepare(scratch, output, stage, mirror=False):
    """No blind decoding until training choices and the entire gate roster are verified."""
    if scratch.resolve().is_relative_to(output.resolve()):
        raise ValueError("Private identities must stay outside the published panel directory")
    stamp = _provenance(output, stage)
    days = GATE if stage == "gate" else DAYS
    audit = output / f"{stage}.json"
    if audit.exists() or any((output / f"{d}.csv").exists() for d in days):
        raise FileExistsError(output)
    seen = _initial(scratch, output, stage, mirror)
    panels = {}
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for day in days:
            rows = _candidates(scratch, day, mirror)
            ids, p = _panel(rows, day, seen, folder)
            public = _read_panel(folder / f"{day}.csv", day, p)
            # The two previously used gate dates retain all arrivals. Their masks
            # must be recomputed after including newly observed intervening dates.
            if day in traffic.SHA and ([replace(r, scored=False) for r in public]
                    != [replace(r, scored=False) for r in traffic.load(day)]):
                raise ValueError("Changed historical arrivals")
            panels[day] = p
            seen.update(ids)
            print("Scheduling", day, len(rows), p["scored"], len(seen), flush=True)
        private = folder / EXCLUSIONS
        _write(private, sorted(seen))
        private.chmod(0o600)
        checksum = digest(private)
        if stamp != _provenance(output, stage):
            raise ValueError("Study freeze changed during extraction")
        output.mkdir(parents=True, exist_ok=True)
        if stage == "gate":
            private.replace(history.private(scratch, EXCLUSIONS))
        for day in days:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((folder / f"{day}.csv").read_bytes())
        _write(audit, dict(**stamp, base=BASE, panels=panels, distinct_ids=len(seen),
                           identities_sha256=checksum))
    manifest(output, stage)


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--stage", choices=("gate", "blind"), required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror)
