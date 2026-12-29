"""Recover all 25 historical admission days before admitting fresh AIS dates."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ..scheduling import data as previous, history as development

DAYS = development.DAYS + previous.GATE + previous.DAYS
EXCLUSIONS = "nprank-history-ids.json"


def manifest():
    return previous.manifest(stage="blind")


def load(scratch):
    """Require a private, sorted roster matching the final historical digest."""
    path = development.private(scratch, EXCLUSIONS)
    info = manifest()
    return previous.prior._read_ids(path, info["identities_sha256"], info["distinct_ids"])


def _extend(scratch, folder, seen, stage, mirror):
    audit = previous.manifest(stage=stage)
    if len(seen) != audit["excluded_ids"]:
        raise ValueError("Changed historical starting population")
    for day in sorted(audit["panels"]):
        records = previous._candidates(scratch, day, mirror)
        ids, info = previous._panel(records, day, seen, folder)
        if (info != audit["panels"][day] or
                info["csv_sha256"] != previous.digest(previous.DATA / f"{day}.csv")):
            raise ValueError(f"Historical scheduling panel changed on {day}")
        seen.update(ids)
        print("Rebuilt", day, len(records), info["scored"], len(seen), flush=True)
    path = folder / f"{stage}.json"
    previous._write(path, sorted(seen))
    path.chmod(0o600)
    previous.prior._read_ids(path, audit["identities_sha256"], audit["distinct_ids"])
    return path


def rebuild(scratch, mirror=False):
    """Recheck the eight development days, seven gate days and ten prior test days."""
    path = development.private(scratch, EXCLUSIONS)
    scratch = path.parent
    seen = development.rebuild(scratch, mirror)
    with TemporaryDirectory(dir=scratch) as temp:
        folder = Path(temp)
        _extend(scratch, folder, seen, "gate", mirror)
        roster = _extend(scratch, folder, seen, "blind", mirror)
        roster.replace(path)
    return seen


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rebuild(args.scratch, args.mirror)
    print("Verified", len(DAYS), "historical days and", len(load(args.scratch)), "identities")
