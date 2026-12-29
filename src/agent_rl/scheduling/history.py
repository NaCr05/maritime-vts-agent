"""Recover only the development roster observed before the scheduling gate."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ..recurrent import data as prior
from ..traffic import data as traffic

DAYS = traffic.DEV
EXCLUSIONS = f"cutoff-{DAYS[-1]}.json"


def private(scratch, name):
    scratch = Path(scratch).resolve()
    if scratch.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("Private history must stay outside the repository")
    path = scratch / name
    if path.is_symlink():
        raise ValueError("Expected a private file")
    return path


def manifest():
    dev = prior._read(traffic.DATA / "dev.json")
    traffic._check_audit(dev, DAYS, 0)
    return dev


def load(scratch):
    """Check the private set against the published development digest and count."""
    path = private(scratch, EXCLUSIONS)
    dev = manifest()
    return prior._read_ids(path, dev["identities_sha256"], dev["distinct_ids"])


def rebuild(scratch, mirror=False):
    """Recheck raw checksums, rosters and training masks for the eight development days."""
    path = private(scratch, EXCLUSIONS)
    scratch = path.parent
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    dev = manifest()
    masks = prior._read(prior.DATA / prior.MASKS)
    seen = set()
    with TemporaryDirectory(dir=scratch) as temp:
        folder = Path(temp)
        for day in DAYS:
            bits = prior._rebuild(day, scratch, seen, folder, mirror)
            if day in prior.TRAIN and bits != masks[day]:
                raise ValueError("Changed training identities")
        stage = folder / EXCLUSIONS
        prior._write(stage, sorted(seen))
        stage.chmod(0o600)
        prior._read_ids(stage, dev["identities_sha256"], dev["distinct_ids"])
        stage.replace(path)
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
