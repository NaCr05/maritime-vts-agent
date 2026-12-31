"""Check source dates against every reachable blob in the previous full Git history."""
from pathlib import Path
import re
import subprocess

from src.agent_rl.coverage.data import PLANNED as DAYS, PINS, check_dates

BASE = "4a4117bfae54b570cbdfe9048e95442a652ded7c"
ROOT = Path(__file__).resolve().parents[2]


def validate():
    check_dates()
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT)
    if git("rev-parse","--is-shallow-repository").strip() != b"false":
        raise ValueError("Use a full clone for history verification")
    ids = git("rev-list","--objects",BASE).splitlines()
    # Include historical date literals, compact case IDs and whole-file checksums.
    calendar = [day.replace("-", "[-_/]?") for day in DAYS]
    checksums = [re.escape(PINS[d][1]) for d in DAYS]
    pattern = re.compile(("|".join(calendar+checksums)).encode())
    n = 0
    with subprocess.Popen(["git","cat-file","--batch"],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,cwd=ROOT) as proc:
        for row in ids:
            if pattern.search(row.partition(b" ")[2]):
                raise ValueError("Holdout path in previous revision")
            proc.stdin.write(row.split()[0]+b"\n")
            proc.stdin.flush()
            _,kind,size = proc.stdout.readline().split()
            block = proc.stdout.read(int(size)+1)
            if len(block) != int(size)+1:
                raise ValueError("Truncated Git output")
            if kind == b"blob":
                n += 1
                if pattern.search(block):
                    raise ValueError("Holdout already present in previous files")
        proc.stdin.close()
        if proc.wait():
            raise ValueError("Git read failed")
    return int(git("rev-list","--count",BASE)),n,len(DAYS)


if __name__ == "__main__":
    print("Commits, blobs and new dates",validate())
