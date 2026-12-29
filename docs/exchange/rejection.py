"""Reproduce the data-quality exclusion without training or scoring a policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agent_rl.exchange import ingest, source


def audit(scratch, day):
    raw = source.prefix(scratch, day, max(source.COUNTS))
    frame, first = ingest._read(raw)
    _, coverage = ingest._extract(frame, day, first)
    try:
        ingest._validate(coverage)
    except ingest.CoverageError as error:
        reason = str(error)
    else:
        raise ValueError("Exclusion could not be reproduced")
    counts = coverage["minute_vessels"]
    return dict(day=day, source=source.REJECTED[day], source_sha256=sha256(raw).hexdigest(),
                source_bytes=len(raw), minimum=min(counts), median=float(np.median(counts)),
                minimum_at_utc_minute=ingest.FIRST + counts.index(min(counts)),
                reason=reason, coverage=coverage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps([audit(args.scratch, day) for day in source.REJECTED], indent=2, sort_keys=True))
