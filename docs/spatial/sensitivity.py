"""Quantify exposure to the archive gap and omit the last date for sensitivity."""
import argparse
from pathlib import Path

from src.agent_rl.spatial import benchmark as b, data, metrics as m


def exposure(records):
    out = {}
    for group in ("all","new"):
        subset = [r for r in records if group == "all" or r.scored]
        out[group] = dict(n=len(subset))
        for k,lo,hi in (("context",-10,10),("observations",0,60),("target",60,80)):
            out[group][k] = sum(any(lo <= minute-10*(r.arrival-1) < hi for minute in data.GAP)
                                for r in subset)
    return out


def analyze(rows):
    if data.GAP_DAY != b.DAYS[-1]:
        raise ValueError("An earlier deletion would change the identity history")
    clean = [r for r in rows if r["day"] != data.GAP_DAY]
    return dict(omitted=data.GAP_DAY, missing_minutes=data.GAP,
                exposure=exposure(data.load(data.GAP_DAY)),
                complete=m.summarize(clean,data.COMPLETE,b.SEEDS,b.TAPES))


if __name__ == "__main__":
    from .verify import records
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    folder = parser.parse_args().results
    b.check_lock()
    b.write(folder/"sensitivity.json",analyze(records(folder)))
