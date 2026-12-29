"""Post-hoc audit of score transport under the locked supervised policy."""
import argparse
from pathlib import Path

import numpy as np

from docs.nprank.calibration import trace
from docs.nprank.verify import records
from src.agent_rl.nprank import benchmark as b, rank


def describe(scores, stops, cutoff):
    alert = scores >= cutoff
    early = stops == 0
    near = np.abs(scores - cutoff) <= .001
    n = len(scores)
    if not n:
        raise ValueError("Missing positives")
    return dict(n=n, cutoff=cutoff, immediate=int(early.sum()),
                hits=int(alert.sum()), immediate_hits=int((early & alert).sum()),
                within_001=int(near.sum()), median=float(np.median(scores)),
                decile=float(np.quantile(scores, .10)))


def evaluate(folder=b.ROOT):
    (shared, tables, params, cuts, heads), _ = b.read_lock()
    expected = {(r["day"], r["profile"], r["tape"]): r for r in records(folder)
                if r["task"] == "sparse" and r["policy"] == "np" and r["seed"] == b.SEEDS[0]}
    results = []
    for stage, dates in (("calibration", rank.CAL), ("test", b.DAYS)):
        scores = {p: [] for p in b.PROFILES}
        stops = {p: [] for p in b.PROFILES}
        for i, day in enumerate(dates):
            panel = rank.panel(day, shared) if stage == "calibration" else b.prepare(day, shared)
            selected = panel.day.labels["sparse"] & panel.day.scored
            noise = [8120+i] if stage == "calibration" else [
                [int(day.replace("-", "")), tape] for tape in b.TAPES]
            for p in b.PROFILES:
                key = "sparse", p
                spec = heads[key]["np"]
                for tape in noise:
                    ref = params["sparse", p, b.SEEDS[0]]["np"]
                    if stage == "calibration":
                        path = trace(panel, "sparse", p, tables["sparse"], ref, tape)
                    else:
                        _, path = b.env.rollout(panel, "sparse", p, tape, tables["sparse"], ref,
                                                cuts[key], trace=True)
                    value = rank.predict(rank.features(panel, path), spec["model"])[selected]
                    if stage == "test":
                        r = expected.pop((day, p, tape[1]))
                        if len(value) != r["positive"] or (value < spec["rule"]["threshold"]).sum() != r["miss"]:
                            raise ValueError("Different supervised scores")
                    scores[p].append(value)
                    stops[p].append(path.stop[selected])
        for p in b.PROFILES:
            rule = heads["sparse", p]["np"]["rule"]
            result = describe(np.concatenate(scores[p]), np.concatenate(stops[p]), rule["threshold"])
            if stage == "calibration" and result["n"] != rule["limits"]["new"]["n"]:
                raise ValueError("Different calibration population")
            results.append(dict(stage=stage, profile=p, **result))
    if expected:
        raise ValueError("Incomplete transport audit")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    b.write(args.output, evaluate(args.results))
