"""Post-run evidence limits and class mix. Never called from training or inference."""
from collections import Counter

from ..hybrid.horizon import joint
from .benchmark import BUDGETS, TEST_TAPES
from .data import load
from ..hybrid.metrics import write_csv


def describe(data):
    for split, pairs in data.items():
        for failure in sorted({f for _, f in TEST_TAPES}):
            tapes = [s for s, p in TEST_TAPES if p == failure]
            limits = Counter()
            calls = Counter()
            truths = Counter()
            for pair in pairs:
                for seed in tapes:
                    audit = joint(*pair, seed=seed, failure=failure)
                    limits[audit.minimum(audit.start(0))] += 1
                    calls[audit.min_calls] += 1
                    truths[audit.truth] += 1
            n = len(pairs) * len(tapes)
            yield dict(split=split, failure=failure, vessels=len(pairs), tapes=len(tapes),
                       both_negative=round(truths["no/no"] / n, 6),
                       both_positive=round(truths["yes/yes"] / n, 6),
                       anomaly_only=round(truths["yes/no"] / n, 6),
                       voyage_only=round(truths["no/yes"] / n, 6),
                       min_calls=min(calls), max_min_calls=max(calls),
                       requires_ten_calls=round(sum(k for i, k in calls.items() if i >= 10) / n, 6),
                       **{f"feasible_{b}": round(sum(k for i, k in limits.items() if i <= b) / n, 6)
                          for b in BUDGETS})


if __name__ == "__main__":
    import sys
    write_csv(sys.stdout, list(describe(load())))
