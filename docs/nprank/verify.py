"""Independently reconcile paired interventions, calibration supports and physical service."""
import argparse
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from docs.nprank.calibration import examples
from docs.preference.verify import compare
from docs.scheduling.verify import Ledger as OriginalLedger, roc_counts
from docs.traffic.verify import check_path
from src.agent_rl.nprank import benchmark as b, metrics as m, rank
from src.agent_rl.stream.env import target


class Ledger(OriginalLedger):
    """OriginalLedger reconstructs paid evidence, stop clock and original risk."""
    def __init__(self):
        super().__init__()
        self.scores = 0

    def classified(self, group, task, p, tape, row, path, updated, spec):
        # Reconstruct features independently of rank.features, from terminal evidence only.
        day = group.day
        i = np.arange(len(path.stop))
        age = path.stop
        f = group.forecasts[i, age]
        p0 = path.risk.clip(1e-6, 1-1e-6)
        s = np.log(p0) - np.log1p(-p0)
        trits = np.full((len(i), 6), -1)
        for lag in range(6):
            ok = age >= lag
            trits[ok, lag] = day.observed[i[ok], age[ok]-lag] // rank.prior.KINDS % 3
        clock = (age + day.arrival) * (2*np.pi / 144)
        blocks = (np.ones(len(i)), s, p0, f, f**2, age[:, None] == np.arange(6),
                  np.sin(clock), np.cos(clock), trits == 0, trits == 1, trits == 2,
                  (age[:, None] == np.arange(6))*s[:, None], f*s[:, None])
        model = spec["model"]
        x = np.column_stack(blocks)
        z = s + np.sum((x-model["center"])/model["scale"] * model["weights"], axis=1)
        np.testing.assert_allclose(updated.risk, 1/(1+np.exp(-z)), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(path.stop, updated.stop)
        for old, new in zip(path.ledger, updated.ledger, strict=True):
            assert old[:4] == new[:4] and old[5:] == new[5:]
        alerts = {j for e in updated.ledger for j in e[4]}
        assert alerts == set(np.flatnonzero(updated.risk >= spec["rule"]["threshold"]))
        check_path(day, task, p, tape, row, updated)
        for field, v in roc_counts(updated.risk, day.labels[task], day.scored).items():
            assert isclose(v, row[field], abs_tol=1e-9), field
        self.scores += 1


def records(folder):
    rows = []
    for a, p in product(b.TASKS, b.PROFILES):
        batch = b.prev.read_rows(folder / f"runs-{a}-{p}.csv")
        assert all((r["task"], r["profile"]) == (a, p) for r in batch)
        rows.extend(batch)
    return rows


def calibration(models):
    shared, tables, params, _, heads = models
    days = [rank.panel(d, shared) for d in rank.CAL]
    for task, p in product(b.TASKS, b.PROFILES):
        ref = params[task, p, b.SEEDS[0]]["np"]
        x, y, mask = examples(days, task, p, tables[task], ref)
        for arm, spec in heads[task, p].items():
            scores = rank.predict(x, spec["model"])
            compare(spec["rule"], rank.calibrate(scores, y, mask))


def verify(folder=b.ROOT, *, paths=False, smoke=False):
    from src.agent_rl.nprank import data

    models, choices = b.read_lock()
    axes = (rank.TRAIN, b.prev.old.data.VALID, rank.CAL, rank.LEARN, rank.VALID, b.DAYS)
    assert all(max(a) < min(c) for a, c in zip(axes, axes[1:]))
    assert set(b.history.DAYS).isdisjoint(b.DAYS)
    calibration(models)
    ledger = Ledger() if paths else None
    days, seeds, tapes = b.DAYS, b.SEEDS, b.TAPES
    if smoke:
        days, seeds, tapes = rank.VALID[:2], seeds[:1], tapes[:1]
    runs = records(folder)
    validation = b.prev.read_rows(b.ROOT / "validation.csv")
    total = unseen = 0
    for gate, batch, dates in ((True, validation, rank.VALID), (False, runs, days)):
        index = {(r["task"], r["profile"], r["day"], r["seed"], r["tape"], r["policy"]): r
                 for r in batch}
        assert len(index) == len(batch)
        for d in dates:
            rows = rank.history.load(d) if d in rank.VALID else data.load(d)
            n, k = len(rows), sum(r.scored for r in rows)
            if not gate:
                total += n
                unseen += k
            for task in b.TASKS:
                positives = [r for r in rows if target(r.minutes, task)]
                new = sum(r.scored for r in positives)
                for r in batch:
                    if (r["task"], r["day"]) != (task, d):
                        continue
                    p, seed, h = r["profile"], r["seed"], r["tape"]
                    assert (r["n"], r["positive"], r["full_n"], r["full_positive"]) == (
                        k, new, n, len(positives))
                    assert r["quota"] == r["queries"] == n // b.PROFILES[p]
                    assert 0 <= r["roc_tie"] <= 1 and 0 <= r["roc_threshold"] <= 1
                    assert 0 <= r["scored_queries"] <= r["queries"] and 0 <= r["failures"] <= r["queries"]
                    assert 0 <= r["shifted_queries"] <= r["queries"]
                    assert 0 <= r["earlier"] + r["later"] <= k
                    assert 0 <= r["full_earlier"] + r["full_later"] <= n
                    cost = (4*r["full_miss"] + r["full_false_alarm"] + .02*r["full_ticks"]
                            + .04*r["full_positive_ticks"] + .03*r["queries"] + r["congestion"] + r["idle"])
                    assert isclose(cost, r["loss"], rel_tol=0, abs_tol=2e-9)
                    if r["policy"] in ("old", "ce", "np"):
                        ref = index[task, p, d, seed, h, "np"]
                        for f in ("queries", "scored_queries", "ticks", "full_ticks", "failures", "denied"):
                            assert r[f] == ref[f]
                        assert r["shifted_queries"] == r["full_earlier"] == r["full_later"] == 0
                    if r["policy"] == "guard":
                        use = "joint" if choices[task, p, seed] else "np"
                        assert r == dict(index[task, p, d, seed, h, use], policy="guard")
            if paths:
                group = b.prepare(d, models[0])
                for r in b.evaluate(group, d, models, b.SEEDS if gate else seeds,
                                    b.VAL_TAPES if gate else tapes, gate=gate, audit=ledger):
                    key = r["task"], r["profile"], d, r["seed"], r["tape"], r["policy"]
                    compare(index[key], r)
                print("Audited", d, ledger.count, ledger.scores, flush=True)
    compare(b.read(folder / "report.json"),
            m.summarize(runs, days, seeds, tapes, choices, 100 if smoke else m.DRAWS))
    return total, unseen, len(runs) // len(m.POLICIES), len(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--paths", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    n, k, pairs, runs = verify(args.results, paths=args.paths, smoke=args.smoke)
    print(f"Verified {n} arrivals, {k} new identities, {pairs} groups and {runs} runs")
