"""Verify deployed RL versus nonlearning event control from CSV counts alone.

No policy, model, scorer or archive reader is needed. The retrospective ROC
columns are deliberately excluded from this operational check.
"""
from itertools import product

import numpy as np

ARMS = ("rl", "voi")
CELLS = tuple(product(("slow", "sparse"), ("tight", "medium")))
SUPPORT = ("n", "positive", "full_n", "full_positive", "quota")
FIELDS = ("fixed_fnr", "fixed_fpr", "delay_seconds", "fixed_bg_fnr", "fixed_bg_fpr",
          "bg_delay_seconds", "queries", "alarm", "bg_alarm")
GATES = ("recall", "fnr", "fpr", "delay", "background", "actual", "constrained")
EPS = 1e-12


def _counts(row):
    """Expand the two disjoint populations before aggregating across days."""
    n, y, full, positive, quota = (row[k] for k in SUPPORT)
    b, z = full-n, positive-y
    missed, fp, wait = row["miss"], row["false_alarm"], row["ticks"]
    bm, bf, bw = row["full_miss"]-missed, row["full_false_alarm"]-fp, row["full_ticks"]-wait
    assert full > 0 and quota == row["queries"] == full // {"tight": 12, "medium": 6}[row["profile"]]
    for size, pos, fn, false, ticks in ((n, y, missed, fp, wait), (b, z, bm, bf, bw)):
        assert 0 <= fn <= pos <= size and 0 <= false <= size-pos and 0 <= ticks <= 4*size
    return n, y, missed, fp, wait, b, z, bm, bf, bw, quota


def _rates(counts):
    n, y, miss, fp, wait, b, z, bm, bf, bw, paid = np.moveaxis(counts, -1, 0)
    with np.errstate(invalid="ignore"):
        return np.stack((miss/y, fp/(n-y), 600*wait/n, bm/z, bf/(b-z), 600*bw/b,
                         paid/(n+b), (y-miss+fp)/n, (z-bm+bf)/b), axis=-1)


def _same(actual, expected):
    if not np.isfinite(expected).all():
        assert actual is None
    else:
        assert actual is not None and np.shape(actual) == np.shape(expected)
        assert np.allclose(actual, expected, rtol=1e-11, atol=1e-11), (actual, expected)


def _summary(archive, rates):
    for name, values in zip(ARMS, rates, strict=True):
        for k, expected in zip(FIELDS, values, strict=True):
            _same(archive[name][k], expected)


def _pair(archive, values, draws, key):
    _summary(archive["summary"], values)
    pair, = (v for v in archive[key] if (v["candidate"], v["control"]) == ARMS)
    delta = values[0]-values[1]
    ci = np.percentile(draws[:, 0]-draws[:, 1], (2.5, 97.5), axis=0)
    for i, k in enumerate(FIELDS):
        _same(pair["delta"][k], delta[i])
        _same(pair["ci95"][k], ci[:, i])
    return pair, ci[1]


def _verdict(values):
    """Every unit must have support. An undefined judgment prevents a verdict."""
    return bool(np.all(values)) if np.isfinite(values).all() else None


def _gates(candidate, diff):
    """Vectorized daily, seed-by-tape and group judgments. NaN denotes no support."""
    recall = np.min(1-candidate[..., [0, 3]], axis=-1)
    background = diff[..., 3:6].max(axis=-1)
    above = np.max(candidate[..., [1, 4]], axis=-1)
    tests = [
        np.where(np.isnan(recall), np.nan, recall >= .90-EPS),
        np.where(np.isnan(diff[..., 0]), np.nan, diff[..., 0] <= EPS),
        np.where(np.isnan(diff[..., 1]), np.nan, diff[..., 1] < -EPS),
        np.where(np.isnan(diff[..., 2]), np.nan, diff[..., 2] < -EPS),
        np.where(np.isnan(background), np.nan, background <= EPS),
    ]
    assert np.all(diff[..., 6] == 0)
    actual = np.min(tests, axis=0)
    constrained = np.minimum(actual, np.where(np.isnan(above), np.nan, above <= .80+EPS))
    return np.stack((*tests, actual, constrained), axis=-1)


def _judgments(pair, values, draws, upper, samples, days):
    groups = {k: _gates(r[:, 0], r[:, 0]-r[:, 1]) for k, r in samples.items()}
    for axis, flags in groups.items():
        for i, k in enumerate(GATES[:-1]):
            assert pair[axis+"_valid"][k] == np.isfinite(flags[:, i]).sum()
            assert pair[axis+"_wins"][k] == (flags[:, i] == 1).sum()
    assert pair["actual_groups"] == pair["group_wins"]["actual"]
    months = np.array([d[:7] for d in days])
    assert set(pair["monthly"]) == set(months)
    for month, record in pair["monthly"].items():
        flags = groups["day"][months == month]
        assert record["days"] == len(flags)
        for i, k in enumerate(GATES):
            assert record["valid"][k] == np.isfinite(flags[:, i]).sum()
            assert record["wins"][k] == (flags[:, i] == 1).sum()
            assert record["all_days"][k] is _verdict(flags[:, i])
    pooled = _gates(values[0], values[0]-values[1])
    adverse = _gates(np.percentile(draws[:, 0], 97.5, axis=0), upper)
    checks = np.vstack((pooled, adverse, groups["day"], groups["trial"]))
    for i, k in enumerate(GATES):
        assert pair["stable_"+k] is _verdict(checks[:, i])


def _absolute(panel, values, draws, samples):
    for j, arm in enumerate(ARMS):
        checks = []
        for role, column in (("new", 0), ("background", 3)):
            for recall in (True, False):
                k = column + int(not recall)
                record = panel["recall" if recall else "fpr"][arm][role]

                def convert(x):
                    return 1-x if recall else x

                pooled = convert(values[j, k])
                interval = np.percentile(convert(draws[:, j, k]), (2.5, 97.5))
                _same(record["pooled"], pooled)
                _same(record["ci95"], interval)
                constraint = np.array([values[j, k], np.percentile(draws[:, j, k], 97.5)])
                cap = (.10 if recall else .80) + EPS
                for axis, rates in samples.items():
                    v = rates[:, j, k]
                    assert record[axis+"s_valid"] == np.isfinite(v).sum()
                    assert record[axis+"s_ok"] == (v <= cap).sum()
                    _same(record[("minimum_" if recall else "maximum_")+axis], convert(v.max()))
                    if axis != "group":
                        constraint = np.r_[constraint, v]
                flags = np.where(np.isnan(constraint), np.nan, constraint <= cap)
                assert record["stable"] is _verdict(flags)
                checks.append(flags)
        assert panel["constraints"][arm]["stable"] is _verdict(np.stack(checks))
        assert panel["constraints"][arm]["pooled"] is _verdict(np.stack(checks)[:, 0])


def _verify(rows, report, days):
    assert report["target"] == .90 and report["fpr_cap"] == .80
    assert days and len(days) == len(set(days)) and report["draws"] > 0
    # Independent paired resampling. A draw repeats entire UTC dates across
    # both arms, both budgets and tasks, retaining every training and fault run.
    rng = np.random.default_rng(86123)
    weights = rng.multinomial(len(days), np.full(len(days), 1/len(days)), size=report["draws"])
    index = {}
    for row in rows:
        if row["policy"] not in ARMS:
            continue
        key = tuple(row[k] for k in ("task", "profile", "day", "seed", "tape", "policy"))
        assert row["mode"] == "day" and key not in index
        index[key] = row
    seeds = sorted({key[3] for key in index})
    tapes = sorted({key[4] for key in index})
    assert seeds and tapes and len(index) == len(CELLS)*len(days)*len(seeds)*len(tapes)*2
    panels = {(p["task"], p["profile"]): p for p in report["panels"]}
    assert len(report["panels"]) == 4 and set(panels) == set(CELLS)
    raw, estimates, replicates, supports = {}, {}, {}, {}
    for key, panel in panels.items():
        task, profile = key
        assert panel["mode"] == "day" and panel["groups"] == len(days)*len(seeds)*len(tapes)
        daily, counts = [], []
        for d in days:
            ref = index[task, profile, d, seeds[0], tapes[0], "voi"]
            totals = {k: ref[k] for k in SUPPORT}
            for label, fields in ((None, ("n", "full_n")), (task, ("positive", "full_positive"))):
                sizes = tuple(ref[k] for k in fields)
                assert supports.setdefault((d, label), sizes) == sizes
            daily.append(dict(totals, day=d))
            for s, h, a in product(seeds, tapes, ARMS):
                row = index[task, profile, d, s, h, a]
                assert totals == {k: row[k] for k in SUPPORT}
                counts.append(_counts(row))
        assert panel["daily"] == daily
        for k in SUPPORT:
            assert panel[k] == sum(v[k] for v in daily)
        # Each row is one disjoint pair of populations in one episode.
        x = np.asarray(counts).reshape(len(days), len(seeds), len(tapes), 2, -1)
        raw[key] = x
        day_counts = x.sum((1, 2))
        samples = dict(day=_rates(day_counts), trial=_rates(x.sum(0).reshape(-1, 2, 11)),
                       group=_rates(x.reshape(-1, 2, 11)))
        values = estimates[key] = _rates(day_counts.sum(0))
        draws = replicates[key] = _rates((weights @ day_counts.reshape(len(days), -1)).reshape(-1, 2, 11))
        pair, upper = _pair(panel, values, draws, "comparisons")
        _absolute(panel, values, draws, samples)
        _judgments(pair, values, draws, upper, samples, days)

    macro = report["breakdown"]
    for task in (None, "slow", "sparse"):
        section = macro if task is None else macro["by_task"][task]
        cells = [k for k in CELLS if task is None or k[0] == task]
        values = np.mean([estimates[k] for k in cells], axis=0)
        draws = np.mean([replicates[k] for k in cells], axis=0)
        _pair(section, values, draws, "contrasts")
        for m in {d[:7] for d in days}:
            dates = [i for i, d in enumerate(days) if d.startswith(m)]
            month = [_rates(raw[k][dates].sum((0, 1, 2))) for k in cells]
            _summary(section["month"][m], np.mean(month, axis=0))
        for i, seed in enumerate(seeds):
            trial = [_rates(raw[k][:, i].sum((0, 1))) for k in cells]
            _summary(section["seed"][str(seed)], np.mean(trial, axis=0))
    for a in ARMS:
        assert macro["counts"][a]["queries"] == sum(r["queries"] for r in index.values() if r["policy"] == a)


def check(rows, report, days):
    """Fail on a missing day, unequal spend, or unsupported operational claim."""
    if not __debug__:
        raise ValueError("Run verification without Python -O")
    try:
        _verify(rows, report, tuple(days))
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed event comparison") from exc
