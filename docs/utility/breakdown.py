"""Equal task-budget averages, paired UTC-day intervals and robustness slices."""
from itertools import product
from math import fsum

import numpy as np

from src.agent_rl.scheduling.metrics import bootstrap, fields
from src.agent_rl.utility import metrics as m


def evaluate(rows, days, seeds, tapes, draws=m.DRAWS, *, modes=m.MODES):
    """Pool counts within a scenario before giving each scenario equal weight."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    _, arrays = m.validated(rows, days, seeds, tapes, draws, modes)
    weights = bootstrap(len(days), draws)
    results = {}
    for mode in modes:
        values, replicas, detail, runs = {}, {}, {}, {}
        for arm in m.POLICIES:
            # The underlying trial axis runs in seed-major, tape-minor order.
            a = np.stack([arrays[mode, t, p, arm] for t, p in product(m.TASKS, m.PROFILES)])
            runs[arm] = a.reshape(len(a), len(days), len(seeds), len(tapes), 2, len(m.FIELDS))
            daily = a.sum(2)
            totals = daily.sum(1)
            values[arm] = fields((totals[:, 0] / totals[:, 1]).mean(0))
            # Shared resamples preserve both within-date and cross-scenario pairing.
            replicas[arm] = np.mean([(weights @ v[:, 0]) / (weights @ v[:, 1]) for v in daily], axis=0)
            cell = [r for r in rows if r["mode"] == mode and r["policy"] == arm]
            detail[arm] = {}
            for k in ("n", "positive", "full_n", "full_positive", "immediate", "full_immediate",
                      "immediate_miss", "immediate_pos", "queries", "scored_queries", "failures",
                      "denied", "information", "ticks", "full_ticks"):
                values_for_key = [r[k] for r in cell if k in r]
                if values_for_key:
                    if len(values_for_key) != len(cell):
                        raise ValueError("Incomplete activity counts")
                    total = fsum if k == "information" else sum
                    detail[arm][k] = total(values_for_key)
        contrasts = []
        for arm, ref in m.PAIRS:
            delta = {k: values[arm][k] - values[ref][k] for k in m.FIELDS}
            ci = fields(np.quantile(replicas[arm] - replicas[ref], [.025, .975], axis=0).T)
            contrasts.append(dict(candidate=arm, control=ref, delta=delta, ci95=ci))

        def subset(dates, starts):
            output = {}
            for a in ("dual", "rl"):
                cell = runs[a][:, dates][:, :, starts].sum((1, 2, 3))
                output[a] = fields((cell[:, 0] / cell[:, 1]).mean(0))
            return output

        months = {key: subset([i for i, d in enumerate(days) if d[:7] == key], slice(None))
                  for key in sorted({d[:7] for d in days})}
        starts = {str(s): subset(slice(None), [i]) for i, s in enumerate(seeds)}
        results[mode] = dict(summary=values, contrasts=contrasts, counts=detail, month=months,
                             seed=starts)
    return results
