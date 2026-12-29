"""Episode-level tail risk and constrained fitted Q with an observable cost ledger."""
from dataclasses import dataclass, replace
from math import ceil, sqrt

import numpy as np

from ..concurrent.env import PRICES
from ..stream import risk
from ..world.control import FittedQ, EXTRA_MISS
from ..world.limits import LIMITS


@dataclass(frozen=True)
class Prices:
    # Money in thousandths of a false alarm. Tail is a dimensionless multiplier.
    fp: float = 0.
    delay: float = 12.
    query: float = 50.
    tail: float = 0.05
    guard: float = 0.
    eta: float = 1100.


def empirical_tail(losses):
    """Return VaR90 and the worst tenth, with fractional mass at the boundary."""
    values = np.sort(np.asarray(losses, dtype=float))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite costs")
    eta = values[ceil(.9 * len(values)) - 1]
    return float(eta), float(eta + 10 * np.maximum(values - eta, 0).mean())


def terminal(y, alert, tick, attempts, prices, extra):
    """Remaining terminal cost, with tail risk computed on the *entire* episode.

    Past query and wait fees enter only the hinge here. Ordinary fees are
    paid on the corresponding transition. The constant lambda * eta cancels.
    """
    base = y * tick * PRICES.delay
    error = 1 - y if alert else y
    nominal = base + error * (1000 if alert else PRICES.miss)
    full = nominal + tick * PRICES.wait + attempts * PRICES.query
    surcharge = prices.fp if alert else extra + prices.guard
    excess = 10 * prices.tail * np.maximum(0., full - prices.eta)
    return nominal + error * surcharge + excess


class TailQ(FittedQ):
    """Optimize thresholded CVaR at fixed prices, then update prices by replay."""

    def solve(self, p):
        values, tables = {}, {}
        for key in risk.layers():
            tick, paid = key
            targets = np.full((len(self.y), 4), float(risk.UNAVAILABLE))
            for action in (risk.CLEAR, risk.ALERT):
                targets[:, action] = terminal(self.y, action == risk.ALERT, tick, len(paid),
                                             p, self.miss - PRICES.miss)
            for action, fee, nxt in risk._successors(tick, paid, PRICES):
                surcharge = p.delay if action == risk.WAIT else p.query
                targets[:, action] = values[nxt] + fee + surcharge
            tables[key], values[key] = self.layers[key].fit(targets)
        return tables


def total(task, y, action, tick, attempts, p):
    """First-decision to settlement training cost for a realized local branch."""
    return (terminal(int(y), action == "A", tick, attempts, p, EXTRA_MISS[task])
            + tick * (PRICES.wait + p.delay) + attempts * (PRICES.query + p.query))


def initial(variant):
    if variant not in ("mean_rl", "no_guard", "task_cvar"):
        raise ValueError("Unknown ablation")
    return Prices(tail=0. if variant == "mean_rl" else .05)


def update(p, reports, task, variant, step):
    """Projected dual ascent across matched calibration days and both budgets.

    The three original limits use margins. CVaR and FNR use the residual
    policy on the same days, task, profile, seed and fault draws.
    """
    fpr, delay, queries = LIMITS[task]

    def avg(metric):
        return sum(r[metric] for r in reports) / len(reports)

    def project(price, scale, violation):
        return round(max(0., price + scale * violation / sqrt(1 + step)), 6)

    return replace(
        p,
        fp=project(p.fp, 8200, avg("fpr") - fpr + .01),
        delay=project(p.delay, 11 if task == "sparse" else 5, avg("delay") - delay + 2.),
        # A light tight-budget queue must not mask overspending with two tokens.
        query=project(p.query, 600, max(r["queries"] for r in reports) - queries + .025),
        tail=(0. if variant == "mean_rl" else
              project(p.tail, .35, avg("cvar") - avg("ref_cvar"))),
        guard=(0. if variant == "no_guard" else
               project(p.guard, 24000, max(r["fnr"] - r["ref_fnr"] for r in reports) + .005)),
        eta=round(1000 * avg("eta"), 6))
