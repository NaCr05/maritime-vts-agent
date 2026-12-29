"""Time-to-deadline costs for fitted Q and prefix-only worker decisions."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..concurrent.env import PRICES
from ..cvar import objective
from ..stream import risk
from ..stream.env import DEADLINE
from ..world.control import FittedQ, MARGIN


def schedule(flat):
    """Same cumulative cost at the deadline, different marginal cost of waiting."""
    if flat:
        return (1.,) * DEADLINE
    return tuple(2 * (tick + 1) / (DEADLINE + 1) for tick in range(DEADLINE))


class Solver(FittedQ):
    def solve(self, p, flat=False):
        ramp = schedule(flat)
        values, tables = {}, {}
        for key in risk.layers():
            tick, paid = key
            targets = np.full((len(self.y), 4), float(risk.UNAVAILABLE))
            for action in (risk.CLEAR, risk.ALERT):
                targets[:, action] = objective.terminal(
                    self.y, action == risk.ALERT, tick, len(paid), p, self.miss - PRICES.miss)
            for action, fee, nxt in risk._successors(tick, paid, PRICES):
                extra = ramp[tick] * p.delay if action == risk.WAIT else p.query
                targets[:, action] = values[nxt] + fee + extra
            tables[key], values[key] = self.layers[key].fit(targets)
        return tables


def episode(task, y, stop, p, flat):
    """Use the same cost as the backups, including prior wait and failed query fees."""
    action, tick, calls = stop
    return (objective.total(task, y, action, tick, calls, p)
            + p.delay * (sum(schedule(flat)[:tick]) - tick))


@dataclass(frozen=True)
class Choice:
    fallback: str
    stop: str
    wait_gain: float
    raw: float | None  # A quote even when Q prefers to abstain. None means illegal.
    value: float | None  # Positive bid submitted to the shared auction.


def worker(tables, supervisor):
    @lru_cache(maxsize=16384)
    def choose(signals, paid):
        tick = len(signals) - 1
        code = risk._key(signals, dict(paid), tick)
        for layer in tables[tick, tuple(t for t, _ in paid)]:
            if code in layer:
                q = layer[code].copy()
                break
            code //= 128
        else:
            raise ValueError("Missing history backoff")
        prior = supervisor("risk_sl", signals, paid)
        default = risk.QUERY if prior.value is not None else "CAW".index(prior.fallback)
        q[default] -= MARGIN
        stop = int(q[:2].argmin())
        fallback = int(q[:3].argmin())
        raw = None
        if len(paid) < 2 and (not paid or paid[-1][0] != tick):
            raw = round(float(q[fallback] - q[risk.QUERY]), 6)
        return Choice("CAW"[fallback], "CA"[stop], float(q[stop] - q[risk.WAIT]), raw,
                      raw if raw is not None and raw > 0 else None)
    return choose
