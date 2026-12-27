"""Re-execute tool sequences against local AIS data without querying a provider."""
from dataclasses import asdict, dataclass
import json

from .env import Call, Prices, ToolEnv


@dataclass(frozen=True)
class Trace:
    calls: tuple[Call, ...]
    decision: str
    outcome: str
    reward: float
    credits: int
    evidence: tuple[dict, ...]


def rollout(case, policy, budget, prices=Prices()):
    env = ToolEnv(case, budget, prices)
    state = env.reset()
    calls, evidence = [], []
    reward = 0.0
    while True:
        action = policy(state)
        step = env.step(action)
        reward += step.reward
        state = step.observation
        if step.done:
            return Trace(tuple(calls), action, step.outcome, round(reward, 12),
                         budget - state.remaining, tuple(evidence))
        calls.append(action)
        evidence.append(dict(remaining=state.remaining, bounds=state.bounds,
                             cells=[(x.low, x.high, None if x.bits is None else hex(x.bits))
                                    for x in state.cells]))


def record(case, trace, budget, prices, report_seed, **metadata):
    return dict(**metadata, task=case.question.kind, month=case.month, vessels=case.vessels,
                claims=case.question.claims, sizes=case.question.sizes, report_seed=report_seed,
                budget=budget, prices=asdict(prices), trace=asdict(trace))


def replay(stream, cases, report_seed=17):
    lookup = {(x.question.kind, x.month, x.vessels): x for x in cases}
    count = 0
    for count, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
            case = lookup[row["task"], row["month"], tuple(row["vessels"])]
            saved = row["trace"]
            actions = iter([*(Call(**r) for r in saved["calls"]), saved["decision"]])
            prices = Prices(**row["prices"])
            trace = rollout(case, lambda _: next(actions), row["budget"], prices)
            expected = record(case, trace, row["budget"], prices, report_seed)
            if any(row[k] != v for k, v in json.loads(json.dumps(expected)).items()):
                raise ValueError("Scope, evidence or reward differs")
        except (KeyError, ValueError, TypeError, IndexError, StopIteration) as exc:
            raise ValueError(f"Invalid record at line {count}: {exc}") from exc
    if not count:
        raise ValueError("No trajectories")
    return count
