"""Record and replay decisions without giving policies access to simulator state."""
from dataclasses import asdict, dataclass
import json

from .env import Decision, WindowEnv


@dataclass(frozen=True)
class Trace:
    queries: tuple[int, ...]
    decision: Decision
    outcome: str
    bounds: tuple[int, int]
    visible: tuple[int | None, ...]
    reward: float

    @property
    def certified(self):
        return self.outcome == "certified"


def rollout(env, policy) -> Trace:
    state = env.reset()
    queries = []
    reward = 0.0
    while True:
        action = policy(state)
        step = env.step(action)
        reward += step.reward
        state = step.observation
        if step.done:
            return Trace(tuple(queries), action, step.outcome, state.bounds, state.low, round(reward, 12))
        queries.append(action)


def record(stream, case, trace, *, split, method, run, config):
    """Identifiers are added after rollout for audit. No raw positions are written."""
    row = dict(split=split, method=method, run=run, vessel=case.vessel, month=case.month,
               sizes=case.sizes, config=config, trace=asdict(trace))
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def replay(stream, cases):
    """Re-execute the query sequence, including the evidence and terminal reward."""
    lookup = {(x.vessel, x.month): x for x in cases}
    count = 0
    for count, line in enumerate(stream, 1):
        try:
            row = json.loads(line)
            case = lookup[row["vessel"], row["month"]]
            saved = row["trace"]
            env = WindowEnv(case, **row["config"])
            actions = iter([*saved["queries"], saved["decision"]])
            actual = rollout(env, lambda _: next(actions))
            if list(case.sizes) != row["sizes"] or json.loads(json.dumps(asdict(actual))) != saved:
                raise ValueError("Evidence or reward differs")
        except (KeyError, TypeError, ValueError, IndexError, StopIteration) as exc:
            raise ValueError(f"Invalid replay at line {count}: {exc}") from exc
    if not count:
        raise ValueError("No traces to replay")
    return count
