"""Disjoint vessel splits, experiment manifests and deterministic trace verification."""
from dataclasses import asdict, dataclass
import json

from ..multitool.data import components, load_tasks, split_tasks
from ..multitool.env import Call, Prices, acquire, initial
from . import long, short, staged
from .experts import transitions
from .horizon import build, joint
from .metrics import summarize, write_csv
from .routing import ANCHOR, FQ, Q, SL, UNIT

BUDGETS = {"short": (2, 3), **long.BUDGETS, "staged": long.BUDGETS["joint"]}


@dataclass(frozen=True)
class Config:
    goals: tuple = tuple(BUDGETS)
    splits: tuple = ("grouped", "2020")
    seeds: tuple = (0, 1, 2, 3, 4)
    short_episodes: int = 2000
    long_episodes: int = 500
    tape_seed: int = 17
    failure: float = 0.2

    def __post_init__(self):
        for items in (self.goals, self.splits, self.seeds):
            if not items or len(set(items)) != len(items):
                raise ValueError("Choose distinct nonempty goals, splits and seeds")
        if set(self.goals) - set(BUDGETS) or set(self.splits) - {"grouped", "2020"}:
            raise ValueError("Unknown goal or split")
        if type(self.tape_seed) is not int or any(type(i) is not int for i in self.seeds):
            raise ValueError("Use integer seeds")
        if any(type(i) is not int or i < 1 for i in (self.short_episodes, self.long_episodes)):
            raise ValueError("Use positive episode counts")
        if type(self.failure) not in (int, float) or not 0 <= self.failure <= 1:
            raise ValueError("Failure probability must be in [0, 1]")


def scope(tasks, split):
    folds = split_tasks(tasks, split)
    groups = components([x for fold in folds for x in fold.test])
    return folds, groups


def experiments(config):
    for goal in config.goals:
        kinds = {"joint": ("joint",), "staged": ("joint",), "short": ("all",)}.get(goal, ("anomaly", "voyage"))
        for budget in BUDGETS[goal]:
            for kind in kinds:
                for split in config.splits:
                    yield goal, budget, kind, split


def run(query, config):
    tasks = load_tasks(query.loader)
    for goal, budget, kind, split in experiments(config):
        folds, groups = scope(tasks, split)
        for number, fold in enumerate(folds):
            if goal == "short":
                stream = short.evaluate(fold, budget, query, config.seeds, config.short_episodes)
            elif goal == "staged":
                stream = staged.evaluate(fold, budget, config.tape_seed, config.failure,
                                         config.seeds, config.long_episodes)
            else:
                stream = long.evaluate(fold, kind, goal, budget, config.tape_seed, config.failure,
                                       config.seeds, config.long_episodes)
            for case, _, diagnostics, traces in stream:
                yield dict(kind="joint" if kind == "joint" else case.question.kind,
                           goal=goal, vessels=list(case.vessels), month=case.month, diagnostics=diagnostics,
                           traces=traces, fold=number, budget=budget, split=split, group=groups[case.vessels[0]])
        transitions.cache_clear()


def _verify_trace(backend, trace, name, budget, goal, anchor):
    is_short = goal == "short"
    state = initial(backend.question, budget, Prices()) if is_short else backend.start(budget)
    prefix = 1 if is_short else 2
    required = anchor["steps"][:prefix] if name in ("hybrid", "no_rl") else []
    if trace["steps"][:len(required)] != required:
        raise ValueError("Missing shared query prefix")
    expert = None
    block_steps = [0, 0]
    block_paid = [0, 0]
    selected = [None, None]
    for i, step in enumerate(trace["steps"]):
        if state.proof is not None:
            raise ValueError("Unnecessary call after proof")
        pool = {"hybrid": (ANCHOR, SL, FQ, Q), "no_rl": (ANCHOR, SL)}.get(name, (name,))
        if goal == "staged":
            block = (step["part"] - 1) // staged.WIDTH
            if state.calls[0] // staged.WIDTH != block:
                raise ValueError("Wrong subtask order")
            available = [j for j in state.calls if j // staged.WIDTH == block]
            cheapest = min(state.cells[j].price for j in available)
            limit = staged.LOCAL_LIMIT - block_paid[block]
            if cheapest > limit:
                expected = "cheap_first"
                idx = min(available, key=lambda j: (state.cells[j].price, state.cells[j].stage != "scan", j))
                if step["part"] != idx + 1:
                    raise ValueError("Wrong fallback action")
            elif block_steps[block] < 2 and name in ("hybrid", "no_rl"):
                expected = ANCHOR
            else:
                if selected[block] is None:
                    selected[block] = step["expert"]
                expected = selected[block]
                if expected not in pool or step["price"] > limit:
                    raise ValueError("Invalid subpolicy")
            if step["expert"] != expected:
                raise ValueError("Wrong subtask expert")
            block_steps[block] += 1
            block_paid[block] += step["price"]
        elif i >= len(required):
            if step["expert"] not in pool or expert is not None and expert != step["expert"]:
                raise ValueError("Inconsistent expert hand-off")
            expert = step["expert"]
        if is_short:
            action = Call(**step["call"])
            state = acquire(backend, state, action)
            expected = dict(expert=step["expert"], call=asdict(action),
                            remaining=state.remaining, bounds=list(state.bounds))
        else:
            index = step["part"] - 1
            after = backend.step(state, index)
            expected = long.evidence(state, index, after, step["expert"])
            state = after
        if step != expected:
            raise ValueError("Evidence mismatch")
    cost = budget - state.remaining
    reward = round(float(state.proof is not None) - cost * UNIT, 12)
    if not is_short and state.calls:
        raise ValueError("Incomplete investigation")
    if (trace["decision"], trace["credits"], trace["reward"]) != (state.proof or "abstain", cost, reward):
        raise ValueError("Wrong decision, cost or reward")


def verify(rows, tasks, config):
    """Replay every decision and require complete test coverage, with no duplicates."""
    pending = {}
    by_task = {(x.question.kind, x.vessels, x.month): x for x in tasks}
    for goal, budget, kind, split in experiments(config):
        folds, groups = scope(tasks, split)
        for number, fold in enumerate(folds):
            for case in fold.test:
                source = "anomaly" if kind == "joint" else kind
                if kind == "all" or case.question.kind == source:
                    key = (split, goal, budget, "joint" if kind == "joint" else case.question.kind,
                           case.vessels, case.month)
                    pending[key] = case, number, groups[case.vessels[0]]
    count = 0
    for i, row in enumerate(rows, 1):
        try:
            goal, budget = row["goal"], row["budget"]
            key = row["split"], goal, budget, row["kind"], tuple(row["vessels"]), row["month"]
            case, fold, group = pending.pop(key)
            if (row["fold"], row["group"]) != (fold, group):
                raise ValueError("Group mismatch")
            names = {"fixed", ANCHOR, SL, FQ, Q, "no_rl", "hybrid"}
            if goal == "short":
                backend = case
                diagnostics = short.difficulty(case, budget)
            else:
                names.add("cheap_first")
                settings = dict(seed=config.tape_seed, failure=config.failure)
                if goal in ("joint", "staged"):
                    backend = joint(case, by_task["voyage", case.vessels, case.month], **settings)
                else:
                    backend = build(case, goal, **settings)
                cost = backend.minimum(backend.start(budget))
                diagnostics = dict(feasible=cost <= budget, min_credits=cost, min_calls=backend.min_calls)
            if row["diagnostics"] != diagnostics or set(row["traces"]) != names:
                raise ValueError("Inconsistent diagnostics or policies")
            for name, traces in row["traces"].items():
                if len(traces) != (len(config.seeds) if name in (Q, "hybrid") else 1):
                    raise ValueError("Incomplete seed coverage")
                for trace in traces:
                    _verify_trace(backend, trace, name, budget, goal, row["traces"][ANCHOR][0])
                    count += 1
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Bad record at line {i}: {exc}") from exc
    if pending or not count:
        raise ValueError(f"Incomplete run, missing {len(pending)} cases")
    return count


def report(rows, directory, config):
    summary, paired = summarize(rows)
    for filename, records in (("summary.csv", summary), ("paired.csv", paired)):
        with (directory / filename).open("x", encoding="utf-8", newline="") as stream:
            write_csv(stream, records)
    with (directory / "config.json").open("x", encoding="utf-8") as stream:
        json.dump(asdict(config), stream, indent=2)
        stream.write("\n")
