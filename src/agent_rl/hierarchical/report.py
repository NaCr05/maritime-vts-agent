"""Replay recorded decisions against derived AIS evidence and aggregate paired trials."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

from ..hybrid.horizon import WIDTH, joint
from ..hybrid.metrics import write_csv
from . import benchmark as b
from .analysis import export
from .__main__ import settings
from .data import load
from .manager import Option, TARGETS, options
from .metrics import report


def replay(audit, budget, route, policy):
    """Check option boundaries, proof, costs and scope without fitting models."""
    state = audit.start(budget)
    primitive = policy in b.FLAT or policy in b.STAGED
    paid = [0, 0]
    if not route or primitive and len(route) != 1:
        raise ValueError("Missing or malformed plan")
    for target, cap, steps in route:
        if type(cap) is not int or not steps:
            raise ValueError("Invalid allowance or empty option")
        if primitive:
            if target != "primitive" or cap != budget:
                raise ValueError("Invalid primitive plan")
        elif Option(target, cap) not in options(state):
            raise ValueError("Invalid delegation")
        if policy == "order_only" and (target == "joint" or cap != min(state.remaining, 6)):
            raise ValueError("Expected a fixed subtask allowance")
        if policy == "budget_only" and target != TARGETS[state.calls[0] // WIDTH]:
            raise ValueError("Expected fixed task order")
        scope = None if target in ("joint", "primitive") else TARGETS.index(target)
        left = cap
        for index in steps:
            if type(index) is not int or index not in state.calls:
                raise ValueError("Illegal tool action")
            block = index // WIDTH
            if scope is not None and block != scope:
                raise ValueError("Worker left its subtask")
            if policy in b.STAGED and state.calls[0] // WIDTH != block:
                raise ValueError("Incorrect staged order")
            price = state.cells[index].price
            left -= price
            if left < 0:
                raise ValueError("Excess spending")
            paid[block] += price
            state = audit.step(state, index)
        if any((scope is None or i // WIDTH == scope) and state.cells[i].price <= left for i in state.calls):
            raise ValueError("Early exit from an unfinished option")
    if state.calls or state.proof is not None and state.proof != audit.truth:
        raise ValueError("Incomplete plan or invalid proof")
    return state.proof, sum(paid), sum(len(r[2]) for r in route), paid[0]


def _update(counter, route, anomaly_cost, certified):
    counter["traces"] += 1
    counter["certified"] += int(certified)
    counter["options"] += len(route)
    counter["anomaly_cost"] += anomaly_cost
    first = route[0][0]
    counter["first_" + first] += 1
    counter["hands_back"] += int(len(route) > 1)
    for target, cap, _ in route:
        if target != "joint":
            counter["local"] += 1
            counter["cap_" + (str(cap) if cap in (2, 4, 6) else "other")] += 1


def verified(directory, data, routing, totals):
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    budget = raw["budget"]
    if budget not in b.BUDGETS or type(raw["smoke"]) is not bool:
        raise ValueError("Unexpected settings")
    config = settings(budget, raw["smoke"])
    if raw != json.loads(json.dumps(config)):
        raise ValueError("Unsupported run configuration")
    seeds = config["seeds"]
    expected = {(name, s) for name in b.METHODS for s in (seeds if name in b.STOCHASTIC else (None,))}
    cases = {}
    for split in config["splits"]:
        for tape, failure in config["tapes"]:
            for pair in data[split][:15 if raw["smoke"] else None]:
                cases[split, tape, failure, str(pair[0].vessels[0])] = pair

    def case_key(r):
        return r["split"], r["tape"], r["failure"], r["vessel"]

    with (directory / "traces.jsonl").open(encoding="utf-8") as stream:
        for key, records in groupby(map(json.loads, stream), case_key):
            split, tape, failure, _ = key
            if key not in cases:
                raise ValueError("Unexpected or repeated case")
            audit = joint(*cases.pop(key), seed=tape, failure=failure)
            remaining = expected.copy()
            cache = {}
            for row in records:
                name, seed = row["policy"], row["seed"]
                if row["budget"] != budget or (name, seed) not in remaining:
                    raise ValueError("Invalid budget, policy or seed")
                remaining.remove((name, seed))
                route = row.pop("route")
                if any(type(cap) is not int or any(type(i) is not int for i in indices)
                       for _, cap, indices in route):
                    raise ValueError("Malformed route")
                # Identical plans on one vessel and failure tape share a proof.
                mode = "flat" if name in b.FLAT else "staged" if name in b.STAGED else name
                token = mode, tuple((k, cap, tuple(indices)) for k, cap, indices in route)
                if token not in cache:
                    cache[token] = replay(audit, budget, route, name)
                decision, cost, count, anomaly = cache[token]
                if (decision, cost, count, decision is not None) != (
                        row["decision"], row["credits"], row["calls"], row["certified"]):
                    raise ValueError("Incorrect answer, cost or call count")
                totals["traces"] += 1
                totals["calls"] += count
                if name in ("hrl", "manager_sl"):
                    _update(routing[split, budget, failure, name], route, anomaly, row["certified"])
                for s in seeds if seed is None else (seed,):
                    yield dict(row, seed=s)
            if remaining:
                raise ValueError("Missing policies or seeds")
    if cases:
        raise ValueError(f"Missing {len(cases)} case evaluations")


def save(directories, destination, draws=10000):
    data = load()
    routing, totals = defaultdict(Counter), Counter()
    rows = (row for d in directories for row in verified(d, data, routing, totals))
    report(rows, destination, draws=draws, pooled_only=True)
    counts = ("traces", "certified", "first_joint", "first_anomaly", "first_voyage",
              "hands_back", "options", "local", "cap_2", "cap_4", "cap_6", "cap_other", "anomaly_cost")
    routes = [dict(split=k[0], budget=k[1], failure=k[2], policy=k[3], **{c: v[c] for c in counts})
              for k, v in sorted(routing.items())]
    with (destination / "routing.csv").open("x", encoding="utf-8", newline="") as stream:
        write_csv(stream, routes)
    export(directories, destination)
    print("Verified", totals["traces"], "policy runs and", totals["calls"], "tool calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.directories, args.output)
