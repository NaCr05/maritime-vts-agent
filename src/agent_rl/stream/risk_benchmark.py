"""Paired training, validation, replay and query-bypass evaluation."""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

from .benchmark import FIELDS, TAPES
from .data import HELD_OUT, load
from .env import DEADLINE, SCENARIOS, TASKS, Stream
from .policy import SEEDS, choose, fit, tune
from .risk import (CAPS, FOLDS, PENALTIES, VALIDATION_TAPE, decide, fit_risk, select)
from .risk_metrics import report

LEGACY = ("fixed", "adaptive_sl", "one_step", "rl")
POLICIES = LEGACY + ("voi", "risk_rl", "risk_sl", "risk_voi")
COLUMNS = FIELDS + ("waste", "bypass")


def legacy(estimate, settings):
    """Preserve the earlier policy, masking only the current query if requested."""
    def act(state, policy, blocked=False):
        action = choose(estimate, policy, state, settings.get(policy))
        if not blocked or action != "query":
            return action
        if policy == "adaptive_sl" and state.tick < DEADLINE:
            return "wait"
        losses, columns = estimate(state)
        options = columns.get(policy, columns["stop"])
        return min((a for a in options if a != "query"), key=lambda a: losses[options[a]])

    return act


def controller(old, models, prices, selected):
    new = decide(models, prices)

    @lru_cache(maxsize=65536)
    def act(state, policy, blocked=False):
        if policy in LEGACY:
            return old(state, policy, blocked)
        return new(state, selected[policy], blocked)

    return act


def _play(env, act, policy, skip=None):
    actions = []
    while env.alert is None:
        action = act(env.state, policy, len(actions) == skip)
        if action == "query" and len(actions) == skip:
            raise ValueError("Bypass must choose a non-query action")
        actions.append(action[0].upper())
        env.act(action)
    while env.outcome is None:
        env.advance()
    return "".join(actions)


def evaluate(case, task, scenario, tape, policy, act):
    """Post-hoc diagnostics never enter validation, policy features or rewards."""
    prices = SCENARIOS[scenario]
    env = Stream(case, task, tape, prices)
    path = _play(env, act, policy)
    alternatives, waste = [], 0
    for i, action in enumerate(path):
        if action != "Q":
            continue
        other = Stream(case, task, tape, prices)
        alternative = _play(other, act, policy, i)
        if alternative[:i] != path[:i]:
            raise ValueError("Counterfactual prefix changed")
        alternatives.append(alternative)
        waste += int(other.cost <= env.cost)
    return dict(task=task, scenario=scenario, policy=policy, tape=tape, vessel=case.case_id,
                target=env.outcome, alert=env.alert, tick=env.state.tick, queries=len(env.state.replies),
                failures=sum(x == "failed" for _, x in env.state.replies), loss=env.cost / 1000,
                path=path, waste=waste, bypass="|".join(alternatives))


def _rows(data, seeds, schedules, settings, writer):
    for task in TASKS:
        for seed in seeds:
            estimate = fit(data["train"], task, seed)
            original = tune(estimate, data["validation"], task)
            old = legacy(estimate, original)
            for scenario, tapes in schedules.items():
                prices = SCENARIOS[scenario]
                models = fit_risk(data["train"], task, seed, prices)
                selected, audit = select(models, data["validation"], task, prices)
                settings.append(dict(task=task, seed=seed, scenario=scenario,
                                     legacy=original, validation=audit))
                act = controller(old, models, prices, selected)
                for split in HELD_OUT:
                    for tape in tapes:
                        for policy in POLICIES:
                            for case in data[split]:
                                row = evaluate(case, task, scenario, tape, policy, act)
                                row.update(seed=seed, split=split)
                                writer.writerow([int(row[k]) if k in ("target", "alert") else row[k]
                                                 for k in COLUMNS])
                                yield row
                act.cache_clear()
            estimate.cache_clear()
            print(f"Finished {task} seed {seed}", flush=True)


def run(data, directory, *, seeds=SEEDS, schedules=TAPES, draws=10000):
    panels = ("train", "validation", *HELD_OUT)
    ids = [case.case_id for split in panels for case in data[split]]
    if len(ids) != len(set(ids)) or any(not data[s] for s in panels):
        raise ValueError("Need nonempty disjoint vessel panels")
    directory.mkdir(parents=True, exist_ok=False)
    settings = []
    with (directory / "paths.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        report(_rows(data, seeds, schedules, settings, writer), directory, draws=draws)
    protocol = dict(seeds=seeds, schedules=schedules, folds=FOLDS, draws=draws, penalties=PENALTIES,
                    validation_tape=VALIDATION_TAPE, caps_fnr_fpr=CAPS,
                    prices={s: asdict(SCENARIOS[s]) for s in schedules},
                    policies=POLICIES, settings=settings,
                    primary="nominal / risk_voi vs risk_sl on all six task and split pairs",
                    stable="Each panel must have all runs jointly improving loss, FNR and waste "
                           "and strictly positive lower paired 95% bounds for those metrics")
    with (directory / "protocol.json").open("x", encoding="utf-8") as f:
        print(json.dumps(protocol, indent=2), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    data = load()
    if args.smoke:
        run({s: cases[:100] for s, cases in data.items()}, args.output, seeds=SEEDS[:1],
            schedules={"nominal": TAPES["nominal"][:1]}, draws=100)
    else:
        run(data, args.output)
