"""Run the matched streaming benchmark. Write one self-contained new run directory."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from .data import HELD_OUT, load
from .env import BUDGET, SCENARIOS, TASKS, Detail, Stream
from .metrics import report
from .policy import K, POLICIES, SEEDS, choose, fit, tune

TAPES = {"nominal": (29, 53, 83), "outage": (29,), "high_risk": (29,)}
FIELDS = ("split", "task", "scenario", "policy", "seed", "tape", "vessel",
          "target", "alert", "tick", "queries", "failures", "loss", "path")


def rollout(case, task, scenario, tape, policy, estimate, setting=None, *, capture=False):
    env = Stream(case, task, tape, SCENARIOS[scenario])
    path, steps = [], []
    while env.alert is None:
        state = env.state
        action = choose(estimate, policy, state, setting)
        path.append(action[0].upper())
        fee = env.act(action)
        if capture:
            detail = state.detail
            steps.append(dict(tick=state.tick, bulletin=state.bulletins[-1],
                              detail=asdict(detail) if isinstance(detail, Detail) else detail,
                              remaining=BUDGET - len(state.replies), action=action, cost=fee / 1000))
    while env.outcome is None:
        env.advance()
    row = dict(task=task, scenario=scenario, policy=policy, tape=tape, vessel=case.case_id,
               target=env.outcome, alert=env.alert, tick=env.state.tick, queries=len(env.state.replies),
               failures=sum(x == "failed" for _, x in env.state.replies),
               loss=env.cost / 1000, path="".join(path))
    return row, steps


def _example(row, case, steps):
    future = case.minutes[60:]
    fields = ("split", "task", "scenario", "policy", "seed", "tape", "target", "loss")
    return dict(case_id=case.case_id, **{k: row[k] for k in fields}, steps=steps,
                report_minutes=20 - future.count("."), slow_minutes=future.count("0"))


def _rows(data, seeds, schedules, settings, examples, writer):
    for task in TASKS:
        for seed in seeds:
            estimate = fit(data["train"], task, seed)
            selected = tune(estimate, data["validation"], task)
            settings.append(dict(task=task, seed=seed, **selected))
            for split in HELD_OUT:
                for scenario, tapes in schedules.items():
                    for tape in tapes:
                        for policy in POLICIES:
                            capture = (policy == "rl" and scenario == "nominal"
                                       and seed == seeds[0] and tape == tapes[0])
                            for case in data[split]:
                                row, steps = rollout(case, task, scenario, tape, policy, estimate,
                                                     selected.get(policy), capture=capture)
                                row.update(seed=seed, split=split)
                                if capture:
                                    # Pick by behavior, including one error, never by low loss.
                                    tags = (row["tick"] == 0, 0 < row["tick"] < 5, row["tick"] == 5,
                                            row["queries"] > 0, row["failures"] > 0,
                                            row["target"] != row["alert"])
                                    for i, match in enumerate(tags):
                                        if match and (task, i) not in examples:
                                            examples[task, i] = _example(row, case, steps)
                                writer.writerow([int(row[k]) if k in ("target", "alert") else row[k]
                                                 for k in FIELDS])
                                yield row
            estimate.cache_clear()
            print(f"Finished {task} seed {seed}", flush=True)


def run(data, directory, *, seeds=SEEDS, schedules=TAPES, draws=10000):
    settings, examples = [], {}
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "paths.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        report(_rows(data, seeds, schedules, settings, examples, writer), directory, draws=draws)
    unique = {(r["task"], r["case_id"]): r for r in examples.values()}
    protocol = dict(seeds=seeds, schedules=schedules, draws=draws, neighbors=K,
                    prices={s: asdict(SCENARIOS[s]) for s in schedules},
                    policies=POLICIES, settings=settings,
                    primary="summer / slow / nominal vs adaptive_sl and one_step",
                    stability="Positive lower 95% bounds and all run means favorable against both "
                              "comparators across both tasks and all three nominal holdouts")
    for name, payload in [("protocol", protocol), ("examples", list(unique.values()))]:
        with (directory / f"{name}.json").open("x", encoding="utf-8") as f:
            print(json.dumps(payload, indent=2), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Small pipeline check only")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    splits = load()
    if args.smoke:
        run({s: cases[:80] for s, cases in splits.items()}, args.output, seeds=SEEDS[:1],
            schedules={"nominal": TAPES["nominal"][:1]}, draws=100)
    else:
        run(splits, args.output)
