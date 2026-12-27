"""Offline AIS multi-tool benchmark. Use --help for controls."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import sys

from src.ais_query import AISQuery
from .benchmark import COVER, evaluate, summarize
from .data import LocalTools, components, load_tasks, split_tasks
from .env import Prices, SOURCES
from .policies import Planners, train_q
from .rollout import replay, rollout


def _write(stream, rows, fields, header):
    writer = csv.DictWriter(stream, fieldnames=[*fields, *rows[0]], lineterminator="\n")
    if header:
        writer.writeheader()
    for row in rows:
        writer.writerow({**fields, **row})
    stream.flush()


def benchmark(args, query, cases):
    prices = Prices(args.batch, args.index, args.unit)
    if max(args.budgets) * prices.unit >= 1 or args.episodes < 0 or (args.k is not None and args.k < 1):
        raise ValueError("Use a total penalty below 1, non-negative episodes and a positive k")
    if any(len(set(items)) != len(items) for items in (args.splits, args.budgets, args.seeds)):
        raise ValueError("Choose distinct splits, budgets and seeds")
    with ExitStack() as stack:
        summary, pairs, traces, validation = sys.stdout, None, None, None
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            paths = [args.output / file for file in ("summary.csv", "paired.csv", "traces.jsonl")]
            if args.k is None:
                paths.append(args.output / "selected-k.csv")
            if any(p.exists() for p in paths):
                raise ValueError("Use an output directory without existing results")
            streams = [stack.enter_context(p.open("x", encoding="utf-8", newline="")) for p in paths]
            summary, pairs, traces = streams[:3]
            if len(streams) > 3:
                validation = streams[3]
        header = True
        for split in args.splits:
            for budget in args.budgets:
                fields = dict(split=split, budget=budget, batch=args.batch, index=args.index,
                              unit=args.unit, k=args.k if args.k is not None else "inner", episodes=args.episodes,
                              seeds=" ".join(map(str, args.seeds)), report_seed=args.report_seed)
                choices = []
                rows = evaluate(cases, split, budget, k=args.k, episodes=args.episodes, prices=prices,
                                seeds=args.seeds, stream=traces, report_seed=args.report_seed, ais_query=query,
                                choices=choices)
                scores, deltas = summarize(rows)
                _write(summary, scores, fields, header)
                if pairs:
                    _write(pairs, deltas, fields, header)
                if validation:
                    _write(validation, choices, fields, header)
                header = False
                print(f"{split} budget {budget} | {len(rows)} questions", file=sys.stderr)
    if args.output:
        print(f"Results saved in {args.output}")


def sensitivity(query):
    """Repeat the deterministic policies with one controlled change at a time."""
    conditions = [
        # k, monthly detail cost, index cost, penalty, simulated report seed
        (10, 2, 1, 0.02, 17), (5, 2, 1, 0.02, 17), (20, 2, 1, 0.02, 17),
        (10, 3, 1, 0.02, 17), (10, 2, 2, 0.02, 17), (10, 2, 1, 0.1, 17),
        (10, 2, 1, 0.02, 29), (10, 2, 1, 0.02, 53),
    ]
    samples = {}
    rows = []
    for k, batch, index, unit, seed in conditions:
        if seed not in samples:
            samples[seed] = load_tasks(query.loader, report_seed=seed)
        for split in ("grouped", "2020"):
            for budget in (2, 3):
                series = evaluate(samples[seed], split, budget, prices=Prices(batch, index, unit),
                                  k=k, episodes=0, report_seed=seed)
                totals = {m: round(sum(float(x.scores[m][COVER]) for x in series), 6)
                          for m in series[0].scores}
                rows.append(dict(split=split, budget=budget, k=k, batch=batch, index=index,
                                 unit=unit, report_seed=seed, **totals))
    _write(sys.stdout, rows, {}, True)


def demo(args, query, tasks):
    case = next((x for x in tasks if x.question.kind == args.task
                 and (args.vessel is None or args.vessel in x.vessels)
                 and (not args.month or x.month == args.month)), None)
    if case is None:
        raise ValueError("No matching vessel-month for this task")
    fold = next(f for f in split_tasks(tasks) if case in f.test)
    train = [x for x in fold.train if x.question.kind == args.task]
    if args.policy == "q_learning":
        policy = train_q(train, args.budget, seed=0)
    else:
        policy = Planners(train, args.budget, components(fold.train)).policies()[args.policy]
    trace = rollout(LocalTools(query, case), policy, args.budget)
    print(f"{args.task} | {case.vessels} {case.month} | sizes {case.question.sizes} | claims {case.question.claims}")
    for call, evidence in zip(trace.calls, trace.evidence):
        print(f"{call} -> bounds {evidence['bounds']}, remaining {evidence['remaining']}")
    print(f"{trace.decision} ({trace.outcome}) | credits {trace.credits} | return {trace.reward}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sensitivity", help="print certified counts under alternative prices, k and reports")
    run = commands.add_parser("benchmark", help="fit the policies and run held-out local tools")
    run.add_argument("--splits", nargs="+", choices=("grouped", "2020"), default=["grouped", "2020"])
    run.add_argument("--budgets", nargs="+", type=int, choices=range(1, 5), default=[2, 3])
    run.add_argument("--batch", type=int, default=2, help="cost of one full detail query")
    run.add_argument("--index", type=int, default=1, help="cost of counts or speed ranges")
    run.add_argument("--unit", type=float, default=0.02, help="reward penalty per credit")
    neighbors = run.add_mutually_exclusive_group()
    neighbors.add_argument("--k", type=int, default=10)
    neighbors.add_argument("--tune-k", dest="k", action="store_const", const=None,
                           help="select k from 10, 5 and 20 by inner grouped validation reward")
    run.add_argument("--episodes", type=int, default=2000, help="per fold, task and seed, 0 skips tabular Q")
    run.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    run.add_argument("--output", type=Path)
    check = commands.add_parser("replay", help="verify every saved tool result and reward against the index")
    check.add_argument("path", type=Path)
    show = commands.add_parser("demo", help="print a grouped-test trace")
    show.add_argument("--task", choices=tuple(SOURCES), default="anomaly")
    show.add_argument("--vessel", type=int)
    show.add_argument("--month")
    show.add_argument("--budget", type=int, choices=range(1, 5), default=3)
    show.add_argument("--policy", choices=("fixed", "knn_static", "knn_replan", "supervised", "fitted_q", "q_learning"),
                      default="fitted_q")
    for p in (run, check, show):
        p.add_argument("--report-seed", type=int, default=17)
    args = parser.parse_args(argv)
    try:
        query = AISQuery().load()
        if args.command == "sensitivity":
            return sensitivity(query)
        tasks = load_tasks(query.loader, report_seed=args.report_seed)
        if args.command == "benchmark":
            benchmark(args, query, tasks)
        elif args.command == "demo":
            demo(args, query, tasks)
        else:
            with args.path.open(encoding="utf-8") as stream:
                print(f"Verified {replay(stream, tasks, args.report_seed)} multi-tool traces")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
