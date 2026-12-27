"""Run the controlled AIS benchmark, inspect a case, or validate saved traces."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import sys

from .benchmark import evaluate, summarize
from .data import hold_out_year, leave_one_vessel_out, load_cases
from .env import WindowEnv
from .policies import QueryPolicies, by_order
from .rollout import replay


def benchmark(args, cases):
    with ExitStack() as stack:
        stream = None
        output = sys.stdout
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            summary_path = args.output / "summary.csv"
            trace_path = args.output / "traces.jsonl"
            if summary_path.exists() or trace_path.exists():
                raise ValueError("Choose an output directory without existing summary or trace files")
            output = stack.enter_context(summary_path.open("x", newline="", encoding="utf-8"))
            stream = stack.enter_context(trace_path.open("x", encoding="utf-8", newline="\n"))
        writer = None
        for split in args.splits:
            for budget in args.budgets:
                folds = leave_one_vessel_out(cases) if split == "loo" else [hold_out_year(cases)]
                rows = evaluate(folds, split=split, budget=budget, cost=args.cost, threshold=args.threshold,
                                k=args.k, episodes=args.episodes, seeds=args.seeds, stream=stream)
                for metrics in summarize(rows):
                    row = dict(split=split, budget=budget, cost=args.cost, threshold=args.threshold,
                               k=args.k, episodes=args.episodes, seeds=" ".join(map(str, args.seeds)), **metrics)
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow({k: round(float(v), 6) if isinstance(v, float) else v
                                     for k, v in row.items()})
                output.flush()
                print(f"Evaluated {split}, budget {budget}, {len(rows)} cases", file=sys.stderr)
    if args.output:
        print(f"Wrote {summary_path} and {trace_path}")


def demo(args, cases):
    case = next((c for c in cases if (c.vessel, c.month) == (args.vessel, args.month)), None)
    if case is None:
        raise ValueError("No observations for that vessel and month")
    train = tuple(c for c in cases if c.vessel != args.vessel)
    env = WindowEnv(case, args.budget)
    if args.windows:
        order = [i - 1 for i in args.windows]
        if len(set(order)) != len(order) or len(order) > args.budget:
            raise ValueError("Supply distinct windows within the budget")
        def policy(state):
            return state.proof or next((i for i in order if i in state.queries), "abstain")
    else:
        policies = QueryPolicies(train, args.budget).policies()
        policies["chronological"] = by_order(range(1, 5))
        policy = policies[args.policy]

    state = env.reset()
    reward = 0.0
    total = sum(state.sizes)
    print(f"Vessel {case.vessel}, {case.month}. Are at least {state.required} of {total} samples below 0.5 kn?")
    while True:
        low, high = state.bounds
        print(f"Visible counts {state.low}, possible share [{low/total:.2%}, {high/total:.2%}]")
        action = policy(state)
        step = env.step(action)
        state = step.observation
        reward += step.reward
        if step.done:
            print(f"Decision {action}, {step.outcome}, return {reward:.2f}")
            return
        print(f"Query window {action + 1}, {state.remaining} queries left")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("benchmark", help="print a CSV or save metrics and replayable traces")
    run.add_argument("--splits", nargs="+", choices=["loo", "2020"], default=["loo", "2020"])
    run.add_argument("--budgets", nargs="+", type=int, choices=range(1, 5), default=[2, 3])
    run.add_argument("--threshold", type=float, default=0.5, help="target share of low-speed samples")
    run.add_argument("--cost", type=float, default=0.02, help="penalty per extra query")
    run.add_argument("--k", type=int, default=10)
    run.add_argument("--episodes", type=int, default=2000, help="per seed and fold, 0 skips tabular Q")
    run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    run.add_argument("--output", type=Path)
    check = commands.add_parser("replay", help="check all recorded queries, evidence and rewards")
    check.add_argument("path", type=Path)
    show = commands.add_parser("demo", help="trace one held-out vessel-month")
    show.add_argument("--vessel", type=int, default=18334)
    show.add_argument("--month", default="2017-12")
    show.add_argument("--budget", type=int, choices=range(1, 5), default=2)
    choices = show.add_mutually_exclusive_group()
    choices.add_argument("--policy", choices=["chronological", "knn_static", "knn_replan",
                                              "supervised", "fitted_q"], default="fitted_q")
    choices.add_argument("--windows", type=int, nargs="+", choices=range(2, 6), help="one-based query order")
    args = parser.parse_args(argv)
    try:
        cases = load_cases()
        if args.command == "replay":
            with args.path.open(encoding="utf-8") as stream:
                print(f"Verified {replay(stream, cases)} traces")
        elif args.command == "demo":
            demo(args, cases)
        else:
            if args.k < 1 or args.episodes < 0 or len(set(args.seeds)) != len(args.seeds):
                raise ValueError("Use k >= 1, non-negative episodes and distinct seeds")
            benchmark(args, cases)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
