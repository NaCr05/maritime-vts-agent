"""Secondary contrasts on the same frozen schedules. No extra inference or tuning."""
import argparse
from pathlib import Path

from docs.traffic.verify import records
from src.agent_rl.recurrent import benchmark as b, env, metrics

PAIRS = (("guard", "rec_soft"), ("rec_soft", "soft"), ("rec_ac", "rec_soft"))


def evaluate(folder=b.ROOT):
    raw = records(folder)
    result = []
    for candidate, control in PAIRS:
        pair = [r for r in raw if r["policy"] in (control, candidate)]
        report = metrics.summarize(pair, b.data.DAYS, b.TASKS, env.PROFILES, b.SEEDS, b.TAPES,
                                   (control, candidate), b.DRAWS)
        result.append(dict(candidate=candidate, control=control, panels=[
            dict(task=p["task"], profile=p["profile"], comparison=p["paired"][control])
            for p in report["panels"]]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    args = parser.parse_args()
    b.old.write(args.output, evaluate(args.results))
