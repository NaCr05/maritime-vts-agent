"""Vary only held-out join failures. The training data and experts stay fixed."""
from collections import defaultdict
import sys

import numpy as np

from ..multitool.data import load_tasks
from .benchmark import BUDGETS, Config, scope
from .long import fit_controller
from .metrics import score, write_csv
from .staged import LOCAL_LIMIT, test_controllers

TAPES = ((17, 0.0), (17, 0.2), (29, 0.2), (53, 0.2), (17, 0.4))


def sensitivity(tasks, config):
    output = []
    for split in config.splits:
        folds, _ = scope(tasks, split)
        results = defaultdict(list)
        for fold in folds:
            controllers = [fit_controller(fold, kind, "repeat", LOCAL_LIMIT, config.tape_seed,
                                          config.failure, config.seeds, config.long_episodes)
                           for kind in ("anomaly", "voyage")]
            for budget in BUDGETS["staged"]:
                for seed, failure in TAPES:
                    for _, _, diagnostics, traces in test_controllers(controllers, fold.test, budget, seed, failure):
                        for method, episodes in traces.items():
                            mean = np.mean([score(t) for t in episodes], axis=0)
                            results[budget, seed, failure, method].append((diagnostics["feasible"], *mean[:3]))
        for (budget, seed, failure, method), rows in results.items():
            feasible, certified, reward, price = np.sum(rows, axis=0)
            output.append(dict(split=split, budget=budget, seed=seed, failure=failure,
                               policy=method, cases=len(rows), feasible=int(feasible),
                               certified=round(float(certified), 4), mean_return=round(float(reward) / len(rows), 6),
                               credits=round(float(price) / len(rows), 6)))
    return output


if __name__ == "__main__":
    write_csv(sys.stdout, sensitivity(load_tasks(), Config()))
