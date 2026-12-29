"""Paired cost, error and query diagnostics for the risk-sensitive stream policy."""
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from ..hybrid.metrics import bootstrap, write_csv
from .env import BUDGET
from .metrics import _index, _round, _stats

FOCAL = "risk_voi"


def _checked(rows):
    for number, row in enumerate(rows, 1):
        try:
            waste, queries = row["waste"], row["queries"]
            valid = (type(waste) is int or isinstance(waste, np.integer)) and 0 <= waste <= queries <= BUDGET
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"Invalid query or waste count at record {number}")
        yield row


def _compare(info, target, difference, intervals):
    # Positive means lower loss, fewer errors or fewer calls under risk_voi.
    loss, alert, _, queries, _, waste = difference.transpose(2, 0, 1)
    deltas = dict(loss=loss, fnr=-alert[:, target], fpr=alert[:, ~target],
                  queries=queries, waste=waste)
    pair = info.copy()
    wins = {}
    for name, delta in deltas.items():
        pair["delta_" + name] = pair[name + "_lo"] = pair[name + "_hi"] = None
        if not delta.shape[1]:
            continue
        by_ship = delta.mean(axis=0)
        pair["delta_" + name] = _round(by_ship.mean())
        # FNR and FPR resample only vessels eligible for the corresponding rate.
        group = (info["split"], info["task"], name) if name in ("fnr", "fpr") else (info["split"],)
        intervals[group].append((pair, name, by_ship))
        wins[name] = delta.mean(axis=1) > 1e-12

    by_run = loss.mean(axis=1)
    stability = dict(**info, runs=len(by_run))
    for name in ("loss", "fnr", "queries", "waste"):
        stability[name + "_wins"] = int(wins[name].sum()) if name in wins else None
    stability["joint_wins"] = (int((wins["loss"] & wins["fnr"] & wins["waste"]).sum())
                               if "fnr" in wins else None)
    stability.update(min_delta=_round(by_run.min()), max_delta=_round(by_run.max()))
    return pair, stability


def summarize(rows, *, draws=10000):
    """Average paired differences across seed × tape before resampling vessels."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Need a positive number of bootstrap draws")
    blocks, vessels, targets, tapes, policies, seeds = _index(
        _checked(rows), focal=FOCAL, extra=("waste",))
    tasks = {task for _, task, _ in blocks}
    if len(blocks) != len(vessels) * len(tasks) * len(tapes):
        raise ValueError("Missing split, task or scenario")
    summary, paired, stability = [], [], []
    intervals = defaultdict(list)
    for split, task, scenario in sorted(blocks):
        block = blocks.pop((split, task, scenario))
        ships = sorted(vessels[split])
        schedules = sorted(tapes[scenario])
        runs = list(product(seeds, schedules))
        if (len(block) != len(policies) * len(runs)
                or any(len(data) != 6 * len(ships) or -1 in data for data in block.values())):
            raise ValueError(f"Unpaired panel for {split}, {task}, {scenario}")
        order = [vessels[split][ship] for ship in ships]
        target = np.array([targets[split, task][ship] for ship in ships])
        common = dict(split=split, task=task, scenario=scenario, cases=len(ships),
                      positives=int(target.sum()), seeds=len(seeds), tapes=len(schedules))
        values = {}
        for policy in policies:
            data = np.stack([np.frombuffer(block[policy, seed, tape]).reshape(-1, 6)[order]
                             for seed, tape in runs])
            values[policy] = data
            summary.append(dict(**common, policy=policy, **_stats(data[:, :, :5], target),
                                waste=_round(data[:, :, 5].mean())))
        focal = values.pop(FOCAL)
        for baseline, other in values.items():
            info = dict(**common, policy=FOCAL, baseline=baseline)
            pair, counts = _compare(info, target, other - focal, intervals)
            paired.append(pair)
            stability.append(counts)

    for columns in intervals.values():
        # Each column shares the same sorted eligible vessels, one row per vessel.
        matrix = np.column_stack([by_ship for _, _, by_ship in columns])
        lo, hi = bootstrap(np.arange(len(matrix)), matrix, draws)
        for i, (pair, name, _) in enumerate(columns):
            pair[name + "_lo"], pair[name + "_hi"] = _round(lo[i]), _round(hi[i])
    return summary, paired, stability


def report(rows, directory, *, draws=10000):
    """Write three new CSVs. Empty rate cells indicate no eligible vessels."""
    directory = Path(directory)
    files = [directory / name for name in ("summary.csv", "paired.csv", "stability.csv")]
    for path in files:
        if path.exists():
            raise FileExistsError(path)
    tables = summarize(rows, draws=draws)
    directory.mkdir(parents=True, exist_ok=True)
    for path, records in zip(files, tables):
        with path.open("x", encoding="utf-8", newline="") as stream:
            write_csv(stream, records)
