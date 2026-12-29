"""Isolate forecast quality from service allocation and stopping selection."""
import argparse
from pathlib import Path

import numpy as np

from src.agent_rl.recurrent import benchmark as b, data, encoder


def evaluate():
    model, tables, _ = b.read_lock()
    groups = {"new": [], "background": []}
    prediction, persistence, observed = [], [], []
    for day in data.DAYS:
        panel = b.prepare([day], model, b.ROOT)[0]
        ships = panel.day
        for key, mask in (("new", ships.scored), ("background", ~ships.scored)):
            groups[key].append((ships.observed[mask], panel.forecasts[mask],
                                np.stack([ships.labels[t][mask] for t in b.TASKS], axis=1)))
        counts = encoder.arrivals(ships)[1]
        prediction.extend(panel.pressure[7:138] * 128)
        persistence.extend(counts[7:138] * 128)
        observed.extend(counts[8:139] * 128)
    result = {}
    for key, batches in groups.items():
        obs, forecast, labels = (np.concatenate(items) for items in zip(*batches, strict=True))
        scores = {}
        for i, task in enumerate(b.TASKS):
            y = labels[:, i, None]
            old = tables[task][obs, 0]
            neural = forecast[:, :, i]
            mixed = .75 * neural + .25 * old
            scores[task] = {}
            for name, probabilities in (("table", old), ("gru", neural), ("shared", mixed)):
                error = (probabilities - y) ** 2
                scores[task][name] = dict(brier=float(error.mean()),
                                         by_tick=error.mean(axis=0).tolist())
        result[key] = dict(n=len(obs), scores=scores)
    result["arrivals"] = dict(n=len(observed), **{
        name: float(np.abs(np.subtract(values, observed)).mean())
        for name, values in (("gru_mae", prediction), ("last_count_mae", persistence))})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b.old.write(args.output, evaluate())
