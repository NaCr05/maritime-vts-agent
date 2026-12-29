"""Reconcile the published archive without training or opening raw AIS files."""
import csv
from hashlib import sha256
from itertools import product
from math import isclose

import numpy as np

from src.agent_rl.preference import benchmark as b, data, desk, learning, metrics
from src.agent_rl.stream.env import target


def verify_lock():
    spec = data._read(b.ROOT / "lock.json")
    fits = spec.pop("fits")
    assert spec == b.protocol(b.ROOT)
    assert [(f["task"], f["seed"]) for f in fits] == list(product(b.TASKS, b.SEEDS))
    for fit in fits:
        assert set(fit["profiles"]) == set(desk.PROFILES)
        for p in fit["profiles"].values():
            assert p["pairs"] >= p["states"] >= p["hour_effect"] >= 0
            assert 0 <= p["reversals"] <= p["later_effect"] <= p["states"]
            assert set(p["models"]) == set(learning.MODES)
            for name, m in p["models"].items():
                beta = np.asarray(m["weights"], dtype="<f8")
                assert np.isfinite(beta).all()
                assert sha256(beta.tobytes()).hexdigest() == m["digest"]
                offsets = learning.OFFSETS[name]
                scores = m["validation"]
                assert len(offsets) == len(scores) and np.isfinite(scores).all()
                i = min(range(len(scores)), key=lambda j: (scores[j], abs(offsets[j])))
                assert offsets[i] == m["offset"]


def panels():
    dev = data._read(data.DATA / "dev.json")
    blind = data._read(data.DATA / "blind.json")
    assert dev["verified_previous"] == data.archived()
    assert dev["exclusion_sha256"] == data.EXCLUSION_SHA256
    assert dev["previous_ids"] == data.PREVIOUS_IDS
    assert blind["lock_sha256"] == data.digest(b.ROOT / "lock.json")
    assert blind["dev_sha256"] == data.digest(data.DATA / "dev.json")
    overlap = sum(dev["panels"][d]["historical_overlap"] for d in data.TRAIN)
    assert blind["excluded_ids"] == dev["previous_ids"] + dev["distinct_panel_ids"] - overlap
    assert set(data.SHA).isdisjoint(data.archived())
    assert max(data.TRAIN) < min(data.VALID) <= max(data.VALID) < min(data.DAYS)
    for d in data.DEV:
        data.load(d)
    return {d: data.load(d) for d in data.DAYS}


def runs(records, directory=b.ROOT):
    result = []
    for task, profile in product(b.TASKS, desk.PROFILES):
        period = desk.PROFILES[profile][1]
        path = directory / f"runs-{task}-{profile}.csv"
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                assert (row["task"], row["profile"]) == (task, profile)
                for k in row.keys() - {"day", "task", "profile", "policy", "loss"}:
                    row[k] = int(row[k])
                row["loss"] = float(row["loss"])
                roster = records[row["day"]]
                slots = len({r.arrival for r in roster})
                n, pos, ticks = row["n"], row["positive"], row["ticks"]
                assert slots == row["slots"] and n == len(roster)
                assert pos == sum(target(r.minutes, task) for r in roster)
                assert row["quota"] == row["queries"] == (slots + period - 1) // period
                assert 0 <= ticks * 10 <= n * desk.LIMITS[task][1]
                assert 0 <= row["batches"] * 2 <= row["mandatory"] <= row["quota"]
                assert 0 <= row["swaps"] <= row["quota"]
                assert min(r.arrival for r in roster) <= row["last_call"] <= desk.LAST
                assert 0 <= row["changed"] <= n
                if row["policy"] == learning.POLICIES[-1]:
                    assert row["changed"] == 0
                # Recover the number of positive wait ticks from charged loss.
                base = (4000 * row["miss"] + 1000 * row["false_alarm"]
                        + 30 * row["queries"] + 20 * ticks)
                delay = (1000 * row["loss"] - base) / 40
                assert isclose(delay, round(delay), abs_tol=1e-7)
                assert max(0, ticks - 5 * (n - pos)) <= round(delay) <= min(5 * pos, ticks)
                result.append(row)
    return result


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, list):
        for x, y in zip(actual, expected, strict=True):
            compare(x, y)
    elif isinstance(expected, float):
        assert isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
    else:
        assert actual == expected


def verify_results(records, directory=b.ROOT):
    rows = runs(records, directory)
    report = metrics.summarize(rows, data.DAYS, b.TASKS, desk.PROFILES, b.SEEDS,
                               b.TAPES, learning.POLICIES, b.DRAWS)
    compare(data._read(directory / "report.json"), report)
    return len(rows)


if __name__ == "__main__":
    verify_lock()
    records = panels()
    print(f"Verified {sum(map(len, records.values()))} ships, {verify_results(records)} runs")
