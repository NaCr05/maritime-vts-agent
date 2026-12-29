"""Check the public schedulers and reconstruct the full paired report offline."""
from collections import Counter
import csv
from itertools import product
from math import isclose

import numpy as np

from docs.preference.verify import compare
from src.agent_rl.listwise import benchmark as b, data, metrics, ranking, stopping, train
from src.agent_rl.preference import desk, learning
from src.agent_rl.stream.env import target


def verify_lock():
    weights = b.read_lock()
    spec = data._read(b.ROOT / "lock.json")
    for fit in spec["fits"]:
        params = weights[fit["task"], fit["seed"]]
        for profile, info in fit["profiles"].items():
            item = params[profile]
            assert info["base_slates"] and info["gated_slates"]
            assert info["candidates"] >= 2 * (info["base_slates"] + info["gated_slates"])
            assert 0 <= info["later_effects"] <= info["base_slates"] + info["gated_slates"]
            assert len(item["scores"]) == info["supported"]
            gates = info["gates"]
            assert tuple(g["parameter"] for g in gates) == stopping.CUTS
            assert item["cut"] == gates[train.select(gates, match=False)]["parameter"]
            assert set(item["networks"]) == set(ranking.MODES)
            for name, history in info["history"].items():
                match = name != "pairwise"
                grid = train.OFFSETS if match else learning.OFFSETS["preference"]
                assert tuple(s["parameter"] for s in history) == grid
                assert all(0 <= r["active"] <= 1 for r in history)
                assert history[train.select(history, match=match)]["parameter"] == item["offsets"][name]
            n = len(item["pairwise"])
            assert n > 0 and np.isfinite(item["pairwise"]).all()
            for raw in item["networks"].values():
                model = ranking.Ranker(**{k: np.array(v) for k, v in raw.items()})
                assert model.hidden.shape == (n, ranking.WIDTH)
                assert np.all(model.scale > 0) and np.isfinite(model.predict(np.zeros((2, n)))).all()


def audit_days():
    dev, blind = [data._read(data.DATA / f"{stage}.json") for stage in ("dev", "blind")]
    assert len(dev["verified_previous"]) == 47
    assert set(data.SHA).isdisjoint(dev["verified_previous"])
    assert dev["previous_ids"] == 44279
    assert max(data.TRAIN) < min(data.VALID) < max(data.VALID) < min(data.DAYS)
    assert blind["lock_sha256"] == data.digest(b.ROOT / "lock.json")
    assert blind["dev_sha256"] == data.digest(data.DATA / "dev.json")
    assert blind["excluded_ids"] == data.PREVIOUS_IDS + dev["panels"][data.VALID[0]]["selected"]
    for d in data.DEV:
        data.load(d)
    return {d: data.load(d) for d in data.DAYS}


def verify_runs(rosters, folder=b.ROOT):
    rows = []
    groups = Counter()
    for task, profile in product(b.TASKS, desk.PROFILES):
        period = desk.PROFILES[profile][1]
        support = {}
        for day, group in rosters.items():
            slots = len({w.arrival for w in group})
            support[day] = (len(group), sum(target(w.minutes, task) for w in group),
                            (slots + period - 1) // period)
        with (folder / f"runs-{task}-{profile}.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                assert r["task"] == task and r["profile"] == profile
                for key in r.keys() - {"task", "profile", "policy", "loss", "day"}:
                    r[key] = int(r[key])
                r["loss"] = float(r["loss"])
                n, pos, quota = support[r["day"]]
                assert (r["n"], r["positive"], r["quota"]) == (n, pos, quota)
                assert r["queries"] == quota and 0 <= r["mandatory"] <= quota
                assert 0 <= r["ticks"] * 10 <= n * desk.LIMITS[task][1]
                assert 0 <= r["positive_ticks"] <= min(5 * pos, r["ticks"])
                assert r["ticks"] - r["positive_ticks"] <= 5 * (n - pos)
                fee = (4000 * r["miss"] + 1000 * r["false_alarm"] + 30 * quota
                       + 20 * r["ticks"] + 40 * r["positive_ticks"])
                assert isclose(fee / 1000, r["loss"], abs_tol=1e-9)
                if not r["policy"].endswith("_stop"):
                    assert r["exits"] == 0
                assert min(r["focal_earlier"], r["focal_later"]) >= 0
                assert r["focal_earlier"] + r["focal_later"] <= r["changed"] <= n
                if r["policy"] == train.POLICIES[-1]:
                    assert r["changed"] == 0
                groups[task, profile, r["day"], r["seed"], r["tape"]] += 1
                rows.append(r)
    assert set(groups.values()) == {len(train.POLICIES)}
    rebuilt = metrics.summarize(rows, data.DAYS, b.TASKS, desk.PROFILES, b.SEEDS,
                                b.TAPES, train.POLICIES, b.DRAWS)
    compare(data._read(folder / "report.json"), rebuilt)
    return len(groups), len(rows)


if __name__ == "__main__":
    verify_lock()
    records = audit_days()
    blocks, count = verify_runs(records)
    print(f"Verified {sum(map(len, records.values()))} ships, {blocks} matched groups, {count} runs")
