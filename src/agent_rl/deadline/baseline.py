"""Re-fit the previously selected iterates, checking their exact original signatures."""
from dataclasses import dataclass
import json

from ..concurrent import benchmark as clock
from ..concurrent.env import BUCKETS, queues
from ..cvar import benchmark as prev, control as risk, objective, returns
from ..world import benchmark as world, control as load, data
from ..world.sim import replay


@dataclass
class Baselines:
    clock: tuple
    world: dict
    cvar: dict


def existing():
    locks = []
    for module in (clock, world, prev):
        lock = json.loads((module.ROOT / "lock.json").read_text(encoding="utf-8"))
        fits = lock.pop("fits")
        if module.protocol(module.ROOT) != lock:
            raise ValueError("Historical protocol differs")
        locks.append({(r["task"], r["seed"], r.get("profile")): r for r in fits})
    return locks


def restore(train, valid, training, task, seed, locks, *, smoke=False):
    """No search on evaluation dates. Only the locked prices are needed."""
    old = clock.fit(train, valid, task, seed)
    if not smoke and old[2] != locks[0][task, seed, None]:
        raise ValueError("Concurrent baseline mismatch")
    groups = queues(training)
    raw = load.FittedQ(train, task, seed)
    tail = objective.TailQ(train, task, seed)
    traces = list(returns.tapes(training, task, seed))
    models, choices = {}, {}
    for profile in load.PROFILES:
        params = (0., 0., 0.)
        prices = objective.Prices()
        if not smoke:
            w = locks[1][task, seed, profile]
            params = w["history"][w["best"]]["prices"]
            c = locks[2][task, seed, None]["fits"]["task_cvar"]
            fitted = c["rounds"][c["selected"][profile]]
            prices = objective.Prices(**fitted["prices"])
        model = load.candidate(raw, old[0], groups, task, seed, params, BUCKETS[profile])
        if not smoke and model.digest != w["selected"]:
            raise ValueError("World baseline mismatch")
        models[profile] = model
        if not smoke and c["fallback"][profile]:
            choices[profile] = None
            continue
        tables = tail.solve(prices)
        adjust = returns.fit_returns(traces, load.worker(tables, old[0]), task, prices)
        chosen = risk.candidate(tables, old[0], adjust, groups, task, seed)
        if not smoke and chosen.digest != fitted["digest"]:
            raise ValueError("CVaR baseline mismatch")
        choices[profile] = chosen
    return Baselines(old, models, choices)


def all_models(*, smoke=False):
    locks = None if smoke else existing()
    train, valid = clock.develop(clock.ROOT)
    training = data.load(data.TRAIN_WORLD)
    if smoke:
        train, valid, training = train[:160], valid[:150], training[:120]
    for task in clock.TASKS:
        for seed in clock.SEEDS[:1] if smoke else clock.SEEDS:
            result = restore(train, valid, training, task, seed, locks, smoke=smoke)
            print(f"Restored {task} seed {seed}", flush=True)
            yield (task, seed), result


def run(groups, task, tape, profile, name, ref):
    if profile == "open":
        name = "risk_sl"
    if name == "task_cvar" and ref.cvar[profile] is None:
        name = "residual"
    for group in groups:
        if name in ("risk_sl", "residual"):
            worker, plans, _ = ref.clock
            yield from clock.replay(group, task, tape, profile, name, worker, plans.get(profile))
        elif name == "world_crl":
            model = ref.world[profile]
            yield from replay(group, task, tape, profile, model.act, model.conditioned)
        elif name == "task_cvar":
            model = ref.cvar[profile]
            yield from replay(group, task, tape, profile, model.act, model.plans[profile])
        else:
            raise ValueError("Unknown historical control")
