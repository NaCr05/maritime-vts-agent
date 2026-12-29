"""Rebuild only selected historical policies. Never re-select on the new dates."""
import json

from ..concurrent.env import BUCKETS
from ..cvar.objective import Prices
from ..deadline import baseline, benchmark as previous, train


def restore(*, smoke=False):
    record = json.loads((previous.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = {(f["task"], f["seed"]): f for f in record.pop("fits")}
    if previous.protocol(previous.ROOT) != record:
        raise ValueError("Historical protocol changed")
    training, _ = baseline.clock.develop(baseline.clock.ROOT)
    if smoke:
        training = training[:160]
    for key, old in baseline.all_models(smoke=smoke):
        task, seed = key
        spec = fits[key]
        sample = train.sample(task, seed, smoke)
        solver = train.policy.Solver(training, task, seed)
        cache, models = {}, {}
        for profile in train.PROFILES:
            i = spec["selected"][profile]
            p = Prices(**spec["history"][i]["prices"])
            for name in ("deadline", "one_stage"):
                if (i, name) not in cache:
                    cache[i, name] = train.build(solver, old.clock[0], sample, task, seed, p,
                                                 direct=name == "one_stage")
                m = cache[i, name]
                if not smoke and m.digest != spec["models"][profile][name]:
                    raise ValueError("Historical model mismatch")
                models[profile, name] = m
        print(f"Restored deadline and one_stage {task} {seed}", flush=True)
        yield key, (old, models)


def play(groups, task, tape, profile, name, restored):
    old, models = restored
    if not BUCKETS[profile] or name in ("risk_sl", "residual", "task_cvar"):
        yield from baseline.run(groups, task, tape, profile, name, old)
    else:
        model = models[profile, name]
        for group in groups:
            yield from train.sim.replay(group, task, tape, profile, model.act, model.future[profile])
