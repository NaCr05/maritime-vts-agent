"""Matched full-day contrasts with strict latency gains and exact query parity."""
from collections import Counter, defaultdict

from ..preference import metrics as preference

BOOTSTRAP_SEED = preference.BOOTSTRAP_SEED
STRICT = ("fnr", "fpr", "delay_minutes")


def _joint(delta):
    return (all(delta[k] is not None and delta[k] < 0 for k in STRICT)
            and delta["loss"] <= 0 and delta["queries"] == 0)


def _joint_counts(focal, control):
    # The parent report checks identical support for each matched run. This
    # makes signs on pooled counts exact, including ties on settlement costs.
    days, runs = defaultdict(Counter), defaultdict(Counter)
    for key, a in focal.items():
        day, seed, tape = key
        b = control[key]
        diff = dict(fnr=int(a["miss"]) - int(b["miss"]),
                    fpr=int(a["false_alarm"]) - int(b["false_alarm"]),
                    delay_minutes=int(a["ticks"]) - int(b["ticks"]),
                    loss=round((float(a["loss"]) - float(b["loss"])) * 1000),
                    queries=int(a["queries"]) - int(b["queries"]))
        days[day].update(diff)
        runs[seed, tape].update(diff)
    return sum(map(_joint, days.values())), sum(map(_joint, runs.values()))


def summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=10000):
    """Reuse paired day resampling, then tighten the joint test on the same runs."""
    rows = list(rows)
    report = preference.summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws)
    definitions = report["definitions"]
    definitions.update(
        joint="FNR, FPR and mean delay all strictly lower, loss no higher, identical query counts.",
        stable="The joint criterion holds for pooled means, upper 95% limits, every day and every seed/tape.",
        active_share="Non-mandatory attempts divided by all attempts, null when no calls were made.",
        exit_rate="Learned early stops divided by all cases. Both shares pool counts over days and runs.")
    groups = defaultdict(dict)
    for row in rows:
        for field, limit in (("mandatory", "queries"), ("exits", "n")):
            if not preference._integer(row.get(field)) or row[field] > row[limit]:
                raise ValueError(f"Invalid {field} count")
        groups[row["task"], row["profile"], row["policy"]][row["day"], row["seed"], row["tape"]] = row

    for panel in report["panels"]:
        task, profile = panel["task"], panel["profile"]
        for name, summary in panel["summary"].items():
            records = groups[task, profile, name].values()
            calls = panel["quota"] * panel["runs"]
            forced = sum(int(r["mandatory"]) for r in records)
            exits = sum(int(r["exits"]) for r in records)
            summary.update(active_share=(calls - forced) / calls if calls else None,
                           exit_rate=exits / (panel["n"] * panel["runs"]))
        focal = groups[task, profile, definitions["focal"]]
        for name, pair in panel["paired"].items():
            day_wins, run_wins = _joint_counts(focal, groups[task, profile, name])
            pair["day_wins"]["joint"] = day_wins
            pair["run_wins"]["joint"] = run_wins
            upper = {k: bounds[1] for k, bounds in pair["ci95"].items()}
            pair["stable"] = (_joint(pair["delta"]) and _joint(upper)
                              and day_wins == panel["days"] and run_wins == panel["runs"])
    return report
