"""Whole-day contrasts, voluntary-query parity and stopping diagnostics."""
from collections import defaultdict
from math import isclose

from ..listwise import metrics as previous
from ..preference.metrics import _integer
from ..stream.env import DEADLINE

BOOTSTRAP_SEED = previous.BOOTSTRAP_SEED
DIAGNOSTICS = ("clear_exits", "alert_exits", "early_misses", "early_false",
               "detected_ticks", "by30")


def _validate(row):
    """Check the new subset counts after the parent has validated the margins."""
    if not all(_integer(row.get(k)) for k in (*DIAGNOSTICS, "positive_ticks")):
        raise ValueError("Expected integer stopping diagnostics")
    pos, miss, fp = row["positive"], row["miss"], row["false_alarm"]
    tp, neg = pos - miss, row["n"] - pos
    clears, alerts = row["clear_exits"], row["alert_exits"]
    if (clears + alerts != row["exits"]
            or row["early_misses"] > miss or row["early_false"] > fp
            or not 0 <= clears - row["early_misses"] <= neg - fp
            or not 0 <= alerts - row["early_false"] <= tp):
        raise ValueError("Early exits inconsistent with decisions")

    # Split waits by true positives, missed positives and all negatives.
    # Every true positive outside the 30-minute window waited at least 4 ticks.
    late = tp - row["by30"]
    if (late < 0 or not 4 * late <= row["detected_ticks"] <= 3 * row["by30"] + DEADLINE * late
            or not 0 <= row["positive_ticks"] - row["detected_ticks"] <= DEADLINE * miss
            or not 0 <= row["ticks"] - row["positive_ticks"] <= DEADLINE * neg):
        raise ValueError("Inconsistent detection or waiting times")
    cost = 1000 * row["loss"]
    if not isclose(cost, round(cost), abs_tol=1e-6, rel_tol=0.):
        raise ValueError("Expected loss in integer thousandths")


def _diagnostics(rows):
    def total(k):
        return sum(int(r[k]) for r in rows)

    def ratio(num, den):
        return num / den if den else None

    n, pos = total("n"), total("positive")
    d = {k: total(k) for k in DIAGNOSTICS}
    d.update(clear_exit_rate=d["clear_exits"] / n, alert_exit_rate=d["alert_exits"] / n,
             early_miss_rate=ratio(d["early_misses"], d["clear_exits"]),
             early_false_rate=ratio(d["early_false"], d["alert_exits"]),
             detected_delay_minutes=ratio(10 * d["detected_ticks"], pos - total("miss")),
             coverage_by30=ratio(d["by30"], pos))
    return d


def _joint(a, b):
    # All policies in this group have identical positive and negative support.
    # A missing class necessarily ties its error count and fails the strict test.
    return (a["miss"] < b["miss"] and a["false_alarm"] < b["false_alarm"]
            and a["ticks"] < b["ticks"] and a["queries"] == b["queries"]
            and round(a["loss"] * 1000) <= round(b["loss"] * 1000))


def summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=10000, *, matched=True):
    """Audit each task/budget/day/seed/tape before pooling the diagnostic rates."""
    if not isinstance(matched, bool):
        raise ValueError("Expected a boolean matching flag")
    rows = list(rows)
    report = previous.summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws)
    spec = report["definitions"]
    spec.update(
        matched=matched,
        matched_groups="Exact voluntary counts at equal spend per day, seed and tape. Panel counts "
                       "require all policies. Pair counts compare the focal policy to one baseline.",
        joint_groups="Individual groups passing the joint criterion, separate from day and run wins.",
        exits="Counts pool all replays. Clear and alert exit rates use all cases. Early miss and "
              "false-alarm rates use early clear and early alert counts respectively.",
        detection="Detected delay averages over true positives. Coverage by 30 minutes counts "
                  "true positives with at most three wait ticks divided by all positives. "
                  "Undefined conditional means and rates are null.")
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        _validate(r)
        groups[r["task"], r["profile"]][r["day"], r["seed"], r["tape"]][r["policy"]] = r
    for panel in report["panels"]:
        blocks = groups[panel["task"], panel["profile"]].values()
        panel["groups"] = len(blocks)
        # Equal total queries were already checked, so equal mandatory counts
        # also guarantee equal voluntary counts, even when the quota is zero.
        panel["matched_groups"] = sum(len({r["mandatory"] for r in g.values()}) == 1 for g in blocks)
        if matched and panel["matched_groups"] != len(blocks):
            raise ValueError("Unequal active query counts within a matched group")
        for name, summary in panel["summary"].items():
            summary.update(_diagnostics([g[name] for g in blocks]))
        for name, pair in panel["paired"].items():
            pairs = [(g[spec["focal"]], g[name]) for g in blocks]
            pair["matched_groups"] = sum(int(a["mandatory"] == b["mandatory"]) for a, b in pairs)
            pair["joint_groups"] = sum(int(_joint(a, b)) for a, b in pairs)
    return report
