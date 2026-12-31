"""Descriptive stress-only pooling when a day lacks positives.

Actions and payment are still evaluated on independent daily clocks. Never
include an unsupported day in a 90% matched ROC by assigning it a perfect recall.
"""
from itertools import product

import numpy as np

from src.agent_rl.scheduling import recall
from src.agent_rl.utility import data, metrics as m

PAIRS = tuple(zip(data.DAYS[::2],data.DAYS[1::2],strict=True))
DATES = tuple("+".join(pair) for pair in PAIRS)
KEYS = ("mode","task","profile","day","seed","tape","policy")
REAL = ("information","congestion","idle")


def capture(day, task, row, path, score, alert):
    """Collect actual counts even when the daily ROC has no operating point."""
    y, mask = day.labels[task],day.scored
    miss, fp = y & ~alert, ~y & alert
    early = path.stop == 0
    return dict(row,positive=int(y[mask].sum()),full_positive=int(y.sum()),
                miss=int(miss[mask].sum()),false_alarm=int(fp[mask].sum()),
                full_miss=int(miss.sum()),full_false_alarm=int(fp.sum()),
                immediate_pos=int((early & y & mask).sum()),
                immediate_miss=int((early & miss & mask).sum()), vectors=(score,y,mask))


def combine(a,b):
    pair = (a["day"],b["day"])
    if pair not in PAIRS or a["mode"] != "rush" or any(a[k] != b[k] for k in KEYS if k != "day"):
        raise ValueError("Mismatched stress days")
    period = m.PROFILES[a["profile"]]
    if any(r["queries"] != r["quota"] or r["quota"] != r["full_n"]//period for r in (a,b)):
        raise ValueError("Pooled dates must be billed separately")
    keys = {k:a[k] for k in KEYS}
    keys["day"] = "+".join(pair)
    return dict(keys,first_n=a["full_n"],**{k:a[k]+b[k] for k in a if k not in KEYS})


def batch(job):
    from src.agent_rl.utility import benchmark as b
    pair, fitted, check = job
    audit = b.Audit() if check else None
    events = []
    for date in pair:
        panel = b.c.panel(date,"rush",fitted[0])
        trajectories = b.evaluate(panel,date,"rush",fitted,b.SEEDS,b.TAPES,audit,measure=capture)
        events.append(list(trajectories))
    combined = []
    for a,d in zip(*events,strict=True):
        x,y,mask = [np.concatenate(v) for v in zip(a.pop("vectors"),d.pop("vectors"),strict=True)]
        matched = recall.at_recall(x,y,mask)
        combined.append(dict(combine(a,d),**{"roc_"+k:v for k,v in matched.items()}))
    count = audit.count if check else 0
    print("Stress pair",pair,len(combined),"audits",count,flush=True)
    return combined,count,events[0]+events[1]


def summarize(rows, seeds, tapes):
    from docs.utility import breakdown
    panels, detail = [],{}
    for z,dates in (("day",data.DAYS),("rush",DATES)):
        part = [r for r in rows if r["mode"] == z]
        report = m.summarize(part,dates,seeds,tapes,modes=(z,))
        panels.extend(report["panels"])
        detail.update(breakdown.evaluate(part,dates,seeds,tapes,modes=(z,)))
    if len(rows) != sum(p["groups"] for p in panels)*len(m.POLICIES):
        raise ValueError("Unexpected observations")
    return dict(report,panels=panels,stress_blocks=[list(pair) for pair in PAIRS]),detail
