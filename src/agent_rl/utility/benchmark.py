"""Freeze every operational input before opening the out-of-time NOAA files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from docs.belief import ledger as old_audit
from docs.utility import blocks, breakdown
from ..belief import benchmark as previous, flow as old, model, split
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..world.data import _read
from . import calibrate as c, control, data, flow, metrics as m

ROOT, DAYS = data.ROOT, data.DAYS
SEEDS, TAPES = control.SEEDS, control.TAPES
VALID_TAPES = (607,609)


def protocol(folder=ROOT):
    package = Path(__file__).resolve().parent
    files = [folder/"temporal.json", folder/"calibration.json"]
    files += [folder/f"policy-{t}-{p}.json" for t,p in product(m.TASKS,m.PROFILES)]
    return dict(sources={p.name:digest(p) for p in sorted(package.glob("*.py"))},
                audits={name:digest(ROOT/name) for name in ("ledger.py","breakdown.py","blocks.py")},
                belief=digest(previous.ROOT/"lock.json"), prior_ledger=digest(old_audit.__file__),
                pins=digest(ROOT/"dates.json"), artifacts={p.name:digest(p) for p in files},
                train=list(split.TRAIN), calibration=list(split.CAL), learning=list(split.LEARN),
                validation=list(split.VALID), blind=list(DAYS), seeds=list(SEEDS),
                tapes=list(TAPES), validation_tapes=list(VALID_TAPES),
                modes=list(m.MODES), tasks=list(m.TASKS), profiles=m.PROFILES,
                policies=list(m.POLICIES), contrasts=[list(p) for p in m.PAIRS],
                target=m.TARGET, fpr_cap=m.FPR_CAP, draws=m.DRAWS, bootstrap=m.BOOTSTRAP_SEED,
                primary="Staggered day. rl minus dual at identical cumulative service each tick. "
                        "Recall >=90% in both populations, new FNR non-increasing, strictly lower "
                        "new FPR and delay, no higher background FNR/FPR/delay. Overall plus "
                        "every UTC day, pooled seed-tape trial and adverse 95% bounds.",
                diagnostic="Also require FPR <=80% in both populations for constrained success. "
                           "Matched ROC is retrospective. Rush is a separate stress test. "
                           "If daily class support is absent, retain dates and report unavailable.",
                selection="No held-out adjustments, no selection over seeds or fallback to ties.")


def learned(folder=ROOT):
    models = c.load(folder)
    rules = c.read(folder)
    return models,rules,control.values(rules),control.restore(folder)


def check_lock(folder=ROOT):
    data.check_dates()
    expected = dict(protocol(folder), validation_csv=digest(folder/"validation.csv"),
                    validation_report=digest(folder/"validation.json"))
    if _read(folder/"lock.json") != expected:
        raise ValueError("Changed frozen study")
    return learned(folder)


def evaluate(group, d, z, fitted, seeds, tapes, audit, *, measure=old.evaluate):
    models,rules,values,policies = fitted
    _,tables,laws,heads,original,_ = models
    panel = group.base
    for t,p,h in product(m.TASKS,m.PROFILES,tapes):
        tape = [int(d.replace("-","")),h]
        table,law = tables[t],laws[t]
        rule = rules[t+"-"+p]
        fixed = {}
        shared = old.rollout(panel,t,p,tape,table,law,old.SUPERVISED,trace=audit is not None)
        if audit is not None:
            audit.supervised(panel,t,p,tape,table,law,old.SUPERVISED,*shared)
        for seed in seeds:
            for a in m.POLICIES:
                if a not in fixed:
                    if a in m.SUPERVISED:
                        row,path = shared
                        if a in ("erm","adaptive"):
                            pred = model.classify(panel,t,path,heads[t,p],a)
                        else:
                            score = c.decision(group,t,path,table,a)
                            pred = (score, score >= rule[a]["threshold"])
                        value = measure(panel.day,t,row,path,*pred)
                    elif a == "prior_rl":
                        actor = original[t,p,seed]["rl"]
                        row,path = old.rollout(panel,t,p,tape,table,law,actor,trace=audit is not None)
                        if audit is not None:
                            audit.supervised(panel,t,p,tape,table,law,actor,row,path)
                        pred = model.classify(panel,t,path,heads[t,p],"adaptive")
                        value = measure(panel.day,t,row,path,*pred)
                    elif a in ("voi","rl"):
                        actor = flow.MYOPIC if a=="voi" else policies[t,p,seed]
                        utility = values[t,p]
                        row,path = flow.rollout(group,t,p,tape,table,law,utility,actor,
                                                trace=audit is not None)
                        if audit is not None:
                            audit.utility(group,t,p,tape,table,law,utility,actor,row,path)
                        score = c.decision(group,t,path,table,"dual")
                        value = measure(panel.day,t,row,path,score,score >= utility.cut)
                    else:
                        raise ValueError(a)
                    if a in m.SUPERVISED or a == "voi":
                        fixed[a] = value
                else:
                    value = fixed[a]
                yield dict(mode=z,task=t,profile=p,day=d,seed=seed,tape=h,policy=a,**value)


class Audit:
    def __init__(self):
        self.count = 0

    def supervised(self,panel,t,p,tape,table,law,actor,row,path):
        old_audit.check(panel,t,p,tape,table,law,row,path,actor=actor)
        self.count += 1

    def utility(self,*args):
        from docs.utility import ledger
        ledger.check(*args)
        self.count += 1


def _batch(job):
    d,z,fitted,seeds,tapes,verify = job
    panel = c.panel(d,z,fitted[0])
    audit = Audit() if verify else None
    rows = list(evaluate(panel,d,z,fitted,seeds,tapes,audit))
    count = audit.count if verify else 0
    print("Replayed",d,z,len(rows),"audited",count,flush=True)
    return rows,count


def replay(fitted, days, seeds, tapes, workers, audit, modes=m.MODES):
    jobs = [(d,z,fitted,seeds,tapes,audit) for d,z in product(days,modes)]
    if workers == 1:
        batches = list(map(_batch,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_batch,jobs))
    rows = [r for batch,_ in batches for r in batch]
    count = sum(n for _,n in batches)
    print("Groups", len(rows)//len(m.POLICIES), "rows", len(rows), "audits",count)
    if audit and count != len(jobs)*len(m.TASKS)*len(m.PROFILES)*len(tapes)*(2+2*len(seeds)):
        raise ValueError("Missing transaction ledgers")
    return rows


def freeze(folder,workers):
    if (folder/"lock.json").exists() or (folder/"validation.csv").exists():
        raise FileExistsError(folder)
    stamp = protocol(folder)
    rows = replay(learned(folder), split.VALID, SEEDS, VALID_TAPES, workers, True)
    summary = m.summarize(rows,split.VALID,SEEDS,VALID_TAPES)
    if stamp != protocol(folder):
        raise ValueError("Changed validation inputs")
    previous.write_rows(folder/"validation.csv",rows)
    write(folder/"validation.json",summary)
    write(folder/"lock.json",dict(stamp,validation_csv=digest(folder/"validation.csv"),
                                  validation_report=digest(folder/"validation.json")))
    check_lock(folder)


def run(output, workers, smoke=False, audit=True):
    fitted = check_lock()
    days,seeds,tapes = (split.VALID[:2],SEEDS[:1],TAPES[:2]) if smoke else (DAYS,SEEDS,TAPES)
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        rows = replay(fitted,days,seeds,tapes,workers,audit)
        report = m.summarize(rows,days,seeds,tapes,100)
        detail = breakdown.evaluate(rows,days,seeds,tapes,100)
    else:
        rows = replay(fitted,days,seeds,tapes,workers,audit,modes=("day",))
        jobs = [(pair,fitted,audit) for pair in blocks.PAIRS]
        if workers == 1:
            batches = list(map(blocks.batch,jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                batches = list(pool.map(blocks.batch,jobs))
        daily = []
        for combined,count,events in batches:
            if audit and count != 2*len(m.TASKS)*len(m.PROFILES)*len(tapes)*(2+2*len(seeds)):
                raise ValueError("Incomplete stress ledger")
            rows.extend(combined)
            daily.extend(events)
        report,detail = blocks.summarize(rows,seeds,tapes)
    check_lock()
    output.mkdir(parents=True)
    if not smoke:
        previous.write_rows(output/"rush-daily.csv",daily)
    for z,t,p in product(m.MODES,m.TASKS,m.PROFILES):
        previous.write_rows(output/f"runs-{z}-{t}-{p}.csv",
                            [r for r in rows if (r["mode"],r["task"],r["profile"]) == (z,t,p)])
    write(output/"report.json",report)
    write(output/"breakdown.json",detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze",action="store_true")
    mode.add_argument("--output",type=Path)
    parser.add_argument("--folder",type=Path,default=ROOT)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    args = parser.parse_args()
    if args.freeze:
        if args.smoke:
            parser.error("Cannot replace validation with a smoke test")
        freeze(args.folder,args.workers)
    else:
        if args.folder != ROOT:
            parser.error("Replay uses released models only")
        run(args.output,args.workers,args.smoke)
