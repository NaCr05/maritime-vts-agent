"""Audit every transaction. Freeze validation, then replay the immutable holdout once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from ..belief import flow as base, split
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..traffic.train import SEEDS, TAPES
from ..utility import benchmark as prior, calibrate as heads, control as old, flow
from ..world.data import _read
from . import calibrate as c, control, data, metrics as m

ROOT, DAYS = data.ROOT, data.DAYS
VALID_TAPES = prior.VALID_TAPES
read_rows, write_rows = prior.previous.read_rows, prior.previous.write_rows


def protocol(folder):
    package = Path(__file__).resolve().parent
    names = ["model.json","calibration.json"]
    names += [f"policy-{t}-{p}.json" for t,p in product(m.TASKS,m.PROFILES)]
    return dict(sources={p.name:digest(p) for p in sorted(package.glob("*.py"))},
                previous=digest(prior.ROOT/"lock.json"), pinned_dates=digest(ROOT/"dates.json"),
                context={d:digest(ROOT/"context"/f"{d}.csv") for d in split.DEV},
                artifacts={name:digest(folder/name) for name in names},
                train=list(split.TRAIN), calibration=list(split.CAL), learning=list(split.LEARN),
                validation=list(split.VALID), blind=list(DAYS), profiles=m.PROFILES,
                tasks=list(m.TASKS), policies=list(m.POLICIES), contrasts=[list(p) for p in m.PAIRS],
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(VALID_TAPES),
                target=m.TARGET, fpr_cap=m.FPR_CAP, draws=m.DRAWS, bootstrap=m.BOOTSTRAP_SEED,
                primary="Staggered traffic only. Sparse task at each budget, slow as a safeguard. "
                        "Compare rl minus dual at equal cumulative spend per tick. Actual 90% recall "
                        "for each population. New misses no higher, new FPR and delay strictly lower, "
                        "background miss rate, FPR and delay no higher. Check overall, all UTC days, "
                        "seed x tape aggregates and adverse 95% bounds. Also check both FPR <=80%.",
                ablation="Relearn query only, wait only and joint with matched disturbances. "
                         "Relative to one-step utility, report joint minus both single effects.",
                support="Retain every day. No positive new example means no matched ROC for that "
                        "scenario. No imputation, pooling of days or selection by test results.")


def fitted(folder=ROOT):
    models, rules = c.load(folder), c.read(folder)
    return models, rules, old.values(rules), control.restore(folder)


def check_lock(folder=ROOT):
    data.check_dates()
    expected = dict(protocol(folder), validation=digest(folder/"validation.csv"),
                    validation_summary=digest(folder/"validation.json"))
    if expected != _read(folder/"lock.json"):
        raise ValueError("Modified model, data, code or protocol")
    return fitted(folder)


def settle(group, task, table, row, path, head, cut):
    day = group.base.day
    score = heads.decision(group,task,path,table,head)
    alert = score >= cut
    if day.labels[task][day.scored].any():
        return base.evaluate(day,task,row,path,score,alert)
    # An unavailable retrospective diagnostic must not change actual counts.
    counts = prior.blocks.capture(day,task,row,path,score,alert)
    del counts["vectors"]
    return dict(counts,**{"roc_"+k:-1. for k in ("threshold","tie","fp","tp","bg_fp","bg_tp")})


def evaluate(date, learned, seeds, tapes, audit):
    models,rules,values,actors = learned
    (weights,old_rules,old_values,old_actors),_ = models
    _,tables,laws,*_ = weights
    group = c.panel(date,models,baseline=True)
    original = heads.Panel(group.base,{"dual":group.predictions["prior"]})
    for task,profile,h in product(m.TASKS,m.PROFILES,tapes):
        tape = [int(date.replace("-","")),h]
        key = task+"-"+profile
        table,law = tables[task],laws[task]
        shared = base.rollout(group.base,task,profile,tape,table,law,base.SUPERVISED,trace=True)
        audit.supervised(group.base,task,profile,tape,table,law,base.SUPERVISED,*shared)
        fixed = {}
        for seed,arm in product(seeds,m.POLICIES):
            if arm not in fixed:
                if arm in m.SUPERVISED:
                    cut = (old_rules[key]["dual"] if arm == "prior" else rules[key][arm])["threshold"]
                    result = settle(group,task,table,*shared,arm,cut)
                    fixed[arm] = result
                else:
                    if arm == "prior_rl":
                        current = original
                        actor = old_actors[task,profile,seed]
                        value = old_values[task,profile]
                    else:
                        current = group
                        actor = flow.MYOPIC if arm == "voi" else actors[task,profile,arm,seed]
                        value = values[task,profile]
                    args = (current,task,profile,tape,table,law,value,actor)
                    row,path = flow.rollout(*args,trace=True)
                    audit.utility(*args,row,path)
                    result = settle(current,task,table,row,path,"dual",value.cut)
                    if arm == "voi":
                        fixed[arm] = result
            else:
                result = fixed[arm]
            yield dict(mode="day",day=date,task=task,profile=profile,seed=seed,tape=h,policy=arm,**result)


def batch(job):
    date,learned,seeds,tapes = job
    audit = prior.Audit()
    rows = list(evaluate(date,learned,seeds,tapes,audit))
    if audit.count != len(m.TASKS)*len(m.PROFILES)*len(tapes)*(2+4*len(seeds)):
        raise ValueError("Missing transaction audit")
    print("Replayed",date,len(rows),"audits",audit.count,flush=True)
    return rows


def replay(learned, days, seeds, tapes, workers, draws=m.DRAWS):
    jobs = [(d,learned,seeds,tapes) for d in days]
    if workers == 1:
        rows = [r for job in jobs for r in batch(job)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for group in pool.map(batch,jobs) for r in group]
    return rows,m.summarize(rows,days,seeds,tapes,draws)


def freeze(folder, workers):
    if any((folder/f).exists() for f in ("lock.json","validation.csv","validation.json")):
        raise FileExistsError("Choose a fresh training folder")
    data.check_dates()
    stamp = protocol(folder)
    rows,report = replay(fitted(folder),split.VALID,SEEDS,VALID_TAPES,workers)
    if stamp != protocol(folder):
        raise ValueError("Modified validation inputs")
    write_rows(folder/"validation.csv",rows)
    write(folder/"validation.json",report)
    write(folder/"lock.json",dict(stamp,validation=digest(folder/"validation.csv"),
                                  validation_summary=digest(folder/"validation.json")))
    check_lock(folder)


def run(output, workers, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    axes = (split.VALID[:2],SEEDS[:1],TAPES[:2],workers,100) if smoke else (DAYS,SEEDS,TAPES,workers)
    rows,report = replay(check_lock(),*axes)
    check_lock()
    output.mkdir(parents=True)
    for t,p in product(m.TASKS,m.PROFILES):
        write_rows(output/f"runs-{t}-{p}.csv",[r for r in rows if (r["task"],r["profile"]) == (t,p)])
    write(output/"report.json",report)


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
            parser.error("Cannot freeze a smoke replay")
        freeze(args.folder,args.workers)
    else:
        if args.folder != ROOT:
            parser.error("Use the frozen release for replay")
        run(args.output,args.workers,args.smoke)
