"""Audit every transaction. Freeze validation, then replay the immutable holdout once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from ..belief import flow as base
from ..coverage import benchmark as prev, data as source
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..traffic.train import SEEDS, TAPES
from ..world.data import _read
from . import control, data, flow, ledger, metrics as m, risk

ROOT = data.ROOT
VALID_TAPES = prev.VALID_TAPES
read_rows, write_rows = prev.read_rows, prev.write_rows


def protocol(folder):
    package = Path(__file__).resolve().parent
    names = ["risk.json"]
    names += [f"policy-{t}-{p}.json" for t,p in product(m.TASKS,m.PROFILES)]
    return dict(sources={p.name:digest(p) for p in sorted(package.glob("*.py"))},
                previous=digest(prev.ROOT/"lock.json"), pinned_dates=digest(ROOT/"dates.json"),
                development=digest(source.DATA/"dev"/"manifest.json"), inputs=source.signature(source.DEV),
                artifacts={name:digest(folder/name) for name in names},
                train=list(source.TRAIN), calibration=list(source.CAL), learning=list(source.LEARN),
                validation=list(source.VALID), planned=list(data.PLANNED), profiles=m.PROFILES,
                tasks=list(m.TASKS), policies=list(m.POLICIES), contrasts=[list(p) for p in m.PAIRS],
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(VALID_TAPES),
                target=m.TARGET, fpr_cap=m.FPR_CAP, draws=m.DRAWS, bootstrap=m.BOOTSTRAP_SEED,
                primary="Staggered traffic only. Sparse task at each budget, slow as a safeguard. "
                        "Compare rl minus voi at equal cumulative spend per tick. Actual 90% recall "
                        "for each population. New misses no higher, new FPR and delay strictly lower, "
                        "background miss rate, FPR and delay no higher. Check overall, all UTC days, "
                        "seed x tape aggregates and adverse 95% bounds. Also check both FPR <=80%.",
                ablation="Relearn query only, watch plus duration only, joint, and one-tick joint. "
                         "Use all mature feedback from each policy. Compare frozen initialization "
                         "under one-step control. Interaction is joint minus query minus wait plus voi.",
                coverage="Exclude days with an unrepresented hour or >30 missing minutes before "
                         "admissions. No replacement or imputation. Complete-day sensitivity keeps "
                         "the original masks.",
                support="Retain every eligible day. No positive new example means no matched ROC "
                        "for that scenario. Never condition the population on scoring outcomes.")


def fitted(folder=ROOT):
    models,rules,old_values,old_actors,*_ = prev.check_lock()
    return models,rules,old_values,old_actors,risk.values(),risk.read(folder),control.restore(folder)


def check_lock(folder=ROOT):
    data.check_dates()
    expected = dict(protocol(folder), validation=digest(folder/"validation.csv"),
                    validation_summary=digest(folder/"validation.json"))
    if expected != _read(folder/"lock.json"):
        raise ValueError("Modified model, data, code or protocol")
    return fitted(folder)


def settle(day, task, row, path):
    if day.labels[task][day.scored].any():
        return base.evaluate(day,task,row,path,path.score,path.alert)
    counts = prev.prior.blocks.capture(day,task,row,path,path.score,path.alert)
    del counts["vectors"]
    return dict(counts,**{"roc_"+k:-1. for k in ("threshold","tie","fp","tp","bg_fp","bg_tp")})


def legacy(group, task, profile, tape, table, law, value, actor, audit):
    """Use the original policies unchanged, including their original fixed cutoff."""
    if actor is None:
        args = group.base,task,profile,tape,table,law,base.SUPERVISED
        row,path = base.rollout(*args,trace=True)
        audit.supervised(*args,row,path)
    else:
        args = group,task,profile,tape,table,law,value,actor
        row,path = prev.control.rollout(*args,trace=True)
        audit.guarded(*args,row,path)
    result = prev.prev.settle(group,task,table,row,path,"dual",value.cut)
    result.update(dict.fromkeys(flow.FIELDS,0))
    result.update(visits=row["full_n"]+row["full_ticks"],hold1=row["full_ticks"],
                  cut_sum=round(value.cut*1_000_000)*row["full_n"])
    return result


def evaluate(date, learned, seeds, tapes, audit):
    models,rules,old_values,old_actors,values,init,actors = learned
    _,tables,laws,*_ = models[0][0]
    group = data.panel(date,models,rules)
    for t,p,h in product(m.TASKS,m.PROFILES,tapes):
        tape = [int(date.replace("-","")),h]
        shared = group,t,p,tape,tables[t],laws[t]
        fixed = {}
        for seed,arm in product(seeds,m.POLICIES):
            if arm in fixed:
                result = fixed[arm]
            elif arm in ("sup","prior","prior_rl"):
                actor = None if arm == "sup" else (prev.flow.MYOPIC if arm == "prior"
                                                   else old_actors[t,p,"rl",seed])
                result = legacy(*shared,old_values[t,p],actor,audit)
            else:
                actor = flow.MYOPIC if arm in m.DETERMINISTIC else actors[t,p,arm,seed]
                args = (*shared,values[t],init[t,p],actor)
                options = dict(online=arm != "static",single=arm in m.ONE_TICK)
                row,path = flow.rollout(*args,**options,trace=True)
                ledger.audit(*args,row,path,**options)
                audit.count += 1
                result = settle(group.base.day,t,row,path)
            if arm in m.DETERMINISTIC:
                fixed[arm] = result
            yield dict(mode="day",day=date,task=t,profile=p,seed=seed,tape=h,policy=arm,**result)


def batch(job):
    date,learned,seeds,tapes = job
    audit = prev.Audit()
    rows = list(evaluate(date,learned,seeds,tapes,audit))
    n = len(m.DETERMINISTIC)
    if audit.count != len(m.TASKS)*len(m.PROFILES)*len(tapes)*(n+(len(m.POLICIES)-n)*len(seeds)):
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
    rows,report = replay(fitted(folder),source.VALID,SEEDS,VALID_TAPES,workers)
    if stamp != protocol(folder):
        raise ValueError("Modified validation inputs")
    write_rows(folder/"validation.csv",rows)
    write(folder/"validation.json",report)
    write(folder/"lock.json",dict(stamp,validation=digest(folder/"validation.csv"),
                                  validation_summary=digest(folder/"validation.json")))
    check_lock(folder)
    print("Pre-decode lock",digest(folder/"lock.json"))


def sensitivity(rows):
    panels = data.manifest()["panels"]
    days = data.days()
    complete = tuple(d for d in days if not panels[d]["coverage"]["missing"])
    if complete and complete != days:
        return m.summarize([r for r in rows if r["day"] in complete],complete,SEEDS,TAPES)
    return None


def run(output, workers, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    learned = check_lock()
    axes = (source.VALID[:2],SEEDS[:1],TAPES[:2],workers,100) if smoke else (data.days(),SEEDS,TAPES,workers)
    rows,report = replay(learned,*axes)
    check_lock()
    output.mkdir(parents=True)
    for t,p in product(m.TASKS,m.PROFILES):
        write_rows(output/f"runs-{t}-{p}.csv",[r for r in rows if (r["task"],r["profile"]) == (t,p)])
    write(output/"report.json",report)
    if not smoke:
        subset = sensitivity(rows)
        if subset:
            write(output/"complete.json",subset)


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
