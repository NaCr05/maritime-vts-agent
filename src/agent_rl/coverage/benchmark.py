"""Audit every transaction. Freeze validation, then replay the immutable holdout once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from ..belief import flow as base
from ..spatial import benchmark as prev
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
    names = ["calibration.json"]
    names += [f"policy-{t}-{p}.json" for t,p in product(m.TASKS,m.PROFILES)]
    return dict(sources={p.name:digest(p) for p in sorted(package.glob("*.py"))},
                previous=digest(prev.ROOT/"lock.json"), pinned_dates=digest(ROOT/"dates.json"),
                development=digest(data.DATA/"dev"/"manifest.json"), inputs=data.signature(data.DEV),
                artifacts={name:digest(folder/name) for name in names},
                train=list(data.TRAIN), calibration=list(data.CAL), learning=list(data.LEARN),
                validation=list(data.VALID), blind=list(DAYS), profiles=m.PROFILES,
                tasks=list(m.TASKS), policies=list(m.POLICIES), contrasts=[list(p) for p in m.PAIRS],
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(VALID_TAPES),
                target=m.TARGET, fpr_cap=m.FPR_CAP, draws=m.DRAWS, bootstrap=m.BOOTSTRAP_SEED,
                primary="Staggered traffic only. Sparse task at each budget, slow as a safeguard. "
                        "Compare rl minus dual and rl minus voi at equal cumulative spend per tick. Actual 90% recall "
                        "for each population. New misses no higher, new FPR and delay strictly lower, "
                        "background miss rate, FPR and delay no higher. Check overall, all UTC days, "
                        "seed x tape aggregates and adverse 95% bounds. Also check both FPR <=80%.",
                ablation="Relearn query only, wait only and joint with matched disturbances. "
                         "Relative to one-step utility, report joint minus both single effects.",
                coverage="Keep dates with all hours represented and up to 30 missing minutes. "
                         "Report complete dates as sensitivity. No replacement or imputation.",
                support="Retain every day. No positive new example means no matched ROC for that "
                        "scenario. No imputation, pooling of days or selection by test results.")


def fitted(folder=ROOT):
    models, prior_rules, prior_values, prior_actors = prev.check_lock()
    rules = c.read(folder)
    return (models,rules,old.values(rules),control.restore(folder),
            prior_rules,prior_values,prior_actors)


def check_lock(folder=ROOT):
    data.check_dates()
    expected = dict(protocol(folder), validation=digest(folder/"validation.csv"),
                    validation_summary=digest(folder/"validation.json"))
    if expected != _read(folder/"lock.json"):
        raise ValueError("Modified model, data, code or protocol")
    return fitted(folder)


class Audit(prior.Audit):
    def guarded(self,*args):
        control.audit(*args)
        self.count += 1


def evaluate(date, learned, seeds, tapes, audit):
    models,rules,values,actors,old_rules,old_values,old_actors = learned
    _,tables,laws,*_ = models[0][0]
    group = c.panel(date,models,rules)
    original = heads.Panel(group.base,{"dual":group.predictions["global"]})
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
                    head = "global" if arm == "prior" else arm
                    result = prev.settle(group,task,table,*shared,head,cut)
                    fixed[arm] = result
                else:
                    if arm in ("prior_rl","old_guard"):
                        current = original
                        actor = old_actors[task,profile,"rl",seed]
                        value = old_values[task,profile]
                    else:
                        current = group
                        actor = flow.MYOPIC if arm in ("voi","open") else actors[task,profile,arm,seed]
                        value = values[task,profile]
                    args = (current,task,profile,tape,table,law,value,actor)
                    if arm in m.GUARDED:
                        row,path = control.rollout(*args,trace=True)
                        audit.guarded(*args,row,path)
                    else:
                        row,path = flow.rollout(*args,trace=True)
                        audit.utility(*args,row,path)
                    result = prev.settle(current,task,table,row,path,"dual",value.cut)
                    if arm in ("voi","open"):
                        fixed[arm] = result
            else:
                result = fixed[arm]
            yield dict(mode="day",day=date,task=task,profile=profile,seed=seed,tape=h,policy=arm,**result)


def batch(job):
    date,learned,seeds,tapes = job
    audit = Audit()
    rows = list(evaluate(date,learned,seeds,tapes,audit))
    if audit.count != len(m.TASKS)*len(m.PROFILES)*len(tapes)*(3+5*len(seeds)):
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
    rows,report = replay(fitted(folder),data.VALID,SEEDS,VALID_TAPES,workers)
    if stamp != protocol(folder):
        raise ValueError("Modified validation inputs")
    write_rows(folder/"validation.csv",rows)
    write(folder/"validation.json",report)
    write(folder/"lock.json",dict(stamp,validation=digest(folder/"validation.csv"),
                                  validation_summary=digest(folder/"validation.json")))
    check_lock(folder)
    print("Pre-decode lock",digest(folder/"lock.json"))


def sensitivity(rows):
    panels = data.manifest("blind")["panels"]
    complete = tuple(d for d in DAYS if not panels[d]["coverage"]["missing"])
    if complete and complete != DAYS:
        return m.summarize([r for r in rows if r["day"] in complete],complete,SEEDS,TAPES)
    return None


def run(output, workers, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    axes = (data.VALID[:2],SEEDS[:1],TAPES[:2],workers,100) if smoke else (DAYS,SEEDS,TAPES,workers)
    rows,report = replay(check_lock(),*axes)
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
