"""Explore frozen traffic decisions, matched action ablations and support."""
from collections import Counter
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from src.agent_rl.spatial import metrics as m
from ui.preference_page import PROFILES

REPORT = Path(__file__).resolve().parents[1] / "docs" / "spatial" / "report.json"
TASKS = {"报告稀疏": "sparse", "低速记录": "slow"}
POLICIES = {
    "prior": "上轮监督", "prior_rl": "上轮决策收益 RL", "temporal": "时序监督",
    "peer": "船群空间监督", "dual": "完整时空监督", "voi": "单步收益",
    "query": "只学查询", "wait": "只学等待", "rl": "联合学习",
}
OUTCOMES = {
    "fixed_fpr": "首见误报率", "delay_seconds": "首见延迟", "fixed_fnr": "首见漏报率",
    "fixed_bg_fpr": "背景误报率", "bg_delay_seconds": "背景延迟", "fixed_bg_fnr": "背景漏报率",
}
CHECKS = {"recall": "两组召回达标", "fnr": "首见漏报不升", "fpr": "首见误报下降",
          "delay": "首见延迟下降", "background": "背景三项均不升", "actual": "全部相对改善条件"}
ABLATIONS = {
    ("query", "voi"): "只学查询 − 单步收益", ("wait", "voi"): "只学等待 − 单步收益",
    ("rl", "voi"): "联合学习 − 单步收益", ("rl", "wait"): "增加查询学习",
    ("rl", "query"): "增加等待学习",
}


def _check_delta(record, scores, arms):
    for k in (*OUTCOMES, "queries"):
        vals = [scores[a][k] for a in arms]
        delta, bounds = record["delta"][k], record["ci95"][k]
        if None in vals:
            if delta is not None or bounds is not None:
                raise ValueError("Missing support")
            continue
        expected = vals[0] - vals[1]
        if len(vals) == 4:
            expected += vals[3] - vals[2]
        if not isclose(delta, expected, abs_tol=1e-9):
            raise ValueError("Inconsistent contrast")
        if bounds is not None:
            lo, hi = bounds
            if not (isfinite(lo) and isfinite(hi) and lo <= hi):
                raise ValueError("Invalid confidence interval")
        if k == "queries" and (delta or bounds != [0., 0.]):
            raise ValueError("Different query budgets")


def _check_panel(p, *, policies=POLICIES, pairs=m.PAIRS):
    dates = p["daily"]
    if (not dates or p["groups"] <= 0 or p["groups"] % len(dates)
            or len({r["day"] for r in dates}) != len(dates)
            or any(p[k] != sum(r[k] for r in dates) for k in m.SUPPORT)):
        raise ValueError("Invalid date support")
    for r in dates:
        if not (0 <= r["positive"] <= r["n"]
                and 0 <= r["full_positive"] - r["positive"] <= r["full_n"] - r["n"]
                and r["quota"] == r["full_n"] // m.PROFILES[p["profile"]]):
            raise ValueError("Invalid daily counts")
    scores = p["summary"]
    if set(scores) != set(policies):
        raise ValueError("Missing policies")
    for a, row in scores.items():
        if not isclose(row["queries"], p["quota"]/p["full_n"], abs_tol=1e-10):
            raise ValueError("Unmatched service")
        for k in (*OUTCOMES, "alarm", "bg_alarm"):
            if row[k] is not None and not 0 <= row[k] <= (3000 if k.endswith("seconds") else 1):
                raise ValueError("Impossible endpoint")
        checks = []
        for role, prefix in (("new", ""), ("background", "bg_")):
            fnr, fp = row["fixed_"+prefix+"fnr"], row["fixed_"+prefix+"fpr"]
            recall, fpr = p["recall"][a][role], p["fpr"][a][role]
            if recall["pooled"] != _recall(fnr) or fpr["pooled"] != fp:
                raise ValueError("Inconsistent error rates")
            checks.extend((recall["stable"], fpr["stable"]))
        if p["constraints"][a]["stable"] is not m._all(checks):
            raise ValueError("Inconsistent constraint verdict")
    if tuple((v["candidate"],v["control"]) for v in p["comparisons"]) != pairs:
        raise ValueError("Mismatched pairs")
    sizes = {"group": p["groups"], "day": len(dates), "trial": p["groups"] // len(dates)}
    for v in p["comparisons"]:
        a = v["candidate"]
        _check_delta(v, scores, (a, v["control"]))
        for axis, size in sizes.items():
            for k in CHECKS:
                if not 0 <= v[axis+"_wins"][k] <= v[axis+"_valid"][k] <= size:
                    raise ValueError("Inconsistent support")
        if v["stable_constrained"] is not m._all([v["stable_actual"],p["constraints"][a]["stable"]]):
            raise ValueError("Inconsistent joint verdict")
    _check_delta(p["interaction"], scores, ("rl", "query", "wait", "voi"))


def _load(complete=False):
    if complete:
        from src.agent_rl.spatial import data
        audit = json.loads(REPORT.with_name("sensitivity.json").read_text(encoding="utf-8"))
        if audit["omitted"] != data.GAP_DAY or audit["missing_minutes"] != data.GAP:
            raise ValueError("Unexpected coverage exclusion")
        study = audit["complete"]
        if any([d["day"] for d in p["daily"]] != list(data.COMPLETE) for p in study["panels"]):
            raise ValueError("Incorrect sensitivity dates")
    else:
        study = json.loads(REPORT.read_text(encoding="utf-8"))
    if study["target"] != m.TARGET or study["fpr_cap"] != m.FPR_CAP or study["draws"] < 1:
        raise ValueError("Invalid protocol")
    panels, fleet = {}, {}
    for p in study["panels"]:
        key = p["task"], p["profile"]
        if key in panels or p["mode"] != "day":
            raise ValueError("Unexpected panel")
        _check_panel(p)
        for label, columns in ((None, ("n", "full_n")), (p["task"], ("positive", "full_positive"))):
            data = [(r["day"], *(r[k] for k in columns)) for r in p["daily"]]
            if fleet.setdefault(label, data) != data:
                raise ValueError("Inconsistent daily populations")
        panels[key] = p
    if set(panels) != set(product(m.TASKS, m.PROFILES)):
        raise ValueError("Incomplete study")
    return panels, study["draws"]


def _recall(miss):
    return None if miss is None else 1 - miss


def _fmt(x, pattern=".2%"):
    return "—" if x is None else format(x, pattern)


def _status(flag):
    return {True: "通过", False: "未通过", None: "无法判断"}[flag]


def _effects(record, key):
    scale, fmt = (1, "+.2f") if key.endswith("seconds") else (100, "+.3f")
    v, ci = record["delta"][key], record["ci95"][key]
    delta = "—" if v is None else format(v*scale, fmt)
    interval = "—" if ci is None else " 至 ".join(format(z*scale, fmt) for z in ci)
    return delta, interval


def _scores(panel, pair, *, policies=POLICIES):
    for a in dict.fromkeys((pair["candidate"], pair["control"], *policies)):
        row = panel["summary"][a]
        display = {"策略": policies[a]}
        for prefix, role in (("", "首见"), ("bg_", "背景")):
            display[role+"召回"] = _fmt(_recall(row["fixed_"+prefix+"fnr"]))
            display[role+"误报"] = _fmt(row["fixed_"+prefix+"fpr"])
            display[role+"报警占比"] = _fmt(row[prefix+"alarm"])
            display[role+"延迟（秒）"] = _fmt(row[prefix+"delay_seconds"], ".2f")
        display["稳定双约束"] = _status(panel["constraints"][a]["stable"])
        yield display


def _wins(record, axis, key):
    return f"{record[axis+'_wins'][key]} / {record[axis+'_valid'][key]}"


def render_spatial():
    st.markdown("#### 同样的付费额度下，学查询和学等待分别带来什么变化？")
    complete = False
    if REPORT.with_name("sensitivity.json").is_file():
        st.caption("4 月 27 日 UTC 08:02 至 08:06 没有有效 AIS 报告。可对照其余八个完整日。")
        complete = st.checkbox("排除 4 月 27 日，仅查看完整日", key="spatial_complete")
    try:
        panels, draws = _load(complete)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        st.warning("时空调度报告缺失或内容不一致，请检查 docs/spatial/report.json 和 sensitivity.json。")
        return
    left, right = st.columns(2)
    task = TASKS[left.selectbox("预测任务", list(TASKS), key="spatial_task")]
    profile = PROFILES[right.selectbox("共享预算", list(PROFILES), key="spatial_profile")]
    panel = panels[task, profile]
    pairs = {(r["candidate"], r["control"]): r for r in panel["comparisons"]}
    options = {f"{POLICIES[a]} − {POLICIES[b]}": (a,b) for a,b in m.PAIRS}
    selected = st.selectbox("候选策略减去对照策略", list(options), key="spatial_pair")
    pair = pairs[options[selected]]
    candidate = pair["candidate"]
    months = Counter(d["day"][:7] for d in panel["daily"])
    calendar = "、".join(f"{month} 共 {n} 天" for month,n in sorted(months.items()))
    st.caption(f"全天分散到达，{calendar}。首见 {panel['n']:,} 艘，背景 {panel['full_n']-panel['n']:,} 船次。"
               f"每个策略每轮实付 {panel['quota']:,} 次查询，失败也计费。")
    if 1 in months.values():
        st.caption("只有一个测试日的月份无法反映月内变化，不能据此推断跨月稳定。")
    st.markdown(f"#### {POLICIES[candidate]}的实际报警")
    cols = st.columns(4)
    for i, (role,label) in enumerate((("new","首见"), ("background","背景"))):
        recall = panel["recall"][candidate][role]
        fpr = panel["fpr"][candidate][role]
        cols[2*i].metric(label+"召回率", _fmt(recall["pooled"]))
        cols[2*i].caption("最低日召回 " + _fmt(recall["minimum_day"]))
        cols[2*i+1].metric(label+"误报率", _fmt(fpr["pooled"]))
        cols[2*i+1].caption("最高日误报 " + _fmt(fpr["maximum_day"]))
    st.caption("两组各自要求召回率 ≥ 90%、误报率 ≤ 80%。此上限仅用于研究。误报率的分母为负例，"
               "报警占比的分母为全组船次。无有效分母时显示 —。低速和报告稀疏是 AIS 代理标签。")
    st.dataframe(list(_scores(panel, pair)), hide_index=True, width="stretch")

    st.markdown(f"#### 相对改善和双重约束同时稳定达标　{_status(pair['stable_constrained'])}")
    st.caption(f"按 UTC 日配对重采样 {draws:,} 次。误报和漏报以百分点计，延迟以秒计，负值表示下降。")
    st.dataframe([dict(zip(("指标", "差值", "95% 区间"), (label, *_effects(pair,k)), strict=True))
                  for k,label in OUTCOMES.items()], hide_index=True, width="stretch")
    st.markdown("#### 查询与等待消融")
    st.caption("四种策略共用完整时空分类器。单动作策略单独训练，另一项沿用单步方案。"
               "交互项为联合学习减只学查询、减只学等待、加单步收益。")
    contrasts = [(name,pairs[arms]) for arms,name in ABLATIONS.items()] + [("交互项",panel["interaction"])]
    st.dataframe([{"训练干预": name, **{label: _effects(record,k)[0] for k,label in OUTCOMES.items()}}
                  for name,record in contrasts], hide_index=True, width="stretch")
    with st.expander("逐项复核稳定性和背景保护"):
        st.caption("分母为可判断的比较数。稳定通过要求总体、每个日期、每种种子与故障组合和区间不利端均达标。"
                   "背景保护要求漏报率、误报率和延迟都不增加。")
        st.dataframe([{"判据": label, "配对组": _wins(pair,"group",k), "日期": _wins(pair,"day",k),
                       "种子与故障组合": _wins(pair,"trial",k), "稳定性": _status(pair["stable_"+k])}
                      for k,label in CHECKS.items()], hide_index=True, width="stretch")
    with st.expander("逐日样本与配额"):
        st.dataframe([{"日期（UTC）": r["day"], "首见船次": r["n"], "首见正例": r["positive"],
                       "背景船次": r["full_n"]-r["n"], "背景正例": r["full_positive"]-r["positive"],
                       "实付查询": r["quota"]} for r in panel["daily"]], hide_index=True, width="stretch")
