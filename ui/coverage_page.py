"""Compare calibration, watch limits and learned actions on a fixed calendar."""
from collections import Counter
from itertools import product
import json

import streamlit as st

from src.agent_rl.coverage import data, flow, metrics as m
from ui import spatial_page as view

REPORT = data.ROOT / "report.json"
POLICIES = {
    "prior": "原时空监督", "prior_rl": "原联合", "global": "重校全局阈值",
    "dual": "自适应监督", "open": "单步无保护", "old_guard": "原联合加保护",
    "voi": "单步加保护", "query": "只学查询", "wait": "只学等待", "rl": "安全联合",
}
EFFECTS = {
    ("global", "prior"): "更新全局阈值",
    ("dual", "global"): "引入覆盖校准",
    ("old_guard", "prior_rl"): "原联合加等待保护",
    ("voi", "open"): "单步收益加等待保护",
    ("query", "voi"): "只学习查询",
    ("wait", "voi"): "只学习等待",
    ("rl", "voi"): "联合学习两种动作",
}


def _guard(panel):
    """Check pooled delay implied by the two disjoint evaluation populations."""
    ceiling = 600 * flow.GRANT[panel["task"]] / flow.COST
    for arm in m.GUARDED:
        score = panel["summary"][arm]
        total = 0.
        for key, n in (("delay_seconds", panel["n"]),
                       ("bg_delay_seconds", panel["full_n"] - panel["n"])):
            if n:
                delay = score[key]
                if delay is None or delay > 600 * flow.DEADLINE + 1e-8:
                    raise ValueError("Invalid deadline")
                total += n * delay
        if total / panel["full_n"] > ceiling + 1e-8:
            raise ValueError("Exceeded fleet waiting allowance")


def _load(validation=False):
    path = REPORT.with_name("validation.json") if validation else REPORT
    days = data.VALID if validation else data.DAYS
    study = json.loads(path.read_text(encoding="utf-8"))
    if study["target"] != m.TARGET or study["fpr_cap"] != m.FPR_CAP or study["draws"] < 1:
        raise ValueError("Invalid protocol")
    panels, fleet = {}, {}
    for panel in study["panels"]:
        key = panel["task"], panel["profile"]
        if (panel["mode"] != "day" or key in panels or
                tuple(r["day"] for r in panel["daily"]) != tuple(days)):
            raise ValueError("Unexpected study dates or traffic")
        view._check_panel(panel, policies=POLICIES, pairs=m.PAIRS)
        _guard(panel)
        calendar = Counter(d[:7] for d in days)
        for contrast in panel["comparisons"]:
            if {k: v["days"] for k, v in contrast["monthly"].items()} != calendar:
                raise ValueError("Inconsistent day counts")
            for month in contrast["monthly"].values():
                if not 0 <= month["wins"]["constrained"] <= month["valid"]["constrained"] <= month["days"]:
                    raise ValueError("Invalid monthly wins")
        for label, cols in ((None, ("n", "full_n")), (key[0], ("positive", "full_positive"))):
            support = [tuple(r[k] for k in cols) for r in panel["daily"]]
            if fleet.setdefault(label, support) != support:
                raise ValueError("Inconsistent populations")
        panels[key] = panel
    if set(panels) != set(product(m.TASKS, m.PROFILES)):
        raise ValueError("Incomplete comparison")
    monthly = {t: study["breakdown"]["by_task"][t]["month"] for t in m.TASKS}
    for months in monthly.values():
        if set(months) != {d[:7] for d in days}:
            raise ValueError("Wrong month coverage")
        for scores in months.values():
            if set(scores) != set(POLICIES):
                raise ValueError("Incomplete month")
            for row in scores.values():
                for k in view.OUTCOMES:
                    if row[k] is not None and not 0 <= row[k] <= (3000 if k.endswith("seconds") else 1):
                        raise ValueError("Impossible monthly outcome")
    return panels, monthly, study["draws"]


def _month_deltas(monthly, candidate, control):
    for month, scores in sorted(monthly.items()):
        row = {"月份": month}
        for key, label in view.OUTCOMES.items():
            a, b = scores[candidate][key], scores[control][key]
            seconds = key.endswith("seconds")
            row[label] = ("—" if a is None or b is None else
                          format(a-b, "+.2f") if seconds else format(100*(a-b), "+.3f"))
        yield row


def render_coverage():
    st.markdown("#### 覆盖校准和等待保护分别改善了什么？")
    validation = st.checkbox("查看开发期验证日", key="coverage_validation")
    try:
        panels, months, draws = _load(validation)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError, IndexError):
        file = "validation.json" if validation else "report.json"
        st.warning(f"报告缺失或内容不一致，请检查 docs/coverage/{file}。")
        return
    left, right = st.columns(2)
    task = view.TASKS[left.selectbox("预测任务", list(view.TASKS), key="coverage_task")]
    profile = view.PROFILES[right.selectbox("共享预算", list(view.PROFILES), key="coverage_profile")]
    p = panels[task, profile]
    pairs = {(r["candidate"], r["control"]): r for r in p["comparisons"]}
    options = {f"{POLICIES[a]} − {POLICIES[b]}": (a, b) for a, b in m.PAIRS}
    selected = st.selectbox("候选策略减去对照策略", list(options), key="coverage_pair")
    a, b = options[selected]
    pair = pairs[a, b]
    calendar = Counter(d["day"][:7] for d in p["daily"])
    dates = "、".join(f"{month} 共 {n} 天" for month, n in sorted(calendar.items()))
    sample = "开发期验证" if validation else "独立盲测"
    st.caption(f"{sample} · {dates}。首见 {p['n']:,} 艘，背景 {p['full_n']-p['n']:,} 船次。"
               f"每种策略每轮实付 {p['quota']:,} 次查询，失败照常计费。")
    if not validation:
        st.caption("原计划 12 天。7 月 3 日连续缺报 32 分钟，超过 30 分钟的覆盖上限，未替换日期。"
                   "7 月 29 日缺报 1 分钟，完整日复核另见研究报告。")
    st.markdown(f"#### {POLICIES[a]}的实际报警")
    columns = st.columns(4)
    for i, (role, label) in enumerate((("new", "首见"), ("background", "背景"))):
        recall = p["recall"][a][role]
        fpr = p["fpr"][a][role]
        columns[2*i].metric(label+"召回率", view._fmt(recall["pooled"]))
        columns[2*i].caption("最低日召回 " + view._fmt(recall["minimum_day"]))
        columns[2*i+1].metric(label+"误报率", view._fmt(fpr["pooled"]))
        columns[2*i+1].caption("最高日误报 " + view._fmt(fpr["maximum_day"]))
    st.caption("两组各自要求召回率 ≥ 90%、误报率 ≤ 80%。误报以负例为分母，报警占比以全组为分母。"
               "无有效分母时显示 —。这是 AIS 代理任务的研究界限，不能用于值班告警。")
    limit = 600 * flow.GRANT[task] // flow.COST
    st.caption(f"加保护的策略在预热后每船最多等待 {600*flow.DEADLINE:,} 秒，全流量平均上限为 {limit:,} 秒。"
               "背景船的召回、误报和延迟仍需单独检验。")
    st.dataframe(list(view._scores(p, pair, policies=POLICIES)), hide_index=True, width="stretch")
    st.markdown(f"#### 同时满足相对改善和双重约束　{view._status(pair['stable_constrained'])}")
    st.caption(f"按 UTC 日配对重采样 {draws:,} 次。下表及后续各表中，错误率用百分点，延迟用秒，负值表示下降。")
    st.dataframe([dict(zip(("指标", "差值", "95% 区间"), (name, *view._effects(pair, k)), strict=True))
                  for k, name in view.OUTCOMES.items()], hide_index=True, width="stretch")
    st.markdown("#### 分开看校准、等待限制和学习效果")
    st.caption("只学查询、只学等待和联合学习均对比单步加保护。"
               "交互项为安全联合减只学查询、减只学等待、加单步加保护。")
    changes = [(label, pairs[key]) for key, label in EFFECTS.items()] + [("查询与等待交互项", p["interaction"])]
    st.dataframe([{"干预": label, **{name: view._effects(record, k)[0] for k, name in view.OUTCOMES.items()}}
                  for label, record in changes], hide_index=True, width="stretch")
    with st.expander("按月比较所选策略"):
        wins = "、".join(f"{k} 共 {v['wins']['constrained']} / {v['valid']['constrained']} 天"
                        for k, v in sorted(pair["monthly"].items()))
        st.caption(f"当前预算下同时达到相对改善与双重约束的天数为 {wins}。分母仅含可判断的日期。")
        st.caption(f"{selected}。下表按当前任务的两档预算等权汇总，切换单一预算不会改变此表。")
        st.dataframe(list(_month_deltas(months[task], a, b)), hide_index=True, width="stretch")
    with st.expander("逐项核对背景保护和稳定性"):
        st.caption("分母是可判断的比较数。稳定通过要求总体、每日、每个种子与故障组合和区间不利端均达标。"
                   "背景保护要求漏报率、误报率和延迟均不增加。")
        st.dataframe([{"判据": label, "配对组": view._wins(pair, "group", k), "日期": view._wins(pair, "day", k),
                       "种子与故障组合": view._wins(pair, "trial", k), "稳定性": view._status(pair["stable_"+k])}
                      for k, label in view.CHECKS.items()], hide_index=True, width="stretch")
    with st.expander("逐日样本与配额"):
        st.dataframe([{"日期（UTC）": r["day"], "首见船次": r["n"], "首见正例": r["positive"],
                       "背景船次": r["full_n"]-r["n"], "背景正例": r["full_positive"]-r["positive"],
                       "实付查询": r["quota"]} for r in p["daily"]], hide_index=True, width="stretch")
