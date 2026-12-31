"""Explore delayed feedback, event decisions and paired calendar-day outcomes."""
from collections import Counter
from itertools import product
import json

import streamlit as st

from src.agent_rl.coverage import data as previous
from src.agent_rl.event import metrics as m, risk
from ui import spatial_page as view
from ui.coverage_page import _month_deltas

REPORT = risk.ROOT / "report.json"
POLICIES = {
    "sup": "覆盖校准监督", "prior": "原单步收益", "prior_rl": "原安全联合",
    "static": "单步收益 · 事件调度与固定阈值", "tick": "单步收益 · 每步重排",
    "voi": "单步收益 · 事件调度", "fixed": "每步重排联合 RL",
    "query": "事件 RL · 只学查询", "wait": "事件 RL · 只学等待", "rl": "事件联合 RL",
}
OBSERVED = ("static", "tick", "voi", "fixed", "query", "wait", "rl")


def _days(validation):
    if validation:
        return previous.VALID
    from src.agent_rl.event import data
    return data.days()


def _activity(counts):
    """Counters include every task, budget, seed and tape, including repeated paths."""
    for arm in OBSERVED:
        row = counts[arm]
        n, ticks = row["full_n"], row["full_ticks"]
        short, double, triple = (row[k] for k in ("hold1", "hold2", "hold3"))
        if not (n > 0 and row["visits"] == n + ticks - row["slept"]
                and short + double + triple + row["slept"] == ticks
                and short + 2*double + 3*triple - row["released"] == ticks
                and 0 <= row["interrupts"] <= row["released"] <= 2*row["interrupts"]
                and 0 <= row["infeasible_flags"] <= n and 0 < row["cut_sum"] < 1_000_000*n
                and min(short, double, triple, row["slept"], row["cut_updates"]) >= 0):
            raise ValueError("Inconsistent event totals")
        if arm in ("tick", "fixed") and (double or triple):
            raise ValueError("Non-unit wait in tick policy")
        if arm == "static" and row["cut_updates"]:
            raise ValueError("Fixed threshold changed")
        yield {"策略": POLICIES[arm], "每船决策次数": f"{row['visits']/n:.2f}",
               "两步等待": double, "三步等待": triple, "提前唤醒": row["interrupts"],
               "省去的决策次数": row["slept"], "阈值变动次数": row["cut_updates"],
               "平均终止阈值": f"{row['cut_sum']/(1_000_000*n):.4f}",
               "约束不可行时终止占比": f"{row['infeasible_flags']/n:.2%}"}


def _load(validation=False):
    path = REPORT.with_name("validation.json") if validation else REPORT
    study = json.loads(path.read_text(encoding="utf-8"))
    if study["target"] != m.TARGET or study["fpr_cap"] != m.FPR_CAP or study["draws"] < 1:
        raise ValueError("Invalid protocol")
    days = tuple(_days(validation))
    calendar = Counter(d[:7] for d in days)
    panels, fleet = {}, {}
    for p in study["panels"]:
        key = p["task"], p["profile"]
        if key in panels or p["mode"] != "day" or tuple(r["day"] for r in p["daily"]) != days:
            raise ValueError("Unexpected study dates or traffic")
        view._check_panel(p, policies=POLICIES, pairs=m.PAIRS)
        for pair in p["comparisons"]:
            if {k: v["days"] for k, v in pair["monthly"].items()} != calendar:
                raise ValueError("Wrong month coverage")
            for v in pair["monthly"].values():
                if not 0 <= v["wins"]["constrained"] <= v["valid"]["constrained"] <= v["days"]:
                    raise ValueError("Invalid wins")
        for label, cols in ((None, ("n", "full_n")), (key[0], ("positive", "full_positive"))):
            support = [tuple(r[k] for k in cols) for r in p["daily"]]
            if fleet.setdefault(label, support) != support:
                raise ValueError("Inconsistent populations")
        panels[key] = p
    if set(panels) != set(product(m.TASKS, m.PROFILES)):
        raise ValueError("Incomplete comparison")
    summary = study["breakdown"]
    months = {t: summary["by_task"][t]["month"] for t in m.TASKS}
    for by_month in months.values():
        if set(by_month) != set(calendar):
            raise ValueError("Missing monthly outcomes")
        for records in by_month.values():
            if set(records) != set(POLICIES):
                raise ValueError("Missing monthly policy")
            for row in records.values():
                for k in view.OUTCOMES:
                    if row[k] is not None and not 0 <= row[k] <= (3000 if k.endswith("seconds") else 1):
                        raise ValueError("Impossible monthly outcome")
    return panels, months, list(_activity(summary["counts"])), study["draws"]


def render_event():
    st.markdown("#### 延迟反馈和事件调度能否同时减少误报与等待？")
    validation = st.checkbox("查看开发期验证日", key="event_validation")
    try:
        panels, months, activity, draws = _load(validation)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError, IndexError):
        file = "validation.json" if validation else "report.json"
        st.warning(f"报告缺失或内容不一致，请检查 docs/event/{file} 和日期清单。")
        return
    left, right = st.columns(2)
    task = view.TASKS[left.selectbox("预测任务", list(view.TASKS), key="event_task")]
    profile = view.PROFILES[right.selectbox("共享预算", list(view.PROFILES), key="event_profile")]
    panel = panels[task, profile]
    options = {f"{POLICIES[r['candidate']]} − {POLICIES[r['control']]}": r for r in panel["comparisons"]}
    selected = st.selectbox("候选策略减去对照策略", list(options), key="event_pair")
    pair = options[selected]
    a, b = pair["candidate"], pair["control"]
    calendar = Counter(r["day"][:7] for r in panel["daily"])
    dates = "、".join(f"{month} 共 {n} 天" for month, n in sorted(calendar.items()))
    sample = "开发期验证" if validation else "独立盲测"
    st.caption(f"{sample} · {dates}。首见 {panel['n']:,} 艘，背景 {panel['full_n']-panel['n']:,} 船次。"
               f"每种策略每轮实付 {panel['quota']:,} 次查询，失败照常计费。")
    st.caption("在线共形阈值只使用入队七步后成熟的结局。最近六小时正负例各至少 64 个时更新，"
               "否则沿用每日初始阈值。事件策略可一次安排一至三步等待，信号变化会提前唤醒。")
    st.markdown(f"#### {POLICIES[a]}的实际报警")
    cols = st.columns(4)
    for i, (role, label) in enumerate((("new", "首见"), ("background", "背景"))):
        recall, fpr = panel["recall"][a][role], panel["fpr"][a][role]
        cols[2*i].metric(label+"召回率", view._fmt(recall["pooled"]))
        cols[2*i].caption("最低日召回 " + view._fmt(recall["minimum_day"]))
        cols[2*i+1].metric(label+"误报率", view._fmt(fpr["pooled"]))
        cols[2*i+1].caption("最高日误报 " + view._fmt(fpr["maximum_day"]))
    st.caption("首见和背景各自要求召回率 ≥ 90%、误报率 ≤ 80%。控制器只观察合并风险，无法保证两组分别达标。"
               "分母缺失时显示 —。这是 AIS 代理任务的研究界限，不能用于值班告警。")
    st.dataframe(list(view._scores(panel, pair, policies=POLICIES)), hide_index=True, width="stretch")
    st.markdown(f"#### 同时满足相对改善和双重约束　{view._status(pair['stable_constrained'])}")
    st.caption(f"按 UTC 日配对重采样 {draws:,} 次。错误率用百分点，延迟用秒。负值表示下降。")
    st.dataframe([dict(zip(("指标", "差值", "95% 区间"), (name, *view._effects(pair, k)), strict=True))
                  for k, name in view.OUTCOMES.items()], hide_index=True, width="stretch")
    with st.expander("按月核对所选策略"):
        wins = "、".join(f"{k} 共 {v['wins']['constrained']} / {v['valid']['constrained']} 天"
                        for k, v in sorted(pair["monthly"].items()))
        st.caption(f"当前预算下达到相对改善与双重约束的天数为 {wins}。分母仅含可判断的日期。")
        st.caption(f"{selected}。下表对当前任务两档预算等权汇总，切换预算不会改变此表。")
        st.dataframe(list(_month_deltas(months[task], a, b)), hide_index=True, width="stretch")
    with st.expander("分开核对背景保护和稳定性"):
        st.caption("稳定通过要求总体、每日、每个种子与故障组合和区间不利端均达标。"
                   "背景保护要求漏报率、误报率和延迟均不增加。")
        st.dataframe([{"判据": label, "配对组": view._wins(pair, "group", k), "日期": view._wins(pair, "day", k),
                       "种子与故障组合": view._wins(pair, "trial", k), "稳定性": view._status(pair["stable_"+k])}
                      for k, label in view.CHECKS.items()], hide_index=True, width="stretch")
    with st.expander("全部任务的事件与阈值统计"):
        st.caption("合并两项任务、两档预算、全部种子与故障序列，包含重复回放。承诺等待期间仍占用资源。"
                   "阈值不可行表示窗口内没有同时满足两项风险条件的阈值，不能据此判断单船报警正误。")
        st.dataframe(activity, hide_index=True, width="stretch")
    with st.expander("逐日样本与配额"):
        st.dataframe([{"日期（UTC）": r["day"], "首见船次": r["n"], "首见正例": r["positive"],
                       "背景船次": r["full_n"]-r["n"], "背景正例": r["full_positive"]-r["positive"],
                       "实付查询": r["quota"]} for r in panel["daily"]], hide_index=True, width="stretch")
