"""Compare held-out vessel outcomes with full-traffic resource use offline."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS, _difference, _signed

REPORT = Path(__file__).resolve().parents[1] / "docs" / "traffic" / "report.json"
FOCAL = "actor_critic"
POLICIES = {
    "greedy": "即时风险基线",
    "soft": "软标签监督排序",
    "myopic": "短视策略梯度",
    FOCAL: "联合 Actor-Critic",
}
METRICS = (("fnr", "漏报率差（百分点）", 100, 3), ("fpr", "误报率差（百分点）", 100, 3),
           ("delay_minutes", "延迟差（秒）", 60, 2), ("loss", "全流每船损失差", 1, 5))
DIAGNOSTICS = (("scored_queries", "未见身份每船查询", 1, 5),
               ("active_share", "可选对象的查询占比（百分点）", 100, 3),
               ("full_fnr", "全流漏报率（百分点）", 100, 3),
               ("full_fpr", "全流误报率（百分点）", 100, 3),
               ("full_delay_minutes", "全流决策延迟（秒）", 60, 2))
COUNTS = ("n", "positive", "full_n", "full_positive", "quota")


def _label(name):
    return POLICIES.get(name, name)


def _check_summary(row, policies):
    n, pos, full, positives, quota = (row[k] for k in COUNTS)
    if (set(row["summary"]) != policies or not 0 <= pos <= n <= full or full < 1
            or not 0 <= positives - pos <= full - n or not 0 <= quota <= 2 * full):
        raise ValueError("Inconsistent full and held-out populations")
    for s in row["summary"].values():
        if (not isclose(s["queries"] * full, quota, abs_tol=1e-9)
                or not 0 <= s["failures"] <= s["queries"]
                or not 0 <= s["loss"] < float("inf")):
            raise ValueError("Invalid full-fleet accounting")
        for k, count, limit in (("fnr", pos, 1), ("fpr", n - pos, 1),
                                ("full_fnr", positives, 1), ("full_fpr", full - positives, 1),
                                ("delay_minutes", n, 50), ("full_delay_minutes", full, 50),
                                ("scored_queries", n, 2), ("active_share", quota, 1)):
            if (count and not 0 <= s[k] <= limit) or (not count and s[k] is not None):
                raise ValueError(f"Invalid {k}")
        scored = (s["scored_queries"] or 0) * n
        if not -1e-8 <= quota - scored <= 2 * (full - n) + 1e-8:
            raise ValueError("Query allocation exceeds available calls")


def _check_pair(panel, name, pair):
    focal, control = panel["summary"][FOCAL], panel["summary"][name]
    if pair["delta"]["queries"] != 0 or pair["ci95"]["queries"] != [0, 0]:
        raise ValueError("Unequal total calls")
    passed = True
    for metric in (*METRICS, *DIAGNOSTICS):
        k = metric[0]
        delta = pair["delta"][k]
        lo, hi = pair["ci95"][k]
        expected = _difference(focal[k], control[k])
        if expected is None:
            if any(v is not None for v in (delta, lo, hi)):
                raise ValueError("Undefined difference")
            if metric in METRICS:
                passed = False
        else:
            if not isclose(delta, expected, abs_tol=1e-9):
                raise ValueError("Invalid paired statistics")
            if lo is None and hi is None:
                # No valid bootstrap samples for this particular denominator.
                if metric in METRICS:
                    passed = False
            elif not isfinite(lo) or not isfinite(hi) or lo > hi:
                raise ValueError("Invalid interval")
            elif metric in METRICS:
                passed &= max(delta, hi) <= 0 if k == "loss" else max(delta, hi) < 0
    for field, total in (("day_wins", panel["days"]), ("run_wins", panel["runs"])):
        wins = pair[field]
        if not all(0 <= wins["joint"] <= wins[k] <= total for k in ("fnr", "fpr", "delay_minutes")):
            raise ValueError("Impossible joint win counts")
        passed &= wins["joint"] == total
    if not 0 <= pair["joint_groups"] <= panel["groups"] or pair["stable"] is not passed:
        raise ValueError("Invalid joint decision")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    spec = report["definitions"]
    if spec["focal"] != FOCAL or spec["draws"] < 1:
        raise ValueError("Invalid study protocol")
    panels, support = {}, {}
    for panel in report["panels"]:
        key = panel["task"], panel["profile"]
        daily, policies = panel["daily"], set(panel["summary"])
        if (key in panels or min(panel["days"], panel["runs"]) < 1
                or panel["days"] * panel["runs"] != panel["groups"]
                or len(daily) != panel["days"] or len({r["day"] for r in daily}) != panel["days"]
                or not set(POLICIES) <= policies or set(panel["paired"]) != policies - {FOCAL}
                or any(sum(r[k] for r in daily) != panel[k] for k in COUNTS)):
            raise ValueError("Incomplete traffic study")
        roster = sorted((r["day"], r["n"], r["full_n"]) for r in daily)
        design = (panel["runs"], policies, roster)
        if support.setdefault("design", design) != design:
            raise ValueError("Different vessel support, runs or controls")
        labels = sorted((r["day"], r["positive"], r["full_positive"]) for r in daily)
        if support.setdefault(panel["task"], labels) != labels:
            raise ValueError("Different labels across budgets")
        _check_summary(panel, policies)
        for row in daily:
            _check_summary(row, policies)
        for name, pair in panel["paired"].items():
            _check_pair(panel, name, pair)
        panels[key] = panel
    if set(panels) != set(product(TASKS.values(), PROFILES.values())):
        raise ValueError("Incomplete tasks or budgets")
    return panels, spec["draws"]


def _number(value, places):
    return "—" if value is None else f"{value:.{places}f}"


def _scores(panel, baseline):
    held, full = [], []
    for name in dict.fromkeys((FOCAL, baseline, *panel["summary"])):
        s = panel["summary"][name]
        held.append({"策略": _label(name), "漏报率": _rate(s["fnr"]), "误报率": _rate(s["fpr"]),
                     "平均延迟（分钟）": _number(s["delay_minutes"], 3),
                     "每船查询": _number(s["scored_queries"], 4)})
        full.append({"策略": _label(name), "漏报率": _rate(s["full_fnr"]), "误报率": _rate(s["full_fpr"]),
                     "平均延迟（分钟）": _number(s["full_delay_minutes"], 3),
                     "每船损失": _number(s["loss"], 5), "每船查询": _number(s["queries"], 4),
                     "每船失败查询": _number(s["failures"], 4), "可选对象的查询占比": _rate(s["active_share"])})
    return held, full


def _deltas(values):
    return {label: _signed(values[k], scale, digits) for k, label, scale, digits in METRICS}


def _comparisons(panel):
    return [{"对照策略": _label(name), **_deltas(pair["delta"]), "联合达标组": pair["joint_groups"],
             "稳定通过": "是" if pair["stable"] else "否"} for name, pair in panel["paired"].items()]


def _daily(panel, baseline):
    rows = []
    for row in panel["daily"]:
        x, y = row["summary"][FOCAL], row["summary"][baseline]
        diff = {k: _difference(x[k], y[k]) for k, *_ in METRICS}
        rows.append({"日期（UTC）": row["day"], "全流船次": row["full_n"], "未见船次": row["n"],
                     "各策略查询次数": row["quota"], **_deltas(diff)})
    return rows


def _allocation(pair):
    rows = []
    for key, label, scale, digits in DIAGNOSTICS:
        lo, hi = pair["ci95"][key]
        rows.append({"指标": label, "差值": _signed(pair["delta"][key], scale, digits),
                     "95% 下界": _signed(lo, scale, digits), "95% 上界": _signed(hi, scale, digits)})
    return rows


def render_traffic():
    st.markdown("#### 全船流共享查询额度，联合调度能否减少漏报、误报和等待？")
    try:
        panels, draws = _load()
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        st.warning("全船流调度报告缺失或数据不匹配，请检查 docs/traffic/report.json。")
        return
    a, b, c = st.columns([2, 2, 4])
    task = TASKS[a.selectbox("预测任务", list(TASKS), key="traffic_task")]
    profile = PROFILES[b.selectbox("共享预算", list(PROFILES), key="traffic_profile")]
    panel = panels[task, profile]
    choices = {_label(k): k for k in ("soft", *panel["paired"])}
    baseline = choices[c.selectbox("对照策略", list(choices), key="traffic_baseline")]
    pair = panel["paired"][baseline]
    status = "通过" if pair["stable"] else "未通过"
    st.markdown(f"#### 相对{_label(baseline)}，稳定性检验{status}")
    st.caption(f"差值为联合 Actor-Critic 减去对照。按 UTC 整日配对重采样 {draws:,} 次。"
               "未见身份的漏报率、误报率和平均决策延迟须同时下降，全船流每船损失不得增加。"
               "汇总结果、95% 区间上界、每个日期及每个种子与故障序列组合都须达标。")
    for col, (key, label, scale, digits) in zip(st.columns(4), METRICS):
        col.metric(label, _signed(pair["delta"][key], scale, digits))
        lo, hi = (_signed(v, scale, digits) for v in pair["ci95"][key])
        col.caption(f"95% 区间 [{lo}, {hi}]")
    st.caption(f"联合达标 {pair['joint_groups']} / {panel['groups']} 组，按日期汇总后达标 "
               f"{pair['day_wins']['joint']} / {panel['days']} 天，按种子与故障序列汇总后达标 "
               f"{pair['run_wins']['joint']} / {panel['runs']} 个组合。")
    held, full = _scores(panel, baseline)
    st.markdown(f"#### 未见身份 · {panel['n']:,} 个船舶窗口，{panel['positive']:,} 个正例")
    st.caption("仅在未见身份上衡量主要预测表现。平均延迟包括所有决策，缺少分母时显示「—」。"
               "低速和报告稀疏均为 AIS 代理标签。")
    st.dataframe(held, hide_index=True, width="stretch")
    st.markdown(f"#### 全船流 · 每种策略每轮实际查询 {panel['quota']:,} 次")
    st.caption(f"{panel['days']} 天共 {panel['full_n']:,} 个符合入队条件的船舶窗口，"
               f"含 {panel['full_positive']:,} 个正例。背景船舶参与调度，失败查询照常计费。"
               "环境给定查询名额。策略选择查询对象，再根据回复决定等待、报警或放行。"
               "可选对象的查询占比只统计候选数超过名额时发起的查询。分配给未见身份的次数可能不同。")
    st.dataframe(full, hide_index=True, width="stretch")
    with st.expander("查看其他对照与逐日差值"):
        st.dataframe(_comparisons(panel), hide_index=True, width="stretch")
        st.dataframe(_daily(panel, baseline), hide_index=True, width="stretch")
    with st.expander(f"查看相对{_label(baseline)}的查询分配和全船流差值"):
        st.dataframe(_allocation(pair), hide_index=True, width="stretch")
