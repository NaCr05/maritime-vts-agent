"""Offline paired evidence for the constrained recurrent scheduler."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS, _difference, _signed
from ui.traffic_page import COUNTS, _check_summary, _number

REPORT = Path(__file__).resolve().parents[1] / "docs" / "recurrent" / "report.json"
FOCAL = "rec_dual"
CONTROL = "rec_soft"
POLICIES = {
    "soft": "原软标签监督排序",
    "actor_critic": "原联合 Actor-Critic",
    "linear_dual": "线性约束 Actor-Critic",
    CONTROL: "共享 GRU 监督排序",
    "rec_myopic": "约束循环策略 · 单步优势",
    "guard": "验证集保护回退",
    "rec_ac": "循环 Actor-Critic · 无乘子",
    FOCAL: "受约束循环 Actor-Critic",
}
PRIMARY = (("fnr", "未见漏报率差（百分点）", 100, 3), ("fpr", "未见误报率差（百分点）", 100, 3),
           ("delay_minutes", "未见延迟差（秒）", 60, 2))
GUARDS = (("bg_fnr", "背景漏报率差（百分点）", 100, 3),
          ("bg_fpr", "背景误报率差（百分点）", 100, 3),
          ("loss", "全流每船损失差", 1, 5))
DIAGNOSTICS = (("bg_delay_minutes", "背景延迟差（秒）", 60, 2),
               ("scored_queries", "未见每船查询差", 1, 5), ("bg_queries", "背景每船查询差", 1, 5),
               ("full_fnr", "全流漏报率差（百分点）", 100, 3),
               ("full_fpr", "全流误报率差（百分点）", 100, 3),
               ("full_delay_minutes", "全流延迟差（秒）", 60, 2))
CHECKS = (("delay_minutes", "未见延迟下降", "stable_delay"), ("triple", "未见三项均下降", "stable_triple"),
          ("protected", "背景两类错误率均不升", "stable_protected"), ("joint", "联合达标", "stable"))


def _label(name):
    return POLICIES.get(name, name)


def _check_populations(row, policies):
    _check_summary(row, policies)
    n, pos, full, positives, _ = (row[k] for k in COUNTS)
    # Recover the full-fleet rates using the correct class denominators.
    for s in row["summary"].values():
        for held, bg, total, size, all_size, limit in (
                ("fnr", "bg_fnr", "full_fnr", pos, positives, 1),
                ("fpr", "bg_fpr", "full_fpr", n - pos, full - positives, 1),
                ("delay_minutes", "bg_delay_minutes", "full_delay_minutes", n, full, 50),
                ("scored_queries", "bg_queries", "queries", n, full, 2)):
            count = all_size - size
            if (count and not 0 <= s[bg] <= limit) or (not count and s[bg] is not None):
                raise ValueError("Invalid background rate")
            amount = (s[held] or 0) * size + (s[bg] or 0) * count
            if not isclose(amount, (s[total] or 0) * all_size, abs_tol=1e-8):
                raise ValueError("Fleet totals do not match the two populations")


def _check_pair(panel, name, pair):
    x, y = panel["summary"][FOCAL], panel["summary"][name]
    if pair["delta"]["queries"] != 0 or pair["ci95"]["queries"] != [0, 0]:
        raise ValueError("Unequal service counts")
    passed = {}
    for k, *_ in (*PRIMARY, *GUARDS, *DIAGNOSTICS):
        value = pair["delta"][k]
        lo, hi = pair["ci95"][k]
        expected = _difference(x[k], y[k])
        if expected is None:
            if any(v is not None for v in (value, lo, hi)):
                raise ValueError("Unexpected difference with no support")
        elif not isclose(value, expected, abs_tol=1e-9):
            raise ValueError("Incorrect difference")
        if lo is None and hi is None:
            passed[k] = False
        elif not isfinite(lo) or not isfinite(hi) or lo > hi:
            raise ValueError("Invalid paired bounds")
        else:
            passed[k] = max(value, hi) < 0 if k in ("fnr", "fpr", "delay_minutes") else max(value, hi) <= 0
    passed["triple"] = all(passed[k] for k, *_ in PRIMARY)
    passed["protected"] = passed["bg_fnr"] and passed["bg_fpr"]
    passed["joint"] = passed["triple"] and passed["protected"] and passed["loss"]
    for field, total in (("day_wins", panel["days"]), ("run_wins", panel["runs"]),
                         ("group_wins", panel["groups"])):
        wins = pair[field]
        if (not 0 <= wins["joint"] <= wins["protected"] <= total or
                not all(wins["joint"] <= wins["triple"] <= wins[k] <= total for k, *_ in PRIMARY)):
            raise ValueError("Invalid win counts")
        if field != "group_wins":
            for key, *_ in CHECKS:
                passed[key] &= wins[key] == total
    if pair["joint_groups"] != pair["group_wins"]["joint"] or any(
            pair[flag] is not passed[key] for key, _, flag in CHECKS):
        raise ValueError("Incorrect stability verdict")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    spec = report["definitions"]
    if spec["focal"] != FOCAL or spec["draws"] < 1:
        raise ValueError("Invalid study protocol")
    panels, support = {}, {}
    for panel in report["panels"]:
        key = panel["task"], panel["profile"]
        policies, daily = set(panel["summary"]), panel["daily"]
        if (key in panels or min(panel["runs"], panel["days"]) < 1 or
                panel["runs"] * panel["days"] != panel["groups"] or
                len(daily) != panel["days"] or len({r["day"] for r in daily}) != panel["days"] or
                not {CONTROL, FOCAL} <= policies or set(panel["paired"]) != policies - {FOCAL} or
                any(panel[k] != sum(r[k] for r in daily) for k in COUNTS)):
            raise ValueError("Incomplete comparison")
        design = (panel["runs"], policies, sorted((r["day"], r["full_n"], r["n"]) for r in daily))
        labels = sorted((r["day"], r["positive"], r["full_positive"]) for r in daily)
        if support.setdefault("design", design) != design or support.setdefault(panel["task"], labels) != labels:
            raise ValueError("Mismatched populations")
        for row in (panel, *daily):
            _check_populations(row, policies)
        for name, pair in panel["paired"].items():
            _check_pair(panel, name, pair)
        panels[key] = panel
    if set(panels) != set(product(TASKS.values(), PROFILES.values())):
        raise ValueError("Missing setting")
    return panels, spec["draws"]


def _scores(panel, baseline):
    tables = [], [], []
    for name in dict.fromkeys((FOCAL, baseline, *panel["summary"])):
        s = panel["summary"][name]
        for table, prefix, queries in zip(tables, ("", "bg_", "full_"),
                                          ("scored_queries", "bg_queries", "queries"), strict=True):
            table.append({"策略": _label(name), "漏报率": _rate(s[prefix + "fnr"]),
                          "误报率": _rate(s[prefix + "fpr"]),
                          "平均延迟（分钟）": _number(s[prefix + "delay_minutes"], 3),
                          "每船查询": _number(s[queries], 5)})
        tables[2][-1].update({"每船损失": _number(s["loss"], 5), "每船失败查询": _number(s["failures"], 5)})
    return tables


def _criteria(panel, pair):
    return [{"判据": label, "达标组": f"{pair['group_wins'][key]} / {panel['groups']}",
             "达标日": f"{pair['day_wins'][key]} / {panel['days']}",
             "达标种子与故障组合": f"{pair['run_wins'][key]} / {panel['runs']}",
             "稳定通过": "是" if pair[flag] else "否"} for key, label, flag in CHECKS]


def _daily(panel, baseline):
    result = []
    for row in panel["daily"]:
        x, y = row["summary"][FOCAL], row["summary"][baseline]
        delta = {label: _signed(_difference(x[k], y[k]), scale, digits)
                 for k, label, scale, digits in (*PRIMARY, *GUARDS)}
        result.append({"日期（UTC）": row["day"], "未见船次": row["n"], "背景船次": row["full_n"] - row["n"],
                       "每策略实付查询": row["quota"], **delta})
    return result


def _intervals(pair):
    result = []
    for key, label, scale, digits in DIAGNOSTICS:
        lo, hi = pair["ci95"][key]
        result.append({"指标": label, "差值": _signed(pair["delta"][key], scale, digits),
                       "95% 下界": _signed(lo, scale, digits), "95% 上界": _signed(hi, scale, digits)})
    return result


def render_recurrent():
    st.markdown("#### 缩短未见船舶的等待时间时，背景船舶的漏报和误报有没有增加？")
    try:
        panels, draws = _load()
    except (OSError, KeyError, ValueError, TypeError, OverflowError):
        st.warning("循环调度报告缺失或数据不匹配，请检查 docs/recurrent/report.json。")
        return
    a, b, c = st.columns([2, 2, 4])
    task = TASKS[a.selectbox("预测任务", list(TASKS), key="rec_task")]
    profile = PROFILES[b.selectbox("共享预算", list(PROFILES), key="rec_profile")]
    panel = panels[task, profile]
    choices = {_label(k): k for k in (CONTROL, *panel["paired"])}
    baseline = choices[c.selectbox("对照策略", list(choices), key="rec_baseline")]
    pair = panel["paired"][baseline]
    status = "通过" if pair["stable"] else "未通过"
    st.markdown(f"#### 相对{_label(baseline)}，联合稳定性检验{status}")
    st.caption(f"差值为{_label(FOCAL)}减去对照，负值表示降低。按 UTC 整日配对重采样 {draws:,} 次。"
               "延迟从预热结束计算，包含所有决策。缺少分母时显示「—」。")
    for metrics in (PRIMARY, GUARDS):
        for col, (key, label, scale, digits) in zip(st.columns(3), metrics, strict=True):
            col.metric(label, _signed(pair["delta"][key], scale, digits))
            lo, hi = (_signed(v, scale, digits) for v in pair["ci95"][key])
            col.caption(f"95% 区间 [{lo}, {hi}]")
    st.caption("联合达标要求未见身份的三项指标同时下降，背景船舶的漏报率和误报率均不升，"
               "各策略实际查询次数相等且全流每船损失不升。稳定通过要求汇总、95% 区间上界、"
               "每个日期和每个种子与故障组合均达标。")
    st.dataframe(_criteria(panel, pair), hide_index=True, width="stretch")
    held, bg, fleet = _scores(panel, baseline)
    st.markdown(f"#### 未见身份 · {panel['n']:,} 船次，{panel['positive']:,} 个正例")
    st.dataframe(held, hide_index=True, width="stretch")
    st.markdown(f"#### 背景船舶 · {panel['full_n'] - panel['n']:,} 船次，"
                f"{panel['full_positive'] - panel['positive']:,} 个正例")
    st.dataframe(bg, hide_index=True, width="stretch")
    st.markdown(f"#### 全船流 · {panel['full_n']:,} 船次，每策略每轮实付查询 {panel['quota']:,} 次")
    st.caption("实付查询包含失败尝试。策略可以改变两类船舶各自获得的查询数量。"
               "标签来自 AIS 低速与报告稀疏观测，无法代表真实事故。")
    st.dataframe(fleet, hide_index=True, width="stretch")
    with st.expander("按日期核对查询额度和结果差值"):
        st.dataframe(_daily(panel, baseline), hide_index=True, width="stretch")
    with st.expander("查看查询分配、背景延迟和全流差值区间"):
        st.dataframe(_intervals(pair), hide_index=True, width="stretch")
