"""Read paired all-day dispatcher comparisons without fitting a policy."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from ui.concurrent_page import TASKS

REPORT = Path(__file__).resolve().parents[1] / "docs" / "preference" / "report.json"
PROFILES = {"紧张": "tight", "中等": "medium"}
FOCAL = "preference"
POLICIES = {
    "priority_sl": "监督优先级 · 仅排查询",
    "greedy": "贪心 · 沿用信用报价",
    "imitation": "监督模仿 · 反事实胜者",
    "value": "全日回报回归",
    "myopic": "当前批次偏好",
    FOCAL: "全日等额偏好",
}
METRICS = (("fnr", "漏报率差（百分点）", 100, 2), ("fpr", "误报率差（百分点）", 100, 2),
           ("delay_minutes", "延迟差（分钟）", 1, 3), ("loss", "平均损失差", 1, 5))


def _difference(a, b):
    return None if a is None or b is None else a - b


def _signed(value, scale, digits):
    return "—" if value is None else f"{value * scale:+.{digits}f}"


def _check_summary(row):
    if (row["n"] <= 0 or not 0 <= row["positive"] <= row["n"] or row["quota"] < 0
            or set(row["summary"]) != set(POLICIES)):
        raise ValueError("Invalid support")
    for data in row["summary"].values():
        if not isclose(data["queries"] * row["n"], row["quota"], abs_tol=1e-9):
            raise ValueError("Unmatched query quota")
        if any(not 0 <= data[k] < float("inf") for k in ("failures", "delay_minutes", "loss")):
            raise ValueError("Invalid per-case averages")
        for k, n in (("fnr", row["positive"]), ("fpr", row["n"] - row["positive"])):
            if (n and not 0 <= data[k] <= 1) or (not n and data[k] is not None):
                raise ValueError("Invalid error rate")


def _check_pair(panel, name, pair):
    focal, baseline = panel["summary"][FOCAL], panel["summary"][name]
    upper = {}
    for key, *_ in METRICS:
        expected = _difference(focal[key], baseline[key])
        delta = pair["delta"][key]
        lo, hi = pair["ci95"][key]
        if expected is None:
            if any(v is not None for v in (delta, lo, hi)):
                raise ValueError("Undefined class rate")
        elif not isclose(delta, expected, abs_tol=1e-9) or not isfinite(lo) or not isfinite(hi) or lo > hi:
            raise ValueError("Inconsistent paired statistics")
        upper[key] = hi
    if pair["delta"]["queries"] != 0 or pair["ci95"]["queries"] != [0, 0]:
        raise ValueError("Unmatched query count")
    passed = all(v is not None and (v < 0 if k in ("fnr", "fpr") else v <= 0) for k, v in upper.items())
    for key, size in (("day_wins", panel["days"]), ("run_wins", panel["runs"])):
        wins = pair[key]
        if not 0 <= wins["joint"] <= min(wins["fnr"], wins["fpr"]) <= size:
            raise ValueError("Invalid joint wins")
        passed = passed and wins["joint"] == size
    if pair["stable"] is not passed:
        raise ValueError("Invalid stability decision")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    spec = report["definitions"]
    if spec["focal"] != FOCAL or spec["draws"] < 1:
        raise ValueError("Invalid protocol")
    panels = {}
    for panel in report["panels"]:
        key = panel["task"], panel["profile"]
        daily = panel["daily"]
        if (key in panels or min(panel["days"], panel["runs"]) < 1
                or len(daily) != panel["days"] or len({r["day"] for r in daily}) != panel["days"]
                or set(panel["paired"]) != set(POLICIES) - {FOCAL}
                or any(sum(r[k] for r in daily) != panel[k] for k in ("n", "positive", "quota"))):
            raise ValueError("Incomplete panel")
        _check_summary(panel)
        for row in daily:
            _check_summary(row)
        for name, pair in panel["paired"].items():
            _check_pair(panel, name, pair)
        panels[key] = panel
    if set(panels) != set(product(TASKS.values(), PROFILES.values())):
        raise ValueError("Incomplete tasks or profiles")
    return panels, spec["draws"]


def _scores(panel, baseline):
    rows = []
    for name in dict.fromkeys((FOCAL, baseline, *POLICIES)):
        scores = panel["summary"][name]
        rows.append({"策略": POLICIES[name],
                     "漏报率": "—" if scores["fnr"] is None else f"{scores['fnr']:.2%}",
                     "误报率": "—" if scores["fpr"] is None else f"{scores['fpr']:.2%}",
                     "平均延迟（分钟）": f"{scores['delay_minutes']:.3f}",
                     "平均损失": f"{scores['loss']:.5f}",
                     "每船查询": f"{scores['queries']:.4f}",
                     "每船失败查询": f"{scores['failures']:.4f}"})
    return rows


def _daily(panel, baseline):
    rows = []
    for r in panel["daily"]:
        a, b = r["summary"][FOCAL], r["summary"][baseline]
        delta = {label: _signed(_difference(a[k], b[k]), scale, digits) for k, label, scale, digits in METRICS}
        rows.append({"日期（UTC）": r["day"], "船数": r["n"], "正例": r["positive"],
                     "各策略查询次数": r["quota"], **delta})
    return rows


def render_preference():
    st.markdown("#### 查询次数相同，偏好学习能否同时降低漏报率和误报率？")
    st.caption("全日只有一个跨区调度台。六种策略共用同一组船舶决策模型，按日用完相同的查询额度。"
               "失败的请求也计入查询次数。")
    try:
        panels, draws = _load()
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        st.warning("全日偏好调度报告缺失或数据不匹配，请检查 docs/preference/report.json。")
        return
    a, b, c = st.columns([2, 2, 4])
    task = TASKS[a.selectbox("预测任务", list(TASKS), key="preference_task")]
    profile = PROFILES[b.selectbox("共享预算", list(PROFILES), key="preference_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[c.selectbox("对照策略", list(choices), index=2, key="preference_baseline")]
    panel = panels[task, profile]
    pair = panel["paired"][baseline]
    status = "通过" if pair["stable"] else "未通过"
    st.markdown(f"#### 相对{POLICIES[baseline]}，稳定性检验{status}")
    st.caption(f"联合达标 {pair['day_wins']['joint']} / {panel['days']} 天，"
               f"{pair['run_wins']['joint']} / {panel['runs']} 个训练种子与故障序列组合。"
               "联合达标要求两项错误率都降低，平均延迟和损失均不增加，查询次数相同。")
    st.caption(f"差值为全日等额偏好减去对照，负值表示更低。95% 区间按整天配对重采样 {draws:,} 次。"
               "稳定通过要求总体差值和区间上界均达标，每天及每个组合也都达标。")
    for col, (key, label, scale, digits) in zip(st.columns(4), METRICS):
        col.metric(label, _signed(pair["delta"][key], scale, digits))
        lo, hi = (_signed(v, scale, digits) for v in pair["ci95"][key])
        col.caption(f"95% 区间 [{lo}, {hi}]")
    st.markdown(f"#### 查询配平 · 每种策略每轮共 {panel['quota']:,} 次")
    st.caption(f"共 {panel['n']:,} 个船舶窗口，其中 {panel['positive']:,} 个正例。"
               "漏报率按正例、误报率按负例计算，其余按全部窗口计算。缺少对应类别时显示「—」。")
    st.dataframe(_scores(panel, baseline), hide_index=True, width="stretch")
    st.markdown("#### 逐日对比")
    st.caption("每行汇总当天的全部种子与故障序列组合。查询次数为各策略单轮的实际用量。")
    st.dataframe(_daily(panel, baseline), hide_index=True, width="stretch")
