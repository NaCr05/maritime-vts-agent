"""Static report for ranking and learned early stopping under equal quotas."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from ui.preference_page import METRICS, PROFILES, TASKS, _difference, _signed

REPORT = Path(__file__).resolve().parents[1] / "docs" / "listwise" / "report.json"
FOCAL = "listwise_stop"
POLICIES = {
    "greedy": "贪心 · 旧信用报价",
    "pairwise": "重训等额偏好",
    "rank_sl": "监督排序",
    "listwise": "全日列表偏好",
    "rank_sl_stop": "监督排序 + 早停",
    "local_stop": "已到船列表偏好 + 早停",
    FOCAL: "全日列表偏好 + 早停",
}


def _check_summary(row, *, pooled=False):
    n, pos, quota = row["n"], row["positive"], row["quota"]
    if n <= 0 or not 0 <= pos <= n or quota < 0 or set(row["summary"]) != set(POLICIES):
        raise ValueError("Invalid listwise support")
    for s in row["summary"].values():
        if not isclose(s["queries"] * n, quota, abs_tol=1e-9):
            raise ValueError("Unmatched query quota")
        if not all(0 <= s[k] < float("inf") for k in ("loss", "delay_minutes", "failures")):
            raise ValueError("Invalid averages")
        rates = {"fnr": pos, "fpr": n - pos}
        if pooled:
            rates.update(active_share=quota, exit_rate=n)
        for k, denominator in rates.items():
            if (denominator and not 0 <= s[k] <= 1) or (not denominator and s[k] is not None):
                raise ValueError(f"Invalid {k}")


def _check_pair(panel, name, pair):
    a, b = panel["summary"][FOCAL], panel["summary"][name]
    if pair["delta"]["queries"] != 0 or pair["ci95"]["queries"] != [0, 0]:
        raise ValueError("Unmatched queries")
    passed = True
    for key, *_ in METRICS:
        expected = _difference(a[key], b[key])
        delta = pair["delta"][key]
        lo, hi = pair["ci95"][key]
        if expected is None:
            if any(v is not None for v in (delta, lo, hi)):
                raise ValueError("Undefined rate")
            passed = False
        else:
            if not isclose(delta, expected, abs_tol=1e-9) or not isfinite(lo) or not isfinite(hi) or lo > hi:
                raise ValueError("Invalid contrast")
            passed &= max(delta, hi) <= 0 if key == "loss" else max(delta, hi) < 0
    for key, size in (("day_wins", panel["days"]), ("run_wins", panel["runs"])):
        wins = pair[key]
        if not all(0 <= wins["joint"] <= wins[k] <= size for k in ("fnr", "fpr", "delay_minutes")):
            raise ValueError("Impossible joint wins")
        passed &= wins["joint"] == size
    if pair["stable"] is not passed:
        raise ValueError("Invalid stability decision")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    spec = report["definitions"]
    if spec["focal"] != FOCAL or spec["draws"] < 1:
        raise ValueError("Wrong listwise protocol")
    panels = {}
    for panel in report["panels"]:
        key = panel["task"], panel["profile"]
        daily = panel["daily"]
        if (key in panels or min(panel["days"], panel["runs"]) < 1
                or len(daily) != panel["days"] or len({r["day"] for r in daily}) != panel["days"]
                or set(panel["paired"]) != set(POLICIES) - {FOCAL}
                or any(sum(r[k] for r in daily) != panel[k] for k in ("n", "positive", "quota"))):
            raise ValueError("Incomplete comparison")
        _check_summary(panel, pooled=True)
        for row in daily:
            _check_summary(row)
        for name, pair in panel["paired"].items():
            _check_pair(panel, name, pair)
        panels[key] = panel
    if set(panels) != set(product(TASKS.values(), PROFILES.values())):
        raise ValueError("Incomplete tasks or budgets")
    return panels, spec["draws"]


def _rate(value):
    return "—" if value is None else f"{value:.2%}"


def _scores(panel, baseline):
    rows = []
    for name in dict.fromkeys((FOCAL, baseline, *POLICIES)):
        s = panel["summary"][name]
        rows.append({"策略": POLICIES[name], "漏报率": _rate(s["fnr"]), "误报率": _rate(s["fpr"]),
                     "平均延迟（分钟）": f"{s['delay_minutes']:.3f}", "平均损失": f"{s['loss']:.5f}",
                     "每船查询": f"{s['queries']:.4f}", "主动查询比例": _rate(s["active_share"]),
                     "提前终止率": _rate(s["exit_rate"])})
    return rows


def _deltas(delta):
    return {label: _signed(delta[k], scale, digits) for k, label, scale, digits in METRICS}


def _controls(panel):
    rows = []
    for name in POLICIES:
        if name == FOCAL:
            continue
        pair = panel["paired"][name]
        rows.append({"对照策略": POLICIES[name], **_deltas(pair["delta"]),
                     "联合达标天数": f"{pair['day_wins']['joint']} / {panel['days']}",
                     "达标组合数": f"{pair['run_wins']['joint']} / {panel['runs']}",
                     "稳定通过": "是" if pair["stable"] else "否"})
    return rows


def render_listwise():
    st.markdown("#### 同样的查询次数，列表排序和提前终止能否同时减少漏报、误报和等待？")
    st.caption("七种策略共用跨区调度台和相同的船舶决策模型。每轮按日用完同样的查询额度，失败请求照常计费。")
    try:
        panels, draws = _load()
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        st.warning("列表排序报告缺失或数据不匹配，请检查 docs/listwise/report.json。")
        return
    a, b, c = st.columns([2, 2, 4])
    task = TASKS[a.selectbox("预测任务", list(TASKS), key="listwise_task")]
    profile = PROFILES[b.selectbox("共享预算", list(PROFILES), key="listwise_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[c.selectbox("对照策略", list(choices), index=4, key="listwise_baseline")]
    panel = panels[task, profile]
    pair = panel["paired"][baseline]
    status = "通过" if pair["stable"] else "未通过"
    st.markdown(f"#### 相对{POLICIES[baseline]}，稳定性检验{status}")
    st.caption(f"联合达标 {pair['day_wins']['joint']} / {panel['days']} 天，"
               f"{pair['run_wins']['joint']} / {panel['runs']} 个种子与故障序列组合。"
               "漏报率、误报率和平均延迟都须严格下降，平均损失不能增加，查询次数须相同。")
    st.caption(f"差值为全日列表偏好加早停减去对照，负值表示更低。按整天配对重采样 {draws:,} 次。"
               "总体差值、95% 区间上界、每个日期和每个组合都要达标。")
    for col, (key, label, scale, digits) in zip(st.columns(4), METRICS):
        col.metric(label, _signed(pair["delta"][key], scale, digits))
        lo, hi = (_signed(v, scale, digits) for v in pair["ci95"][key])
        col.caption(f"95% 区间 [{lo}, {hi}]")
    st.markdown(f"#### 查询配平 · 每种策略每轮共 {panel['quota']:,} 次")
    st.caption(f"共 {panel['n']:,} 个船舶窗口，其中 {panel['positive']:,} 个正例。"
               "主动查询比例为非强制查询占全部查询的比例。提前终止率为模型主动提前结束的窗口占比。"
               "缺少分母时显示「—」。")
    st.dataframe(_scores(panel, baseline), hide_index=True, width="stretch")
    st.markdown("#### 全日列表偏好加早停与各策略的差值")
    st.dataframe(_controls(panel), hide_index=True, width="stretch")
    with st.expander("查看所选对照的逐日差值"):
        rows = []
        for r in panel["daily"]:
            x, y = r["summary"][FOCAL], r["summary"][baseline]
            delta = {k: _difference(x[k], y[k]) for k, *_ in METRICS}
            rows.append({"日期（UTC）": r["day"], "船数": r["n"], "各策略查询次数": r["quota"],
                         **_deltas(delta)})
        st.dataframe(rows, hide_index=True, width="stretch")
