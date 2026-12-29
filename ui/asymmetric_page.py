"""Review asymmetric early exits and query matching without running replay."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from ui.listwise_page import _deltas, _rate
from ui.preference_page import METRICS, PROFILES, TASKS, _difference, _signed

REPORT = Path(__file__).resolve().parents[1] / "docs" / "asymmetric" / "report.json"
STUDIES = {"retrospective": "回溯盲测", "forward": "后续日期盲测"}
MODES = {"matched": "离线严格配平", "paced": "在线跟踪主动比例", "free": "自由推迟查询"}
FOCAL = "listwise_risk"
POLICIES = {
    "greedy": "贪心分配",
    "pairwise": "成对偏好",
    "listwise": "全日列表偏好 · 无早停",
    "symmetric": "全日列表偏好 · 对称早停",
    "hard_risk": "硬标签排序 · 风险早停",
    "soft_risk": "软标签排序 · 风险早停",
    "local_risk": "已到船列表偏好 · 风险早停",
    FOCAL: "全日列表偏好 · 风险早停",
}


def _check_summary(row, *, pooled=False):
    n, pos, quota = row["n"], row["positive"], row["quota"]
    if n <= 0 or not 0 <= pos <= n or quota < 0 or set(row["summary"]) != set(POLICIES):
        raise ValueError("Invalid support")
    for s in row["summary"].values():
        if not isclose(s["queries"] * n, quota, abs_tol=1e-9):
            raise ValueError("Unmatched query quota")
        if not all(0 <= s[k] < float("inf") for k in ("delay_minutes", "loss", "failures")):
            raise ValueError("Invalid average")
        for key, count in (("fnr", pos), ("fpr", n - pos)):
            value = s[key]
            if (count and not 0 <= value <= 1) or (not count and value is not None):
                raise ValueError("Invalid class rate")
        if pooled:
            for key in ("active_share", "exit_rate", "coverage_by30", "clear_exit_rate",
                        "alert_exit_rate", "early_miss_rate", "early_false_rate"):
                if s[key] is not None and not 0 <= s[key] <= 1:
                    raise ValueError(f"Invalid {key}")
            if (s["active_share"] is None) != (quota == 0):
                raise ValueError("Missing active share")
            delay = s["detected_delay_minutes"]
            if delay is not None and not 0 <= delay <= 50:
                raise ValueError("Invalid detection delay")


def _check_panel(panel, matched):
    groups, equal = panel["groups"], panel["matched_groups"]
    daily = panel["daily"]
    if (min(panel["days"], panel["runs"]) < 1 or groups != panel["days"] * panel["runs"]
            or not 0 <= equal <= groups or (matched and equal != groups)
            or len(daily) != panel["days"] or len({r["day"] for r in daily}) != panel["days"]
            or set(panel["paired"]) != set(POLICIES) - {FOCAL}
            or any(sum(r[k] for r in daily) != panel[k] for k in ("n", "positive", "quota"))):
        raise ValueError("Incomplete comparison or unmatched active counts")
    _check_summary(panel, pooled=True)
    for row in daily:
        _check_summary(row)
    focal = panel["summary"][FOCAL]
    for name, pair in panel["paired"].items():
        other = panel["summary"][name]
        if (not equal <= pair["matched_groups"] <= groups or not 0 <= pair["joint_groups"] <= groups
                or (pair["matched_groups"] == groups and other["active_share"] != focal["active_share"])):
            raise ValueError("Inconsistent active query matching")
        if pair["delta"]["queries"] != 0 or pair["ci95"]["queries"] != [0, 0]:
            raise ValueError("Different query totals")
        passed = True
        for key, *_ in METRICS:
            expected = _difference(focal[key], other[key])
            delta = pair["delta"][key]
            lo, hi = pair["ci95"][key]
            if expected is None:
                if any(v is not None for v in (delta, lo, hi)):
                    raise ValueError("Undefined class rate")
                passed = False
            elif not isclose(delta, expected, abs_tol=1e-9) or not isfinite(lo) or not isfinite(hi) or lo > hi:
                raise ValueError("Invalid contrast")
            else:
                passed &= max(delta, hi) <= 0 if key == "loss" else max(delta, hi) < 0
        for key, size in (("day_wins", panel["days"]), ("run_wins", panel["runs"])):
            wins = pair[key]
            if not all(0 <= wins["joint"] <= wins[k] <= size for k in ("fnr", "fpr", "delay_minutes")):
                raise ValueError("Impossible joint wins")
            passed &= wins["joint"] == size
        if pair["stable"] is not passed:
            raise ValueError("Invalid stability decision")


def _load():
    studies = json.loads(REPORT.read_text(encoding="utf-8"))["studies"]
    if "retrospective" not in studies or not set(studies) <= set(STUDIES):
        raise ValueError("Unknown or missing study")
    results = {}
    for study, reports in studies.items():
        if set(reports) != set(MODES):
            raise ValueError("Missing query mode")
        results[study] = {}
        common = {}
        for mode, report in reports.items():
            spec = report["definitions"]
            if spec["focal"] != FOCAL or spec["draws"] < 1 or spec["matched"] is not (mode == "matched"):
                raise ValueError("Wrong study protocol")
            panels = {}
            for panel in report["panels"]:
                key = panel["task"], panel["profile"]
                _check_panel(panel, mode == "matched")
                support = [(r["day"], r["n"], r["positive"], r["quota"]) for r in panel["daily"]]
                if key in panels or common.setdefault(key, support) != support:
                    raise ValueError("Repeated panel or different study support")
                panels[key] = panel
            if set(panels) != set(product(TASKS.values(), PROFILES.values())):
                raise ValueError("Incomplete tasks or budgets")
            results[study][mode] = panels, spec["draws"]
    return results


def _scores(panel, baseline):
    rows, exits = [], []
    for name in dict.fromkeys((FOCAL, baseline, *POLICIES)):
        s = panel["summary"][name]
        delay = s["detected_delay_minutes"]
        rows.append({"策略": POLICIES[name], "漏报率": _rate(s["fnr"]), "误报率": _rate(s["fpr"]),
                     "延迟（分钟）": f"{s['delay_minutes']:.3f}", "平均损失": f"{s['loss']:.5f}",
                     "主动查询比例": _rate(s["active_share"]), "早停率": _rate(s["exit_rate"])})
        exits.append({"策略": POLICIES[name], "30 分钟内检出率": _rate(s["coverage_by30"]),
                      "检出延迟（分钟）": "—" if delay is None else f"{delay:.3f}",
                      "提前放行率": _rate(s["clear_exit_rate"]), "提前放行中漏报占比": _rate(s["early_miss_rate"]),
                      "提前报警率": _rate(s["alert_exit_rate"]), "提前报警中误报占比": _rate(s["early_false_rate"])})
    return rows, exits


def _controls(panel):
    rows = []
    for name in POLICIES:
        if name == FOCAL:
            continue
        pair = panel["paired"][name]
        rows.append({"对照策略": POLICIES[name], **_deltas(pair["delta"]),
                     "主动次数相同组数": pair["matched_groups"], "联合达标组数": pair["joint_groups"],
                     "达标天数": pair["day_wins"]["joint"], "达标组合数": pair["run_wins"]["joint"],
                     "稳定通过": "是" if pair["stable"] else "否"})
    return rows


def render_asymmetric():
    st.markdown("#### 分开学习提前报警与提前放行，能否减少漏报、误报和等待？")
    try:
        results = _load()
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        st.warning("风险早停报告缺失或数据不匹配，请检查 docs/asymmetric/report.json。")
        return
    a, b = st.columns(2)
    studies = {v: k for k, v in STUDIES.items() if k in results}
    study = studies[a.selectbox("盲测数据", list(studies), key="asymmetric_study")]
    modes = {v: k for k, v in MODES.items()}
    mode = modes[b.selectbox("查询调度", list(modes), key="asymmetric_mode")]
    if mode == "matched":
        st.info("仅用于离线对照。先在线跟踪主动比例，再取同组八种策略中最少的主动查询次数作为上限。"
                "重放时达到上限后只执行强制查询。上线时无法预知这项上限。")
    elif mode == "paced":
        st.caption("主动查询的上限按已发额度的 75% 四舍五入。各策略实际比例可能不同。")
    else:
        st.caption("允许策略自行推迟查询，不追踪主动比例。")
    a, b, c = st.columns([2, 2, 4])
    task = TASKS[a.selectbox("预测任务", list(TASKS), key="asymmetric_task")]
    profile = PROFILES[b.selectbox("共享预算", list(PROFILES), key="asymmetric_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[c.selectbox("对照策略", list(choices), index=list(choices.values()).index("soft_risk"),
                                   key="asymmetric_baseline")]
    panels, draws = results[study][mode]
    panel = panels[task, profile]
    pair = panel["paired"][baseline]
    status = "通过" if pair["stable"] else "未通过"
    st.markdown(f"#### 相对{POLICIES[baseline]}，稳定性检验{status}")
    st.caption(f"差值为全日列表偏好加风险早停减去对照。按整天配对重采样 {draws:,} 次。"
               "漏报率、误报率、平均延迟均须严格下降，平均损失不能增加。"
               "总体、95% 区间上界、每个日期和每个种子与故障序列组合都须达标。")
    for col, (key, label, scale, digits) in zip(st.columns(4), METRICS):
        col.metric(label, _signed(pair["delta"][key], scale, digits))
        lo, hi = (_signed(v, scale, digits) for v in pair["ci95"][key])
        col.caption(f"95% 区间 [{lo}, {hi}]")
    st.caption(f"联合达标 {pair['joint_groups']} / {panel['groups']} 组，按日期汇总后达标 "
               f"{pair['day_wins']['joint']} / {panel['days']} 天，按种子与故障序列汇总后达标 "
               f"{pair['run_wins']['joint']} / {panel['runs']} 个组合。")
    st.markdown(f"#### 每种策略每轮共查询 {panel['quota']:,} 次，失败照常计费")
    st.caption(f"{panel['n']:,} 个船舶窗口中有 {panel['positive']:,} 个正例。主动查询占比按非强制查询次数计算。"
               f"八种策略主动次数完全相同的有 {panel['matched_groups']} / {panel['groups']} 组。")
    scores, exits = _scores(panel, baseline)
    st.dataframe(scores, hide_index=True, width="stretch")
    st.markdown("#### 提前放行与提前报警的代价")
    st.caption("检出延迟只统计正确报警，30 分钟内检出率以全部正例为分母。提前放行率和提前报警率以全部窗口为分母。"
               "提前放行中的漏报占比和提前报警中的误报占比各自单独计算。缺少分母时显示「—」。")
    st.dataframe(exits, hide_index=True, width="stretch")
    with st.expander("查看其他对照与逐日差值"):
        st.dataframe(_controls(panel), hide_index=True, width="stretch")
        rows = []
        for r in panel["daily"]:
            x, y = r["summary"][FOCAL], r["summary"][baseline]
            delta = {k: _difference(x[k], y[k]) for k, *_ in METRICS}
            rows.append({"日期（UTC）": r["day"], "船数": r["n"], "各策略查询次数": r["quota"],
                         **_deltas(delta)})
        st.dataframe(rows, hide_index=True, width="stretch")
