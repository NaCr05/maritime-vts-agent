"""Compare deployed decision rules separately from the 90% ROC diagnostic."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from src.agent_rl.belief import metrics as m
from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS
from ui.scheduling_page import MATCHED, _intervals
from ui.traffic_page import _number

REPORT = Path(__file__).resolve().parents[1] / "docs" / "belief" / "report.json"
MODES = {"全天分散到达": "day", "集中到达压力测试": "rush"}
POLICIES = {
    "legacy": "排序基线", "erm": "经验风险", "dro": "分布鲁棒",
    "adaptive": "自适应监督调度", "info": "单步信息增益",
    "belief": "信念状态 RL", "rl": "主动查询 RL",
}
ACTUAL = {
    "fixed_fpr": "未见误报率", "delay_seconds": "未见延迟（秒）",
    "fixed_fnr": "未见漏报率", "fixed_bg_fnr": "背景漏报率",
    "fixed_bg_fpr": "背景误报率", "bg_delay_seconds": "背景延迟（秒）",
}
CHECKS = {
    "recall": "候选两组实际召回均达 90%", "fnr": "未见实际漏报不升",
    "fpr": "未见实际误报下降", "delay": "未见延迟下降", "background": "实际背景保护",
    "actual": "全部实际判据", "matched": "等召回附加判据", "joint": "同时通过两种口径",
}


def _recall_check(panel, name, counts):
    for group, field in m.MISSES.items():
        item = panel["recall"][name][group]
        pooled = item["pooled"]
        low, high = item["ci95"]
        if (not isclose(pooled, 1 - panel["summary"][name][field], abs_tol=1e-10)
                or not 0 <= low <= high <= 1):
            raise ValueError("Invalid actual recall")
        for axis, n in counts.items():
            value, passed = item["minimum_" + axis], item[axis + "s_ok"]
            if (not 0 <= item["minimum_group"] <= value + m.EPS or not 0 <= value <= pooled + m.EPS
                    or not 0 <= passed <= n or (value >= m.TARGET-m.EPS) != (passed == n)):
                raise ValueError("Inconsistent recall minimum")
        stable = min(pooled, low, item["minimum_day"], item["minimum_trial"]) >= m.TARGET-m.EPS
        if item["stable"] is not stable:
            raise ValueError("Invalid recall verdict")


def _check_pair(panel, pair, counts):
    a, b = pair["candidate"], pair["control"]
    for k in m.FIELDS:
        v = pair["delta"][k]
        lo, hi = pair["ci95"][k]
        if (not isclose(v, panel["summary"][a][k] - panel["summary"][b][k], abs_tol=1e-9)
                or not isfinite(lo) or not isfinite(hi) or lo > hi or k == "queries" and (v or lo or hi)):
            raise ValueError("Invalid paired estimate")
    recall = panel["recall"][a]
    for axis, n in counts.items():
        wins = pair[axis + "_wins"]
        if (not all(0 <= wins["joint"] <= wins[k] <= n for k in CHECKS)
                or not all(wins["actual"] <= wins[k] for k in ("recall", "fnr", "fpr", "delay", "background"))
                or not all(wins["recall"] <= v[axis + "s_ok"] for v in recall.values())):
            raise ValueError("Inconsistent wins")
    verdict = m.stable(pair, recall, counts["day"], counts["trial"])
    if (any(pair[k] is not v for k, v in verdict.items()) or pair["stable"] is not pair["stable_joint"]
            or any(pair[k + "_groups"] != pair["group_wins"][k] for k in ("joint", "actual"))):
        raise ValueError("Invalid stability verdict")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["target"] != m.TARGET or not isinstance(report["draws"], int) or report["draws"] < 1:
        raise ValueError("Invalid recall protocol")
    panels, support = {}, {}
    for panel in report["panels"]:
        key = mode, task, p = panel["mode"], panel["task"], panel["profile"]
        daily, summary = panel["daily"], panel["summary"]
        if (key in panels or not daily or len(set(r["day"] for r in daily)) != len(daily)
                or panel["groups"] <= 0 or panel["groups"] % len(daily)
                or set(summary) != set(POLICIES) or set(panel["recall"]) != set(POLICIES)
                or any(panel[k] != sum(r[k] for r in daily) for k in m.SUPPORT)):
            raise ValueError("Invalid scenario")
        counts = dict(group=panel["groups"], day=len(daily), trial=panel["groups"] // len(daily))
        for row in daily:
            n, y, total, pos = (row[k] for k in ("n", "positive", "full_n", "full_positive"))
            if not 0 < y < n or not 0 < pos-y < total-n or row["quota"] != total // m.PROFILES[p]:
                raise ValueError("Bad support or quota")
            for field, value in ((None, (n, total)), (task, (y, pos))):
                if support.setdefault((mode, field, row["day"]), value) != value:
                    raise ValueError("Inconsistent fleet")
        for name, row in summary.items():
            if not isclose(row["queries"], panel["quota"]/panel["full_n"], abs_tol=1e-9):
                raise ValueError("Mismatched service")
            for k in (*ACTUAL, *MATCHED):
                if not 0 <= row[k] <= (3000 if k.endswith("_seconds") else 1):
                    raise ValueError("Invalid endpoint")
            _recall_check(panel, name, counts)
        for k in ("delay_seconds", "bg_delay_seconds"):
            if len({summary[a][k] for a in ("legacy", "erm", "dro", "adaptive")}) != 1:
                raise ValueError("Different supervised stopping times")
        pairs = {(r["candidate"], r["control"]) for r in panel["comparisons"]}
        if len(pairs) != len(panel["comparisons"]) or pairs != set(m.PAIRS):
            raise ValueError("Invalid comparison list")
        for pair in panel["comparisons"]:
            _check_pair(panel, pair, counts)
        panels[key] = panel
    if (set(panels) != set(product(MODES.values(), TASKS.values(), PROFILES.values()))
            or len({(p["groups"], tuple(r["day"] for r in p["daily"])) for p in panels.values()}) != 1):
        raise ValueError("Incomplete experiment")
    return panels, report["draws"]


def _scores(panel, pair):
    actual, matched = [], []
    for name in dict.fromkeys((pair["candidate"], pair["control"], *POLICIES)):
        s = panel["summary"][name]
        record = {"策略": POLICIES[name]}
        for role, label in (("new", "未见"), ("background", "背景")):
            item = panel["recall"][name][role]
            record[label + "召回"] = _rate(item["pooled"])
            record[label + "最低日召回"] = _rate(item["minimum_day"])
            prefix = "bg_" if role == "background" else ""
            record[label + "误报"] = _rate(s["fixed_" + prefix + "fpr"])
            record[label + "延迟（秒）"] = _number(s[prefix + "delay_seconds"], 2)
        actual.append(record)
        matched.append({"策略": POLICIES[name], **{
            label: _number(s[k], 2) if k.endswith("_seconds") else _rate(s[k])
            for k, label in MATCHED.items()}})
    return actual, matched


def render_belief():
    st.markdown("#### 自适应校准能否守住实际召回率？主动查询能否减少误报和延迟？")
    try:
        panels, draws = _load()
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        st.warning("自适应校准报告缺失或数据不匹配，请检查 docs/belief/report.json。")
        return
    left, middle, right = st.columns(3)
    mode = MODES[left.selectbox("到达方式", list(MODES), key="belief_mode")]
    task = TASKS[middle.selectbox("预测任务", list(TASKS), key="belief_task")]
    profile = PROFILES[right.selectbox("共享预算", list(PROFILES), key="belief_profile")]
    panel = panels[mode, task, profile]
    pairs = {f"{POLICIES[p['candidate']]} − {POLICIES[p['control']]}": p for p in panel["comparisons"]}
    default = list(pairs).index(f"{POLICIES['rl']} − {POLICIES['adaptive']}")
    pair = pairs[st.selectbox("候选策略减去对照策略", list(pairs), index=default, key="belief_pair")]
    days = len(panel["daily"])
    st.caption(f"共 {days} 个 UTC 日期，{panel['n']:,} 个未见身份，{panel['full_n'] - panel['n']:,} 个背景船次。"
               f"每策略每轮实付查询 {panel['quota']:,} 次，失败计费。全天与集中到达分别评估，样本可能重叠。"
               "低速和报告稀疏是 AIS 代理标签。")
    st.markdown(f"#### {POLICIES[pair['candidate']]}的实际报警结果")
    recalls = panel["recall"][pair["candidate"]]
    cols = st.columns(4)
    for col, role, title in zip(cols[:2], ("new", "background"), ("未见召回率", "背景召回率"), strict=True):
        v = recalls[role]
        col.metric(title, _rate(v["pooled"]))
        col.caption(f"最低日 {_rate(v['minimum_day'])} · 达标 {v['days_ok']} / {days} 日")
    intervals = list(_intervals(pair, ACTUAL))
    for col, item in zip(cols[2:], intervals[:2], strict=True):
        col.metric(item["指标"].replace("（", "差（"), item["差值"])
        col.caption(f"95% 区间 [{item['95% 下界']}, {item['95% 上界']}]")
    st.caption("前两项给出候选的实际召回。后两项为候选减对照，负值表示下降。"
               "排序、经验风险、分布鲁棒和自适应监督调度共享服务路径。"
               "自适应监督调度、单步信息增益和两种 RL 共用自适应分类规则。"
               "两个 RL 调度器的区别在于决策时能否使用预期信息增益。")
    actual, matched = _scores(panel, pair)
    st.dataframe(actual, hide_index=True, width="stretch")
    st.markdown("#### 逐项检查稳定性")
    st.caption(f"按完整 UTC 日配对重采样 {draws:,} 次。稳定达标要求汇总结果、95% 区间的保守端点、"
               "每个日期与每个种子和故障组合都通过。实际背景保护要求漏报、误报和延迟均不增加。"
               "等召回附加判据要求未见误报下降，背景漏报与误报均不升。")
    st.dataframe([{"判据": label, "配对组": f"{pair['group_wins'][k]} / {panel['groups']}",
                   "日期": f"{pair['day_wins'][k]} / {days}",
                   "种子与故障组合": f"{pair['trial_wins'][k]} / {panel['groups'] // days}",
                   "稳定通过": "是" if pair["stable_" + k] else "否"} for k, label in CHECKS.items()],
                 hide_index=True, width="stretch")
    with st.expander("实际报警差值与区间"):
        st.dataframe(intervals, hide_index=True, width="stretch")
    with st.expander("未见召回率配平到 90% 的离线诊断"):
        st.caption("回放结束后使用标签做 ROC 插值，背景组沿用同一边界与同分比例。该指标仅用于比较排序能力。")
        st.dataframe(matched, hide_index=True, width="stretch")
        st.dataframe(list(_intervals(pair, MATCHED)), hide_index=True, width="stretch")
    with st.expander("逐日核对样本与查询"):
        st.dataframe([{"日期（UTC）": d["day"], "未见船次": d["n"], "未见正例": d["positive"],
                       "背景船次": d["full_n"]-d["n"], "背景正例": d["full_positive"]-d["positive"],
                       "实付查询": d["quota"]} for d in panel["daily"]], hide_index=True, width="stretch")
