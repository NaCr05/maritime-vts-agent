"""Compare utility-based query schedules at two fixed population limits."""
from itertools import product
import json
from math import isclose
from pathlib import Path

import streamlit as st

from src.agent_rl.utility import metrics as m
from ui.belief_page import ACTUAL, CHECKS, MODES, _check_pair, _recall_check
from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS
from ui.scheduling_page import MATCHED, _intervals
from ui.traffic_page import _number

REPORT = Path(__file__).resolve().parents[1] / "docs" / "utility" / "report.json"
POLICIES = {
    "erm": "经验风险监督调度", "adaptive": "自适应监督调度", "prior_rl": "上轮信念 RL",
    "gru": "GRU 双约束", "plain": "无区域 Transformer 双约束",
    "dual": "区域 Transformer 双约束监督调度", "voi": "单步决策收益", "rl": "决策收益 RL",
}
POPULATIONS = {"new": "未见", "background": "背景"}


def _check_limits(panel, arm, counts):
    _recall_check(panel, arm, counts)
    recall, fpr = panel["recall"][arm], panel["fpr"][arm]
    for group, k in (("new", "fixed_fpr"), ("background", "fixed_bg_fpr")):
        item = fpr[group]
        low, high = item["ci95"]
        value = item["pooled"]
        if (not isclose(value, panel["summary"][arm][k], abs_tol=1e-10)
                or not 0 <= low <= high <= 1 or not 0 <= item["maximum_group"] <= 1):
            raise ValueError("Invalid measured false positive rate")
        for axis, total in counts.items():
            worst, passed = item["maximum_" + axis], item[axis + "s_ok"]
            if (not value - m.EPS <= worst <= item["maximum_group"] + m.EPS
                    or not 0 <= passed <= total or (worst <= m.FPR_CAP + m.EPS) != (passed == total)):
                raise ValueError("Invalid false positive counts")
        stable = max(value, high, item["maximum_day"], item["maximum_trial"]) <= m.FPR_CAP + m.EPS
        if item["stable"] is not stable:
            raise ValueError("Incorrect false positive verdict")
    pooled = all(recall[g]["pooled"] >= m.TARGET - m.EPS and
                 fpr[g]["pooled"] <= m.FPR_CAP + m.EPS for g in POPULATIONS)
    stable = all(recall[g]["stable"] and fpr[g]["stable"] for g in POPULATIONS)
    if panel["constraints"][arm] != dict(pooled=pooled, stable=stable):
        raise ValueError("Incorrect dual-constraint verdict")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if (report["target"] != m.TARGET or report["fpr_cap"] != m.FPR_CAP
            or not isinstance(report["draws"], int) or report["draws"] < 1):
        raise ValueError("Invalid operating protocol")
    panels, axes, support = {}, {}, {}
    for panel in report["panels"]:
        key = z, t, p = panel["mode"], panel["task"], panel["profile"]
        daily, groups = panel["daily"], panel["groups"]
        dates = tuple(row["day"] for row in daily)
        if (key in panels or not daily or len(set(dates)) != len(dates)
                or groups <= 0 or groups % len(dates)
                or axes.setdefault(z, (groups, dates)) != (groups, dates)
                or any(set(panel[k]) != set(POLICIES) for k in ("summary", "recall", "fpr", "constraints"))
                or any(panel[k] != sum(r[k] for r in daily) for k in m.SUPPORT)):
            raise ValueError("Inconsistent panel")
        panels[key] = panel
    if set(panels) != set(product(m.MODES, m.TASKS, m.PROFILES)):
        raise ValueError("Missing or unexpected panel")
    # If the stress replay uses two-day blocks, service is still rounded per UTC day.
    for (z, t, p), panel in panels.items():
        dates = len(panel["daily"])
        block = len(axes["day"][1]) // dates
        if (block not in (1, 2) or dates*block != len(axes["day"][1])
                or panel["groups"] // dates != axes["day"][0] // len(axes["day"][1])):
            raise ValueError("Unexpected grouping")
        counts = dict(day=dates, group=panel["groups"], trial=panel["groups"] // dates)
        for r in panel["daily"]:
            n, y, total, pos = (r[k] for k in ("n", "positive", "full_n", "full_positive"))
            if (not 0 < y < n or not 0 < pos-y < total-n
                    or not 0 <= total // m.PROFILES[p] - r["quota"] < block):
                raise ValueError("Bad population or service")
            for field, value in ((None, (n, total)), (t, (y, pos)), (("quota", p), r["quota"])):
                if support.setdefault((z, r["day"], field), value) != value:
                    raise ValueError("Inconsistent traffic")
        summary = panel["summary"]
        for arm, row in summary.items():
            if not isclose(row["queries"], panel["quota"]/panel["full_n"], abs_tol=1e-9):
                raise ValueError("Unequal spend")
            for k in (*ACTUAL, *MATCHED):
                if not 0 <= row[k] <= (3000 if k.endswith("_seconds") else 1):
                    raise ValueError("Invalid endpoint")
            _check_limits(panel, arm, counts)
        for key in ("delay_seconds", "bg_delay_seconds"):
            if len({summary[a][key] for a in m.SUPERVISED}) != 1:
                raise ValueError("Different supervised stopping times")
        pairs = {(r["candidate"], r["control"]) for r in panel["comparisons"]}
        if len(pairs) != len(panel["comparisons"]) or pairs != set(m.PAIRS):
            raise ValueError("Missing or duplicate comparison")
        for pair in panel["comparisons"]:
            _check_pair(panel, pair, counts)
            constrained = pair["stable_actual"] and panel["constraints"][pair["candidate"]]["stable"]
            if pair["stable_constrained"] is not constrained:
                raise ValueError("Inconsistent constrained comparison")
    return panels, report["draws"]


def _calibration(task, profile):
    data = json.loads(REPORT.with_name("calibration.json").read_text(encoding="utf-8"))
    sig = data["signature"]
    if sig["cap"] != m.FPR_CAP or sig["target"] != m.TARGET:
        raise ValueError("Different calibration limits")
    rows = []
    for arm in ("gru", "plain", "dual"):
        rule = data["rules"][task + "-" + profile][arm]
        threshold = rule["threshold"]
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid calibration threshold")
        result = {"分类器": POLICIES[arm], "阈值": f"{threshold:.6f}"}
        feasible = True
        for role, label in POPULATIONS.items():
            stats = rule["support"][role]
            recall, fpr = 1 - stats["fnr"], stats["fpr"]
            if not (0 <= recall <= 1 and 0 <= fpr <= 1):
                raise ValueError("Invalid calibration rates")
            result[label + "召回"] = _rate(recall)
            result[label + "误报"] = _rate(fpr)
            feasible &= recall >= m.TARGET - m.EPS and fpr <= m.FPR_CAP + m.EPS
        if rule["feasible"] is not feasible:
            raise ValueError("Inconsistent calibration verdict")
        rows.append({**result, "校准可行": "是" if feasible else "否"})
    return rows


def _scores(panel, pair):
    actual, matched = [], []
    for arm in dict.fromkeys((pair["candidate"], pair["control"], *POLICIES)):
        row = panel["summary"][arm]
        record = {"策略": POLICIES[arm]}
        for role, label in POPULATIONS.items():
            record[label + "召回"] = _rate(panel["recall"][arm][role]["pooled"])
            record[label + "误报"] = _rate(panel["fpr"][arm][role]["pooled"])
            n, positives = panel["n"], panel["positive"]
            if role == "background":
                n, positives = panel["full_n"]-n, panel["full_positive"]-positives
            tp = positives * panel["recall"][arm][role]["pooled"]
            fp = (n-positives) * panel["fpr"][arm][role]["pooled"]
            record[label + "报警占比"] = _rate((tp + fp) / n)
            delay = "bg_delay_seconds" if role == "background" else "delay_seconds"
            record[label + "延迟（秒）"] = _number(row[delay], 2)
        for key, label in (("pooled", "总体达标"), ("stable", "稳定达标")):
            record[label] = "是" if panel["constraints"][arm][key] else "否"
        actual.append(record)
        matched.append({"策略": POLICIES[arm], **{
            label: _number(row[k], 2) if k.endswith("_seconds") else _rate(row[k])
            for k, label in MATCHED.items()}})
    return actual, matched


def render_utility():
    st.markdown("#### 相同查询预算下，按决策收益分配查询能否减少误报和等待？")
    try:
        panels, draws = _load()
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        st.warning("双重约束报告缺失或数据不匹配，请检查 docs/utility/report.json。")
        return
    left, middle, right = st.columns(3)
    mode = MODES[left.selectbox("到达方式", list(MODES), key="utility_mode")]
    task = TASKS[middle.selectbox("预测任务", list(TASKS), key="utility_task")]
    profile = PROFILES[right.selectbox("共享预算", list(PROFILES), key="utility_profile")]
    panel = panels[mode, task, profile]
    pairs = {(p["candidate"], p["control"]): p for p in panel["comparisons"]}
    options = {f"{POLICIES[a]} − {POLICIES[b]}": (a, b) for a, b in m.PAIRS}
    chosen = st.selectbox("候选策略减去对照策略", list(options), key="utility_pair")
    pair = pairs[options[chosen]]
    candidate = pair["candidate"]
    days = len(panel["daily"])
    pooled = days < len(panels["day", task, profile]["daily"])
    unit = "双日组" if pooled else "日"
    st.caption(f"共 {days} 个{'双日组' if pooled else ' UTC 日期'}，{panel['n']:,} 个未见身份，"
               f"{panel['full_n']-panel['n']:,} 个背景船次。每策略每轮实付查询 {panel['quota']:,} 次，失败计费。"
               "两种到达场景可能重叠。低速与报告稀疏是 AIS 代理标签。")
    if pooled:
        st.caption("3 月 18 日集中到达的 17 艘首见船没有慢速正例，该组当天召回率无定义。"
                   "这里按相邻测试日组成四个双日组做补充分析，逐日独立计费，无法判断逐日稳定性。")
    st.markdown(f"#### {POLICIES[candidate]}的实际报警结果")
    st.caption("实验要求未见组和背景组各自达到召回率 ≥ 90%、误报率 ≤ 80%。"
               "报警占比以全部船次为分母，误报率以负例为分母。80% 是本次研究的实验上限，不代表实际值班的可接受水平。")
    cols = st.columns(4)
    for i, (role, label) in enumerate(POPULATIONS.items()):
        recall, fpr = panel["recall"][candidate][role], panel["fpr"][candidate][role]
        cols[2*i].metric(label + "召回率", _rate(recall["pooled"]))
        cols[2*i].caption(f"最低{unit}召回 {_rate(recall['minimum_day'])} · 达标 {recall['days_ok']} / {days}")
        cols[2*i+1].metric(label + "误报率", _rate(fpr["pooled"]))
        cols[2*i+1].caption(f"最高{unit}误报 {_rate(fpr['maximum_day'])} · 达标 {fpr['days_ok']} / {days}")
    actual, matched = _scores(panel, pair)
    st.dataframe(actual, hide_index=True, width="stretch")
    st.caption("总体达标检查两组汇总的召回率和误报率。稳定达标还要求每个日期单元、"
               "每种种子与故障组合和 95% 区间的保守端点均达标。"
               "区域 Transformer 监督调度、单步决策收益和决策收益 RL 共用同一分类器与阈值。")
    st.markdown("#### 调度改善与背景保护")
    verdict = "通过" if pair["stable_constrained"] else "未通过"
    st.markdown(f"**相对改善和双重约束同时稳定达标　{verdict}**")
    st.caption(f"按完整{unit}配对重采样 {draws:,} 次。差值按候选减对照计算，负值表示下降。"
               "实际背景保护要求漏报、误报和延迟均不增加。")
    st.dataframe(list(_intervals(pair, ACTUAL)), hide_index=True, width="stretch")
    checks = {**CHECKS, "actual": "实际相对改善（含召回底线）", "joint": "实际改善与等召回附加判据"}
    with st.expander("逐项核对配对组和稳定性"):
        st.dataframe([{"判据": label, "配对组": f"{pair['group_wins'][k]} / {panel['groups']}",
                       unit: f"{pair['day_wins'][k]} / {days}",
                       "种子与故障组合": f"{pair['trial_wins'][k]} / {panel['groups'] // days}",
                       "稳定通过": "是" if pair["stable_" + k] else "否"} for k, label in checks.items()],
                     hide_index=True, width="stretch")
    with st.expander("校准集上的双重约束可行性"):
        st.caption("四个校准日合并两种到达场景，共用监督路径。若没有可行阈值，保留加权违约最小的阈值并标记为否。"
                   "校准可行无法保证新日期也达标。")
        try:
            calibration = _calibration(task, profile)
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            st.warning("校准数据缺失或无效，请检查 docs/utility/calibration.json。")
        else:
            st.dataframe(calibration, hide_index=True, width="stretch")
    with st.expander("未见召回率配平至 90% 的离线诊断"):
        st.caption("回放结束后用标签插值 ROC，背景组沿用同一边界与同分比例。"
                   "这一步用于比较排序能力，实际报警仍使用冻结阈值。")
        st.dataframe(matched, hide_index=True, width="stretch")
        st.dataframe(list(_intervals(pair, MATCHED)), hide_index=True, width="stretch")
    with st.expander("样本与查询额度"):
        st.dataframe([{"日期（UTC）": d["day"], "未见船次": d["n"], "未见正例": d["positive"],
                       "背景船次": d["full_n"]-d["n"], "背景正例": d["full_positive"]-d["positive"],
                       "实付查询": d["quota"]} for d in panel["daily"]], hide_index=True, width="stretch")
