"""Compare resource schedules under frozen classification and offline recall matching."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from src.agent_rl.scheduling import metrics
from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS, _signed
from ui.traffic_page import _number

REPORT = Path(__file__).resolve().parents[1] / "docs" / "scheduling" / "report.json"
POLICIES = {
    "greedy": "贪心查询",
    "supervised": "监督调度",
    "transfer": "上轮策略迁移",
    "mean": "平均收益调度",
    "myopic": "单步鲁棒调度",
    "robust": "长期鲁棒调度",
    "safe": "安全改进策略",
}
MATCHED = {
    "fpr": "未见误报率", "delay_seconds": "未见延迟（秒）",
    "bg_fnr": "背景漏报率", "bg_fpr": "背景误报率", "bg_delay_seconds": "背景延迟（秒）",
}
FIXED = {
    "fixed_fnr": "未见漏报率", "fixed_fpr": "未见误报率",
    "fixed_bg_fnr": "背景漏报率", "fixed_bg_fpr": "背景误报率",
}
CHECKS = {"fpr": "未见误报下降", "delay": "未见延迟下降", "background": "背景保护",
          "fixed": "固定阈值下未见两率不升", "joint": "联合达标"}


def _flag(key):
    return "stable" if key == "joint" else "stable_" + key


def _check_pair(panel, pair):
    a, b = pair["candidate"], pair["control"]
    if a == b or not 0 <= pair["joint_groups"] <= panel["groups"]:
        raise ValueError("Invalid policy comparison")
    candidate, control = panel["summary"][a], panel["summary"][b]
    for key in (*MATCHED, *FIXED, "queries"):
        value = pair["delta"][key]
        lo, hi = pair["ci95"][key]
        if (not isclose(value, candidate[key] - control[key], abs_tol=1e-9)
                or not isfinite(lo) or not isfinite(hi) or lo > hi):
            raise ValueError("Invalid paired estimate")
        if key == "queries" and (value or lo or hi):
            raise ValueError("Unequal service")
    days = len(panel["daily"])
    passed = metrics.passes(pair["delta"])
    upper = metrics.passes({k: v[1] for k, v in pair["ci95"].items()})
    for field, total in (("group_wins", panel["groups"]), ("day_wins", days),
                         ("trial_wins", panel["groups"] // days)):
        wins = pair[field]
        if not all(0 <= wins["joint"] <= wins[k] <= total for k in CHECKS):
            raise ValueError("Invalid win counts")
        if field != "group_wins":
            for key in CHECKS:
                passed[key] &= wins[key] == total
    if (pair["group_wins"]["joint"] != pair["joint_groups"] or any(
            pair[_flag(k)] is not (passed[k] and upper[k]) for k in CHECKS)):
        raise ValueError("Incorrect stability verdict")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["target"] != .90 or report["draws"] < 1:
        raise ValueError("Invalid recall protocol")
    panels, support = {}, {}
    for p in report["panels"]:
        key = p["task"], p["profile"]
        n, total, pos, all_pos = (p[k] for k in ("n", "full_n", "positive", "full_positive"))
        if (key in panels or not 0 < pos < n or not 0 < all_pos - pos < total - n
                or p["groups"] < 1 or not 0 <= p["accepted"] <= 5
                or not p["daily"] or p["groups"] % len(p["daily"])
                or len(set(r["day"] for r in p["daily"])) != len(p["daily"])
                or any(p[k] != sum(r[k] for r in p["daily"])
                       for k in ("n", "positive", "full_n", "full_positive", "quota"))
                or set(p["summary"]) != set(POLICIES)):
            raise ValueError("Invalid panel")
        for field, value in (("population", (n, total, p["groups"])),
                             (p["task"], (pos, all_pos)), (p["profile"], p["quota"])):
            if support.setdefault(field, value) != value:
                raise ValueError("Inconsistent fleet or query quota")
        for row in p["summary"].values():
            if not isclose(row["queries"], p["quota"] / total, abs_tol=1e-9):
                raise ValueError("Service differs from the quota")
            for metric in (*MATCHED, *FIXED):
                limit = 3000 if metric.endswith("_seconds") else 1
                if not 0 <= row[metric] <= limit:
                    raise ValueError("Invalid rate or elapsed time")
        pairs = {(r["candidate"], r["control"]) for r in p["comparisons"]}
        if len(pairs) != len(p["comparisons"]) or pairs != set(metrics.PAIRS):
            raise ValueError("Incomplete or duplicated comparisons")
        if p["accepted"] == 0 and p["summary"]["safe"] != p["summary"]["supervised"]:
            raise ValueError("Unexpected gain under complete fallback")
        for pair in p["comparisons"]:
            _check_pair(p, pair)
        panels[key] = p
    if set(panels) != set(product(TASKS.values(), PROFILES.values())):
        raise ValueError("Missing scenario")
    return panels, report["draws"]


def _scores(panel, pair):
    matched, deployed = [], []
    for name in dict.fromkeys((pair["candidate"], pair["control"], *POLICIES)):
        s = panel["summary"][name]
        row = {"策略": POLICIES[name]}
        for key, label in MATCHED.items():
            row[label] = _number(s[key], 2) if key.endswith("_seconds") else _rate(s[key])
        matched.append(row)
        deployed.append({"策略": POLICIES[name], "未见召回率": _rate(1 - s["fixed_fnr"]),
                         **{label: _rate(s[k]) for k, label in FIXED.items()},
                         "全流每船查询": _number(s["queries"], 5)})
    return matched, deployed


def _intervals(pair, fields):
    for key, label in fields.items():
        seconds = key.endswith("_seconds")
        args = (1, 2) if seconds else (100, 3)
        lo, hi = pair["ci95"][key]
        yield {"指标": label if seconds else label + "（百分点）",
               "差值": _signed(pair["delta"][key], *args),
               "95% 下界": _signed(lo, *args), "95% 上界": _signed(hi, *args)}


def render_scheduling():
    st.markdown("#### 固定监督分类器后，哪些调度策略能减少误报和等待？")
    try:
        panels, draws = _load()
    except (OSError, KeyError, ValueError, TypeError, OverflowError):
        st.warning("固定召回调度报告缺失或数据不匹配，请检查 docs/scheduling/report.json。")
        return
    left, middle, right = st.columns([2, 2, 5])
    task = TASKS[left.selectbox("预测任务", list(TASKS), key="schedule_task")]
    profile = PROFILES[middle.selectbox("共享预算", list(PROFILES), key="schedule_profile")]
    panel = panels[task, profile]
    options = {f"{POLICIES[r['candidate']]} − {POLICIES[r['control']]}": r
               for r in panel["comparisons"]}
    default = list(options).index(f"{POLICIES['safe']} − {POLICIES['supervised']}")
    choice = right.selectbox("策略差值", list(options), index=default, key="schedule_pair")
    pair = options[choice]
    st.caption(f"未见身份 {panel['n']:,} 个，背景船舶 {panel['full_n'] - panel['n']:,} 船次。"
               f"每策略每轮实付查询 {panel['quota']:,} 次，包含失败尝试。"
               "RL 只负责分配查询和等待名额。低速及报告稀疏标签不能代表真实事故。")
    st.markdown("#### 未见召回率统一为 90% 时的离线比较")
    st.caption("每个日期、训练种子和故障序列在回放结束后单独做 ROC 插值。"
               "背景船舶沿用同一阈值和边界分数的入选比例。延迟使用原回放的实际决策时间。"
               "下方固定阈值表给出实际召回率。")
    intervals = list(_intervals(pair, MATCHED))
    for col, item in zip(st.columns(4), intervals[:4], strict=True):
        col.metric(item["指标"], item["差值"])
        col.caption(f"95% 区间 [{item['95% 下界']}, {item['95% 上界']}]")
    st.caption(f"前一策略减去后一策略，负值表示降低。整日配对重采样 {draws:,} 次。"
               f"联合达标 {pair['joint_groups']} / {panel['groups']} 组。")
    days = len(panel["daily"])
    st.dataframe([{"判据": label, "配对组": f"{pair['group_wins'][k]} / {panel['groups']}",
                   "日期": f"{pair['day_wins'][k]} / {days}",
                   "种子与故障组合": f"{pair['trial_wins'][k]} / {panel['groups'] // days}",
                   "稳定通过": "是" if pair[_flag(k)] else "否"} for k, label in CHECKS.items()],
                 hide_index=True, width="stretch")
    st.caption("背景保护要求两种口径下漏报、误报和实际延迟均不增加。联合达标还要求未见误报和延迟下降，"
               "固定阈值下未见漏报和误报均不升。稳定通过要求汇总、区间上界、每个日期和每个种子与故障组合均达标。")
    accepted = panel["accepted"]
    st.info(f"安全改进策略在 5 个训练种子中启用 {accepted} 个，其余 {5 - accepted} 个回退至监督调度。"
            "回退与监督策略持平，不能计为 RL 提升。")
    matched, deployed = _scores(panel, pair)
    st.dataframe(matched, hide_index=True, width="stretch")
    st.markdown("#### 实际决策使用固定阈值")
    st.caption("每种任务和预算在三月的两个验证日校准一次阈值。所有策略共用该阈值，"
               "不根据盲测标签调整。实际召回率可高于或低于 90%。")
    st.dataframe(deployed, hide_index=True, width="stretch")
    with st.expander("查看两种评估口径的配对差值与区间"):
        st.markdown("**固定召回率**")
        st.dataframe(intervals, hide_index=True, width="stretch")
        st.markdown("**固定阈值**")
        st.dataframe(list(_intervals(pair, FIXED)), hide_index=True, width="stretch")
    with st.expander("逐日核对船次和预算"):
        st.dataframe([{"日期（UTC）": r["day"], "未见船次": r["n"],
                       "背景船次": r["full_n"] - r["n"], "实付查询": r["quota"]}
                      for r in panel["daily"]], hide_index=True, width="stretch")
