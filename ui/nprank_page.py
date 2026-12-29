"""Inspect prefix classification and paired counterfactual resource controls."""
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from src.agent_rl.nprank import metrics
from src.agent_rl.scheduling.train import SEEDS
from ui.listwise_page import _rate
from ui.preference_page import PROFILES, TASKS, _signed
from ui.scheduling_page import CHECKS, FIXED, MATCHED, _check_pair, _flag, _intervals
from ui.traffic_page import _number

REPORT = Path(__file__).resolve().parents[1] / "docs" / "nprank" / "report.json"
POLICIES = {
    "old": "原分类器 · 监督调度", "ce": "交叉熵 · 监督调度", "np": "排序分类 · 监督调度",
    "greedy": "排序分类 · 贪心查询", "query": "只换查询", "stop": "只换早停",
    "joint": "联合调度", "guard": "安全回退",
}
EFFECTS = {"query": "查询主效应", "stop": "早停主效应", "interaction": "交互效应"}


def _check_factorial(panel):
    if set(panel["factorial"]) != set(EFFECTS):
        raise ValueError("Missing action effect")
    for key in metrics.FIELDS:
        q, s, j, b = (panel["summary"][k][key] for k in ("query", "stop", "joint", "np"))
        expected = {"query": ((q - b) + (j - s)) / 2, "stop": ((s - b) + (j - q)) / 2,
                    "interaction": (j - s) - (q - b)}
        for kind, value in expected.items():
            effect = panel["factorial"][kind]
            lo, hi = effect["ci95"][key]
            if (not isclose(value, effect["delta"][key], abs_tol=1e-9)
                    or not isfinite(lo) or not isfinite(hi) or lo > hi
                    or (key == "queries" and (value or lo or hi))):
                raise ValueError("Invalid factorial effect")


def _load():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report["target"] != metrics.TARGET or report["draws"] < 1:
        raise ValueError("Invalid recall protocol")
    panels, population = {}, {}
    for p in report["panels"]:
        key = task, profile = p["task"], p["profile"]
        daily, summary = p["daily"], p["summary"]
        if (key in panels or profile not in metrics.PROFILES or set(summary) != set(POLICIES)
                or not daily or len(set(r["day"] for r in daily)) != len(daily)
                or p["groups"] <= 0 or p["groups"] % len(daily) or not 0 <= p["accepted"] <= len(SEEDS)
                or any(p[k] != sum(r[k] for r in daily) for k in metrics.SUPPORT)):
            raise ValueError("Invalid scenario")
        for r in daily:
            n, y, total, pos = (r[k] for k in ("n", "positive", "full_n", "full_positive"))
            if (not 0 < y < n or not 0 < pos - y < total - n
                    or r["quota"] != total // metrics.PROFILES[profile]):
                raise ValueError("Bad support or quota")
            for field, value in ((None, (n, total)), (task, (y, pos))):
                if population.setdefault((field, r["day"]), value) != value:
                    raise ValueError("Mismatched traffic")
        for row in summary.values():
            if not isclose(row["queries"], p["quota"] / p["full_n"], abs_tol=1e-9):
                raise ValueError("Different service budgets")
            for metric in (*MATCHED, *FIXED):
                if not 0 <= row[metric] <= (3000 if metric.endswith("_seconds") else 1):
                    raise ValueError("Invalid metric")
        for k in ("delay_seconds", "bg_delay_seconds"):
            if len({summary[arm][k] for arm in ("old", "ce", "np")}) != 1:
                raise ValueError("Classification controls used different stopping times")
        if ((p["accepted"] == 0 and summary["guard"] != summary["np"])
                or (p["accepted"] == len(SEEDS) and summary["guard"] != summary["joint"])):
            raise ValueError("Invalid fallback")
        pairs = {(c["candidate"], c["control"]) for c in p["comparisons"]}
        if pairs != set(metrics.PAIRS) or len(pairs) != len(p["comparisons"]):
            raise ValueError("Missing or duplicate comparison")
        for pair in p["comparisons"]:
            _check_pair(p, pair)
        _check_factorial(p)
        panels[key] = p
    if (set(panels) != set(product(TASKS.values(), PROFILES.values()))
            or len({tuple(r["day"] for r in p["daily"]) for p in panels.values()}) != 1):
        raise ValueError("Incomplete experiment")
    return panels, report["draws"]


def _scores(panel, pair):
    matched, fixed = [], []
    for arm in dict.fromkeys((pair["candidate"], pair["control"], *POLICIES)):
        row = panel["summary"][arm]
        matched.append({"策略": POLICIES[arm], **{
            label: _number(row[k], 2) if k.endswith("_seconds") else _rate(row[k])
            for k, label in MATCHED.items()}})
        fixed.append({"策略": POLICIES[arm], "未见召回率": _rate(1 - row["fixed_fnr"]),
                      **{label: _rate(row[k]) for k, label in FIXED.items()},
                      "全流每船查询": _number(row["queries"], 5)})
    return matched, fixed


def _effects(panel, fields=MATCHED):
    rows = []
    for key, label in fields.items():
        seconds = key.endswith("_seconds")
        args = (1, 2) if seconds else (100, 3)
        row = {"指标": label if seconds else label + "（百分点）"}
        for kind, name in EFFECTS.items():
            effect = panel["factorial"][kind]
            lo, hi = effect["ci95"][key]
            row[name] = (f"{_signed(effect['delta'][key], *args)} "
                         f"[{_signed(lo, *args)}, {_signed(hi, *args)}]")
        rows.append(row)
    return rows


def render_nprank():
    st.markdown("#### 等召回率下，查询分配和提前终止各自改变了什么？")
    try:
        panels, draws = _load()
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        st.warning("等召回反事实调度报告缺失或数据不匹配，请检查 docs/nprank/report.json。")
        return
    left, middle, right = st.columns([2, 2, 6])
    task = TASKS[left.selectbox("预测任务", list(TASKS), key="nprank_task")]
    profile = PROFILES[middle.selectbox("共享预算", list(PROFILES), key="nprank_profile")]
    panel = panels[task, profile]
    options = {f"{POLICIES[r['candidate']]} − {POLICIES[r['control']]}": r
               for r in panel["comparisons"]}
    default = list(options).index(f"{POLICIES['joint']} − {POLICIES['np']}")
    choice = right.selectbox("配对比较", list(options), index=default, key="nprank_pair")
    pair = options[choice]
    days = len(panel["daily"])
    st.caption(f"{days} 个日期的 UTC 01:00–03:00 时段，覆盖八个区域。"
               f"未见身份 {panel['n']:,} 个，背景船舶 {panel['full_n'] - panel['n']:,} 船次。"
               f"每种策略每轮查询 {panel['quota']:,} 次，失败照常收费。低速和报告稀疏是 AIS 代理任务。")
    st.caption("比较原分类器、交叉熵与排序分类时，三者沿用同一监督调度。"
               "比较四种动作组合时，均使用同一个冻结的排序分类器。")
    st.markdown("#### 未见召回率配平至 90%")
    st.caption("回放结束后在每个日期、种子、故障序列内做 ROC 插值。背景船沿用相同边界分数和同分权重。"
               "下列差值为前者减后者，负值表示降低。")
    intervals = list(_intervals(pair, MATCHED))
    for col, item in zip(st.columns(4), intervals[:4], strict=True):
        col.metric(item["指标"], item["差值"])
        col.caption(f"95% 区间 [{item['95% 下界']}, {item['95% 上界']}]")
    st.caption(f"按 UTC 日期配对重采样 {draws:,} 次。联合达标 {pair['joint_groups']} / {panel['groups']} 组。")
    st.dataframe([{"判据": label, "配对组": f"{pair['group_wins'][k]} / {panel['groups']}",
                   "日期": f"{pair['day_wins'][k]} / {days}",
                   "种子与故障组合": f"{pair['trial_wins'][k]} / {panel['groups'] // days}",
                   "稳定通过": "是" if pair[_flag(k)] else "否"} for k, label in CHECKS.items()],
                 hide_index=True, width="stretch")
    st.caption("背景保护要求两种口径下的背景漏报、误报和实际延迟均不增加。"
               "联合达标还要求等召回未见误报和延迟下降，固定阈值未见两率不升。"
               "稳定通过还要满足区间上界、逐日和每个种子与故障组合的判据。")
    accepted = panel["accepted"]
    st.info(f"安全策略在 {len(SEEDS)} 个训练种子中启用 {accepted} 个联合调度，其余 {len(SEEDS) - accepted} 个回退至排序分类的监督调度。"
            "回退持平不计为 RL 改善。")
    st.markdown("#### 动作消融与交互")
    st.caption("查询主效应取两种早停规则下更换查询动作的平均变化，早停主效应同理。"
               "交互效应等于联合调度减去两个单动作策略再加监督基线。方括号内为 95% 区间。")
    st.dataframe(_effects(panel), hide_index=True, width="stretch")
    st.markdown("#### 同一预算下的八种策略")
    matched, fixed = _scores(panel, pair)
    st.dataframe(matched, hide_index=True, width="stretch")
    st.markdown("#### 固定阈值的实际结果")
    st.caption("原分类器沿用上轮阈值。交叉熵与排序分类分别在相同开发日做 Neyman–Pearson 校准。"
               "每个场景取两组船舶的漏报约束所允许的较低阈值。测试时沿用冻结阈值，实际召回率可能偏离 90%。")
    st.dataframe(fixed, hide_index=True, width="stretch")
    with st.expander("固定阈值下的动作消融与交互"):
        st.dataframe(_effects(panel, FIXED), hide_index=True, width="stretch")
    with st.expander("查看两种口径下的全部配对差值"):
        st.markdown("**等召回率**")
        st.dataframe(intervals, hide_index=True, width="stretch")
        st.markdown("**固定阈值**")
        st.dataframe(list(_intervals(pair, FIXED)), hide_index=True, width="stretch")
    with st.expander("逐日核对船次与预算"):
        st.dataframe([{"日期（UTC）": r["day"], "未见船次": r["n"],
                       "背景船次": r["full_n"] - r["n"], "实付查询": r["quota"]}
                      for r in panel["daily"]], hide_index=True, width="stretch")
