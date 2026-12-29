"""Inspect matched AIS replays for resource prediction and cross-vessel credit."""
import csv
from pathlib import Path

import streamlit as st

from src.agent_rl.credit.metrics import FOCAL, REFERENCE
from ui.concurrent_page import PROFILES, TASKS, _number, _rate
from ui.world_page import CAPS

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "credit"
DAYS = ("2026-05-19", "2026-05-30", "2026-06-08", "2026-06-16", "2026-06-28")
POLICIES = {
    "risk_sl": "风险监督 · 先到先服务",
    "residual": "跨船残差 RL",
    "task_cvar": "任务收益 + CVaR + 漏报保护",
    REFERENCE: "上轮截止时间感知 RL",
    "one_stage": "上轮单阶段查询收益预测",
    "no_resource": "预测时去掉资源状态",
    "local_credit": "仅计算本船收益",
    "myopic": "仅看当前收益",
    FOCAL: "资源预测 + 多船信用分配",
}
# Each tuple gives the interval prefix, difference field, label, scale and precision.
METRICS = (("loss", "loss", "平均损失差", 1, 4),
           ("fnr", "fnr", "漏报率差（百分点）", 100, 2),
           ("fpr", "fpr", "误报率差（百分点）", 100, 2),
           ("delay", "delay_minutes", "延迟差（分钟）", 1, 2),
           ("query", "queries", "每船查询差（次）", 1, 3))
ERRORS = (OSError, csv.Error, KeyError, TypeError, ValueError)


def _rows(name, day, task, profile):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result or (name == "paired" and row["policy"] != FOCAL):
                raise ValueError("Invalid credit comparison")
            result[key] = row
    return result


def _entry(name, row, runs, limited):
    cost, queries = _number(row["query_cost"]), _number(row["queries"])
    loss, tail = _number(row["loss"]), _number(row["cvar"])
    if queries < 0 or abs(cost - .03 * queries) > 2e-6 or not 0 <= loss <= tail:
        raise ValueError("Invalid query cost or tail loss")
    entry = {"策略": POLICIES[name], "平均损失": f"{loss:.4f}",
             "漏报率": _rate(row["fnr"]), "误报率": _rate(row["fpr"]),
             "延迟（分钟）": f"{_number(row['delay_minutes']):.2f}",
             "每船查询": f"{queries:.3f}", "每船成本": f"{cost:.5f}",
             "CVaR90": f"{tail:.4f}"}
    if limited:
        for key in ("feasible", "guard", "safe"):
            if row[key] not in ("0", "1") or not 0 <= int(row[key + "_runs"]) <= runs:
                raise ValueError("Invalid constraint counts")
        for suffix in ("", "_runs"):
            if int(row["safe" + suffix]) > min(int(row["feasible" + suffix]), int(row["guard" + suffix])):
                raise ValueError("Impossible joint constraints")
        entry.update({"五项达标轮数": int(row["safe_runs"]), "五项均值达标": "是" if row["safe"] == "1" else "否"})
    return entry


def _comparison(day, task, profile, baseline):
    panel = _rows("summary", day, task, profile)
    pair = _rows("paired", day, task, profile)[baseline]
    focal = panel[FOCAL]
    runs = int(pair["runs"])
    if (runs <= 0 or runs != int(focal["seeds"]) * int(focal["tapes"])
            or not 0 < int(focal["zones"]) <= int(focal["cases"])
            or not 0 < int(focal["positives"]) < int(focal["cases"])
            or not 0 <= int(pair["ties"]) <= runs - int(pair["loss_wins"])):
        raise ValueError("Invalid comparison counts")
    for key, field, *_ in METRICS:
        delta = _number(panel[baseline][field]) - _number(focal[field])
        if (abs(delta - _number(pair["delta_" + field])) > 2e-6
                or _number(pair[key + "_lo"]) > _number(pair[key + "_hi"])
                or not 0 <= int(pair[key + "_wins"]) <= runs):
            raise ValueError("Inconsistent paired results")
    limited = profile != "open"
    if limited:
        # Loss, delay and calls may tie. Both error rates must strictly improve.
        upper = min(int(pair["loss_wins"]) + int(pair["ties"]), int(pair["fnr_wins"]),
                    int(pair["fpr_wins"]), int(focal["safe_runs"]))
        if not 0 <= int(pair["joint_wins"]) <= upper or any(_number(focal[k]) < 0 for k in CAPS):
            raise ValueError("Invalid joint wins or limits")
    table = []
    for name in dict.fromkeys((FOCAL, baseline, *POLICIES)):
        row = panel[name]
        if any(row[k] != focal[k] for k in ("cases", "zones", "positives", "seeds", "tapes", *CAPS)):
            raise ValueError("Unmatched operating conditions")
        if not limited and any(row[field] != focal[field] for _, field, *_ in METRICS):
            raise ValueError("Unmatched unlimited replay")
        table.append(_entry(name, row, runs, limited))
    return table, focal, pair


def _deltas(pair):
    return {label: f"{scale * _number(pair['delta_' + field]):+.{digits}f}"
            for _, field, label, scale, digits in METRICS}


def _across_days(task, profile, baseline):
    rows = []
    for day in DAYS:
        _, focal, pair = _comparison(day, task, profile, baseline)
        protected = min(_number(pair[k + "_lo"]) for k in ("loss", "delay", "query")) >= 0
        fewer_errors = min(_number(pair[k + "_lo"]) for k in ("fnr", "fpr")) > 0
        passed = protected and fewer_errors and int(pair["joint_wins"]) == int(pair["runs"]) == 15
        rows.append({"日期（UTC）": day, **_deltas(pair), "五项达标": f"{focal['safe_runs']} / {pair['runs']}",
                     "联合获胜": f"{pair['joint_wins']} / {pair['runs']}",
                     "区间达标": "是" if protected and fewer_errors else "否", "通过": "是" if passed else "否"})
    return rows


def render_credit():
    st.markdown("#### 共享预算下，能否同时减少漏报与误报？")
    st.caption("按历史 AIS 时间回放。完整策略预测资源受限时的查询收益，并计算本船决策对同一格网内其他船的影响。"
               "预算、故障和费用均由实验设定。")
    a, b, c, d = st.columns([2, 2, 3, 4])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="credit_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="credit_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="credit_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[d.selectbox("对照策略", list(choices), index=list(choices.values()).index(REFERENCE),
                                   key="credit_baseline")]
    try:
        table, focal, pair = _comparison(day, task, profile, baseline)
    except ERRORS:
        st.warning("该组结果缺失或不匹配，请检查 docs/credit 下的汇总表和配对表。")
        return
    st.markdown(f"**{POLICIES[FOCAL]}** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['zones']} 个格网共 {focal['cases']} 个窗口，正例 {focal['positives']} 个。"
               f"{focal['seeds']} 个训练种子 × {focal['tapes']} 条故障序列。"
               "差值为对照减完整策略，正值表示完整策略更低。95% 区间按日内格网配对重采样。")
    deltas = _deltas(pair)
    for col, (key, _, label, scale, digits) in zip(st.columns(len(METRICS)), METRICS):
        col.metric(label, deltas[label])
        lo, hi = (scale * float(pair[key + suffix]) for suffix in ("_lo", "_hi"))
        col.caption(f"95% 区间 [{lo:+.{digits}f}, {hi:+.{digits}f}] · {pair[key + '_wins']} 轮更低")
    if profile == "open":
        st.info("不限额时各策略统一使用风险监督策略，不评估五项约束或稳定性。")
    else:
        status = "达标" if focal["safe"] == "1" else "未达标"
        runs = pair["runs"]
        st.markdown(f"#### 五项均值{status} · 联合获胜 {pair['joint_wins']} / {runs} 轮")
        st.caption(f"误报率 ≤ {float(focal['fpr_cap']):.2%}，平均延迟 ≤ {float(focal['delay_cap']):.2f} 分钟，"
                   f"每船查询 ≤ {float(focal['query_cap']):.3f} 次。三项同时达标 {focal['feasible_runs']} / {runs} 轮。")
        st.caption(f"有 {focal['guard_runs']} / {runs} 轮漏报率不高于上轮截止时间感知 RL。"
                   f"再要求 CVaR90 也不高于该策略，五项同时达标 {focal['safe_runs']} / {runs} 轮。"
                   "联合获胜还要求相对所选对照，漏报率与误报率均严格降低，平均损失、延迟和查询次数均不增加。")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("每船查询成本为平均查询次数乘以 0.03。CVaR90 为每轮损失最高的 10% 窗口的平均损失，再对各轮求平均。")
    if profile != "open":
        try:
            dates = _across_days(task, profile, baseline)
        except ERRORS:
            st.warning("跨日记录不全，无法核对稳定性。")
            return
        passed = sum(r["通过"] == "是" for r in dates)
        st.markdown(f"#### 相同任务和额度下，{passed} / {len(dates)} 天通过稳定性检验")
        st.caption("五项差值的 95% 区间下界中，漏报率和误报率须 > 0，平均损失、延迟和查询次数须 ≥ 0。"
                   "当天区间达标且 15 轮全部联合获胜才通过。")
        st.dataframe(dates, hide_index=True, width="stretch")
