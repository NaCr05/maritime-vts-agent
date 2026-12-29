"""Inspect budget exchange decisions across fifteen matched AIS replays."""
import csv
from pathlib import Path

import streamlit as st

from src.agent_rl.exchange.metrics import FOCAL, REFERENCE
from ui.concurrent_page import PROFILES, TASKS, _number, _rate
from ui.credit_page import ERRORS, METRICS, _deltas
from ui.world_page import CAPS

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "exchange"
DAYS = ("2026-07-05", "2026-07-11", "2026-07-16", "2026-07-27",
        "2026-08-04", "2026-08-09", "2026-08-15", "2026-08-26",
        "2026-09-04", "2026-09-06", "2026-09-15", "2026-09-26",
        "2026-09-27", "2026-09-28", "2026-09-30")
POLICIES = {
    "risk_sl": "风险监督 · 先到先服务",
    "task_cvar": "任务收益 + CVaR + 漏报保护",
    "deadline": "截止时间感知 RL",
    REFERENCE: "上轮多船信用分配",
    "fixed_order": "固定顺序",
    "linear": "线性预测",
    "myopic": "仅看当前队列价值",
    "imitation": "监督模仿",
    FOCAL: "GRU 额度交换",
}


def _rows(name, day, task, profile):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result or (name == "paired" and row["policy"] != FOCAL):
                raise ValueError("Invalid exchange comparison")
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
    if ((int(focal["seeds"]), int(focal["tapes"]), runs) != (5, 3, 15)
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
    if not limited and (pair["joint_wins"] or int(pair["ties"]) != runs):
        raise ValueError("Invalid unlimited replay")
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


def render_exchange():
    st.markdown("#### 交换查询额度能否同时减少漏报和误报？")
    st.caption("用历史 AIS 记录回放多船排队场景。完整策略用 GRU 预测额度交换的后续影响。"
               "预算、故障和费用均由实验设定。")
    a, b, c, d = st.columns([2, 2, 3, 4])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="exchange_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="exchange_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="exchange_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[d.selectbox("对照策略", list(choices), index=list(choices.values()).index(REFERENCE),
                                   key="exchange_baseline")]
    try:
        table, focal, pair = _comparison(day, task, profile, baseline)
    except ERRORS:
        st.warning("该组结果缺失或不匹配，请检查 docs/exchange 下的汇总表和配对表。")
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
        st.caption(f"漏报率和 CVaR90 都以上轮多船信用分配策略为上限。漏报率达标 {focal['guard_runs']} / {runs} 轮，"
                   f"五项同时达标 {focal['safe_runs']} / {runs} 轮。"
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
        st.markdown(f"#### 相对所选对照，{passed} / {len(dates)} 天通过稳定性检验")
        st.caption("五项差值的 95% 区间下界中，漏报率和误报率须 > 0，平均损失、延迟和查询次数须 ≥ 0。"
                   "当天区间达标且 15 轮全部联合获胜才通过。")
        st.dataframe(dates, hide_index=True, width="stretch")
