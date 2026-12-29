"""Read matched task-return and CVaR results without running the simulator."""
import csv
from pathlib import Path

import streamlit as st

from ui.concurrent_page import PROFILES, TASKS, _number, _rate
from ui.world_page import CAPS


REPORTS = Path(__file__).resolve().parents[1] / "docs" / "cvar"
DAYS = ("2026-04-22", "2026-05-04", "2026-05-23", "2026-06-09", "2026-06-27")
FOCAL = "task_cvar"
POLICIES = {
    "risk_sl": "风险监督 · 先到先服务",
    "priority_sl": "风险监督 · 风险优先",
    "residual": "跨船残差 RL",
    "world_crl": "上轮世界模型 + 约束 RL",
    "mean_rl": "仅去掉 CVaR 约束",
    "no_guard": "仅去掉显式漏报保护",
    "myopic": "同一收益预测 · 只分配当前额度",
    "load_only": "仅预测负荷 · 不做任务收益校正",
    FOCAL: "任务收益世界模型 + CVaR + 漏报保护",
}
# Pair fields use delay as the interval prefix and delay_minutes as the delta.
METRICS = (("loss", "loss", "平均损失差", 1, 4),
           ("fnr", "fnr", "漏报率差（百分点）", 100, 2),
           ("delay", "delay_minutes", "延迟差（分钟）", 1, 2))
ERRORS = (OSError, csv.Error, ValueError, TypeError, KeyError)


def _rows(name, day, task, profile):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result or (name == "paired" and row["policy"] != FOCAL):
                raise ValueError("Invalid task-return comparison")
            result[key] = row
    return result


def _entry(name, row, runs, limited):
    cost, queries = _number(row["query_cost"]), _number(row["queries"])
    if abs(cost - 0.03 * queries) > 2e-6 or _number(row["cvar"]) < _number(row["loss"]):
        raise ValueError("Inconsistent query cost or tail loss")
    entry = {"策略": POLICIES[name], "平均损失": f"{_number(row['loss']):.4f}",
             "漏报率": _rate(row["fnr"]), "延迟（分钟）": f"{_number(row['delay_minutes']):.2f}",
             "CVaR": f"{_number(row['cvar']):.4f}", "误报率": _rate(row["fpr"]),
             "每船查询": f"{queries:.3f}", "每船查询成本": f"{cost:.5f}"}
    if limited:
        for key in ("feasible", "guard", "safe"):
            if row[key] not in ("0", "1") or not 0 <= int(row[key + "_runs"]) <= runs:
                raise ValueError("Invalid constraint counts")
        if any(int(row["safe" + suffix]) > min(int(row["feasible" + suffix]), int(row["guard" + suffix]))
               for suffix in ("", "_runs")):
            raise ValueError("Impossible joint constraints")
        entry.update({"三项达标轮数": int(row["feasible_runs"]), "漏报保护轮数": int(row["guard_runs"]),
                      "五项达标轮数": int(row["safe_runs"]), "五项均值达标": "是" if row["safe"] == "1" else "否"})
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
    for key in ("loss", "fnr", "delay_minutes", "cvar"):
        delta = _number(panel[baseline][key]) - _number(focal[key])
        if abs(delta - _number(pair["delta_" + key])) > 2e-6:
            raise ValueError("Inconsistent delta")
    for key, *_ in METRICS:
        if (_number(pair[key + "_lo"]) > _number(pair[key + "_hi"])
                or not 0 <= int(pair[key + "_wins"]) <= runs):
            raise ValueError("Inconsistent paired results")
    limited = profile != "open"
    if limited:
        wins = [int(pair[key + "_wins"]) for key, *_ in METRICS]
        if (not 0 <= int(pair["joint_wins"]) <= min(*wins, int(focal["safe_runs"]))
                or any(_number(focal[k]) < 0 for k in CAPS)):
            raise ValueError("Invalid joint wins or operating limits")
    table = []
    for name in dict.fromkeys([FOCAL, baseline, *POLICIES]):
        row = panel[name]
        if any(row[k] != focal[k] for k in ("cases", "zones", "positives", "seeds", "tapes", *CAPS)):
            raise ValueError("Unmatched operating conditions")
        table.append(_entry(name, row, runs, limited))
    return table, focal, pair


def _across_days(task, profile, baseline):
    rows = []
    for day in DAYS:
        _, focal, pair = _comparison(day, task, profile, baseline)
        positive = all(_number(pair[key + "_lo"]) > 0 for key, *_ in METRICS)
        passed = positive and int(pair["joint_wins"]) == int(pair["runs"]) == 15
        deltas = {label: f"{scale * _number(pair['delta_' + field]):+.{digits}f}"
                  for _, field, label, scale, digits in METRICS}
        rows.append({"日期（UTC）": day, **deltas, "五项达标": f"{focal['safe_runs']} / {pair['runs']}",
                     "联合获胜": f"{pair['joint_wins']} / {pair['runs']}",
                     "三项下界均为正": "是" if positive else "否", "通过": "是" if passed else "否"})
    return rows


def render_cvar():
    st.markdown("#### 预测授权的任务收益，能否同时减少漏报和等待？")
    st.caption("按历史 AIS 时间回放。查询额度、故障和损失均由实验设定。"
               "CVaR 取每轮损失最高的 10% 船舶的平均损失，再对各轮求平均，越低越好。")
    a, b, c, d = st.columns([2, 2, 3, 4])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="cvar_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="cvar_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="cvar_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[d.selectbox("对照策略", list(choices), index=list(choices.values()).index("world_crl"),
                                   key="cvar_baseline")]
    try:
        table, focal, pair = _comparison(day, task, profile, baseline)
    except ERRORS:
        st.warning("该组结果缺失或不匹配，请检查 docs/cvar 下的汇总表和配对表。")
        return
    st.markdown(f"**{POLICIES[FOCAL]}** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['zones']} 个格网共 {focal['cases']} 艘船，正例 {focal['positives']} 艘。"
               f"{focal['seeds']} 个训练种子 × {focal['tapes']} 条故障序列。"
               "差值均为对照减去本策略，正值表示本策略更低。95% 区间按日内格网配对重采样。")
    cols = st.columns(4)
    for col, (key, field, label, scale, digits) in zip(cols, METRICS):
        col.metric(label, f"{scale * float(pair['delta_' + field]):+.{digits}f}")
        lo, hi = (scale * float(pair[key + suffix]) for suffix in ("_lo", "_hi"))
        col.caption(f"95% 区间 [{lo:+.{digits}f}, {hi:+.{digits}f}] · {pair[key + '_wins']} 轮更低")
    cols[3].metric("CVaR 差", f"{float(pair['delta_cvar']):+.4f}")
    cols[3].caption(f"本策略尾部损失 {table[0]['CVaR']}")
    if profile == "open":
        st.info("不限额仅检查保护逻辑，不评估约束和稳定性。")
    else:
        runs = pair["runs"]
        status = "达标" if focal["safe"] == "1" else "未达标"
        reference = next(row for row in table if row["策略"] == POLICIES["residual"])
        st.markdown(f"#### 五项均值{status} · 联合获胜 {pair['joint_wins']} / {runs} 轮")
        st.caption(f"误报率 ≤ {float(focal['fpr_cap']):.2%}，平均延迟 ≤ {float(focal['delay_cap']):.2f} 分钟，"
                   f"每船平均查询 ≤ {float(focal['query_cap']):.3f} 次。三项同时达标 {focal['feasible_runs']} / {runs} 轮。")
        st.caption(f"漏报保护始终以跨船残差 RL 为参照。漏报率不高于参照的有 {focal['guard_runs']} / {runs} 轮。"
                   f"五项达标还要求 CVaR 不高于参照。当天参照的漏报率为 {reference['漏报率']}，CVaR 为 {reference['CVaR']}。")
        st.caption(f"本策略同一轮满足五项要求共 {focal['safe_runs']} / {runs} 轮。"
                   "其中平均损失、漏报率和平均延迟同时低于所选对照才算联合获胜。")
    st.markdown("#### 全部策略")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("每船平均查询成本等于每船平均查询次数乘以 0.03。")
    if profile != "open":
        try:
            dates = _across_days(task, profile, baseline)
        except ERRORS:
            st.warning("跨日记录不全，无法核对稳定性。")
            return
        passed = sum(r["通过"] == "是" for r in dates)
        st.markdown(f"#### 同任务、同额度下，{passed} / {len(dates)} 天通过稳定性检验")
        st.caption("每一天都单独检验。三项差值的 95% 区间下界都大于零且 15 轮全部联合获胜才通过。"
                   "此处仅展示所选任务、额度与对照。")
        st.dataframe(dates, hide_index=True, width="stretch")
