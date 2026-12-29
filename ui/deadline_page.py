"""Inspect frozen deadline policies and matched query savings without retraining."""
import csv
from pathlib import Path

import streamlit as st

from ui.concurrent_page import PROFILES, TASKS, _number, _rate
from ui.world_page import CAPS

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "deadline"
DAYS = ("2026-05-16", "2026-05-27", "2026-06-05", "2026-06-14", "2026-06-25")
FOCAL = "deadline"
POLICIES = {
    "risk_sl": "风险监督 · 先到先服务",
    "residual": "跨船残差 RL",
    "world_crl": "负荷世界模型 + 约束 RL",
    "task_cvar": "任务收益 + CVaR + 漏报保护",
    "flat_time": "等总额的固定等待惩罚",
    "unmetered": "去掉实时查询和等待预算",
    "one_stage": "单阶段查询收益预测",
    "myopic": "仅按当前收益分配",
    FOCAL: "截止时间感知 RL + 双预算 + 两阶段预测",
}
# Each tuple gives the interval prefix, difference field, label, scale and precision.
METRICS = (("loss", "loss", "平均损失差", 1, 4),
           ("fnr", "fnr", "漏报率差（百分点）", 100, 2),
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
                raise ValueError("Invalid deadline comparison")
            result[key] = row
    return result


def _entry(name, row, runs, limited):
    cost, queries = _number(row["query_cost"]), _number(row["queries"])
    if abs(cost - .03 * queries) > 2e-6 or _number(row["cvar"]) < _number(row["loss"]):
        raise ValueError("Invalid query cost or tail loss")
    entry = {"策略": POLICIES[name], "平均损失": f"{_number(row['loss']):.4f}",
             "漏报率": _rate(row["fnr"]), "延迟（分钟）": f"{_number(row['delay_minutes']):.2f}",
             "每船查询": f"{queries:.3f}", "每船成本": f"{cost:.5f}",
             "误报率": _rate(row["fpr"]), "CVaR": f"{_number(row['cvar']):.4f}"}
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
        # Ties in loss and miss rate are allowed. Both resource savings must be strict.
        upper = min(int(pair["loss_wins"]) + int(pair["ties"]), int(pair["delay_wins"]),
                    int(pair["query_wins"]), int(focal["safe_runs"]))
        if not 0 <= int(pair["joint_wins"]) <= upper or any(_number(focal[k]) < 0 for k in CAPS):
            raise ValueError("Invalid joint wins or limits")
    table = []
    for name in dict.fromkeys((FOCAL, baseline, *POLICIES)):
        row = panel[name]
        if any(row[k] != focal[k] for k in ("cases", "zones", "positives", "seeds", "tapes", *CAPS)):
            raise ValueError("Unmatched operating conditions")
        table.append(_entry(name, row, runs, limited))
    return table, focal, pair


def _deltas(pair):
    return {label: f"{scale * _number(pair['delta_' + field]):+.{digits}f}"
            for _, field, label, scale, digits in METRICS}


def _across_days(task, profile, baseline):
    rows = []
    for day in DAYS:
        _, focal, pair = _comparison(day, task, profile, baseline)
        protected = min(_number(pair[k + "_lo"]) for k in ("loss", "fnr")) >= 0
        savings = min(_number(pair[k + "_lo"]) for k in ("delay", "query")) > 0
        passed = protected and savings and int(pair["joint_wins"]) == int(pair["runs"]) == 15
        rows.append({"日期（UTC）": day, **_deltas(pair), "五项达标": f"{focal['safe_runs']} / {pair['runs']}",
                     "联合获胜": f"{pair['joint_wins']} / {pair['runs']}",
                     "区间达标": "是" if protected and savings else "否", "通过": "是" if passed else "否"})
    return rows


def _query_estimates(day, task, profile, runs):
    """Pool identical probe states, without counting them as independent vessels."""
    heads = {"direct": "单阶段", "two_stage": "两阶段"}
    by_run = {head: {} for head in heads}
    with (REPORTS / "gain.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["seed"], row["tape"]
            head = by_run[row["head"]]
            n, pos, offers, hits = (int(row[k]) for k in ("events", "positive", "offers", "useful"))
            if (key in head or n <= 0 or not 0 <= hits <= min(pos, offers)
                    or pos + offers - hits > n):
                raise ValueError("Invalid gain counts")
            head[key] = (n, pos, offers, hits, _number(row["net"]))
    first, second = by_run.values()
    if (not first or len(first) != runs or first.keys() != second.keys()
            or any(first[k][:2] != second[k][:2] for k in first)):
        raise ValueError("Unmatched gain probes")
    result = []
    for name, values in by_run.items():
        n, pos, offers, hits, net = map(sum, zip(*values.values()))
        result.append({"估计方法": heads[name], "可查询状态": n, "建议查询": offers,
                       "建议中实际获益": f"{hits / offers:.2%}" if offers else "—",
                       "获益机会覆盖率": f"{hits / pos:.2%}" if pos else "—",
                       "每个状态的净收益": f"{net / n:.5f}"})
    return result


def render_deadline():
    st.markdown("#### 能否少等、少查，同时保持低漏报率？")
    st.caption("按历史 AIS 时间回放。策略随截止时间临近提高等待惩罚，实时核算查询与等待预算。"
               "先判断查询能否带来收益，再估计收益大小。预算、故障和费用均由实验设定。")
    a, b, c, d = st.columns([2, 2, 3, 4])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="deadline_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="deadline_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="deadline_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != FOCAL}
    baseline = choices[d.selectbox("对照策略", list(choices), index=list(choices.values()).index("task_cvar"),
                                   key="deadline_baseline")]
    try:
        table, focal, pair = _comparison(day, task, profile, baseline)
    except ERRORS:
        st.warning("该组结果缺失或不匹配，请检查 docs/deadline 下的汇总表和配对表。")
        return
    st.markdown(f"**{POLICIES[FOCAL]}** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['zones']} 个格网共 {focal['cases']} 个窗口，正例 {focal['positives']} 个。"
               f"{focal['seeds']} 个训练种子 × {focal['tapes']} 条故障序列。"
               "差值为对照减完整策略，正值表示完整策略更低。95% 区间按日内格网配对重采样。")
    deltas = _deltas(pair)
    for col, (key, _, label, scale, digits) in zip(st.columns(4), METRICS):
        col.metric(label, deltas[label])
        lo, hi = (scale * float(pair[key + suffix]) for suffix in ("_lo", "_hi"))
        col.caption(f"95% 区间 [{lo:+.{digits}f}, {hi:+.{digits}f}] · {pair[key + '_wins']} 轮更低")
    if profile == "open":
        st.info("不限额仅检查保护逻辑，不评估五项约束或稳定性。")
    else:
        status = "达标" if focal["safe"] == "1" else "未达标"
        runs = pair["runs"]
        st.markdown(f"#### 五项均值{status} · 联合获胜 {pair['joint_wins']} / {runs} 轮")
        st.caption(f"误报率 ≤ {float(focal['fpr_cap']):.2%}，平均延迟 ≤ {float(focal['delay_cap']):.2f} 分钟，"
                   f"每船查询 ≤ {float(focal['query_cap']):.3f} 次。三项同时达标 {focal['feasible_runs']} / {runs} 轮。")
        st.caption(f"漏报率不超过上轮任务收益策略的有 {focal['guard_runs']} / {runs} 轮。"
                   f"再要求 CVaR 不高于跨船残差 RL，五项同时达标 {focal['safe_runs']} / {runs} 轮。"
                   "联合获胜还要求相对所选对照损失和漏报率均不增加，延迟和查询次数均严格降低。")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("每船查询成本为平均查询次数乘以 0.03。CVaR 为每轮损失最高的 10% 窗口的平均损失，再对各轮求平均。")
    if profile != "open":
        try:
            dates = _across_days(task, profile, baseline)
        except ERRORS:
            st.warning("跨日记录不全，无法核对稳定性。")
            return
        passed = sum(r["通过"] == "是" for r in dates)
        st.markdown(f"#### 相同任务和额度下，{passed} / {len(dates)} 天通过稳定性检验")
        st.caption("四项差值的 95% 区间下界中，损失和漏报率须 ≥ 0，延迟和查询次数须 > 0。"
                   "当天区间达标且 15 轮全部联合获胜才通过。")
        st.dataframe(dates, hide_index=True, width="stretch")
        with st.expander("查询收益预测准不准？"):
            st.caption("在所选日期、任务和预算下，对相同状态分别模拟查与不查。两条分支之后都不再获准查询。"
                       "覆盖率是模型建议查询的获益机会占全部获益机会的比例。"
                       "净收益使用含风险惩罚的训练成本，未计其他船的竞争。状态会重复使用同一窗口。")
            try:
                estimates = _query_estimates(day, task, profile, int(pair["runs"]))
            except ERRORS:
                st.info("该组查询收益诊断缺失或未配对，请检查 gain.csv。")
            else:
                st.dataframe(estimates, hide_index=True, width="stretch")
