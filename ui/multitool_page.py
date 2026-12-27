"""Multi-tool replay and manual selection inside the existing AIS analysis view."""
from html import escape
import weakref

import streamlit as st

from src.ais_query import AISQuery
from src.agent_rl.multitool.data import LocalTools, load_tasks, split_tasks
from src.agent_rl.multitool.env import Prices, SOURCES
from src.agent_rl.multitool.benchmark import fit_planners
from src.agent_rl.multitool.policies import train_q
from src.agent_rl.multitool.rollout import rollout


TASKS = {
    "异常核查": ("anomaly", "18393 · 2019-09", "是否有统计异常点同时达到 10 节？"),
    "航次判断": ("voyage", "18336 · 2019-11", "同一有效航次内是否有连续两条记录相隔至少 30 分钟？"),
    "双船比较": ("compare", "18410 / 18422 · 2020-01", "船 A 的低速采样占比是否严格高于船 B？"),
    "冲突核验": ("conflict", "18390 · 2019-02", "哪份报告准确统计了有效航次内的低速点数？"),
}
MODES = {"近邻重规划": "knn_replan", "近邻一次规划": "knn_static", "监督式排序": "supervised",
         "Fitted Q": "fitted_q", "表格 Q-learning": "q_learning", "固定计划": "fixed"}
LABELS = {"speed_alerts": "异常点", "speed_at_least_10": "航速 ≥ 10 节", "sampling_gaps": "采样间隔 ≥ 30 分钟",
          "voyage_legs": "同一航次的相邻点", "low_speed_points": "低速点", "voyage_samples": "航次覆盖点"}
DECISIONS = {"yes": "是", "no": "否", "first": "第一份正确", "second": "第二份正确", "neither": "两份都错",
             "abstain": "证据不足，保留区间"}


def _name(call, kind):
    if call.tool == "compare_speed_ranges":
        return "双船分段航速范围"
    if call.tool == "event_counts":
        return LABELS[call.source] + " · 分段计数"
    prefix = f"船 {call.subject} · " if kind == "compare" else ""
    scope = f"第 {call.part} 段" if call.part else "整月"
    return f"{prefix}{LABELS[call.tool]} · {scope}明细"


def _bounds(question, bounds):
    a, b = bounds
    if question.kind == "compare":
        scale = 100 / (sum(question.sizes[:3]) * sum(question.sizes[3:]))
        return f"{a * scale:+.2f} 至 {b * scale:+.2f} 个百分点"
    return f"{a} 至 {b} 个" if a != b else f"{a} 个"


def _readout(question, call, step):
    if call.tool == "compare_speed_ranges":
        return "已核对两船各段是否全部、部分或没有低速点"
    lane = int(call.subject == "B") if question.kind == "compare" else SOURCES[question.kind].index(
        call.source or call.tool)
    cells = step["cells"][lane * 3:lane * 3 + 3]
    if call.part:
        return f"命中 {cells[call.part - 1][0]} 个"
    return "各段命中 " + " / ".join(str(c[0]) for c in cells)


def _timeline(question, trace, cursor, budget):
    # A single log of calls, the observed counts and the resulting joint bound.
    rows = []
    for i, (call, step) in enumerate(zip(trace.calls[:cursor], trace.evidence), 1):
        rows.append(f"""
        <div class="reading">
          <b>{i}</b>
          <div><strong>{escape(_name(call, question.kind))}</strong>
            <small>{escape(_readout(question, call, step))}</small></div>
          <div><strong>{_bounds(question, step['bounds'])}</strong>
            <small>剩余预算 {step['remaining']} / {budget}</small></div>
        </div>""")
    if rows:
        label = "低速占比差的可行范围（船 A 减船 B）" if question.kind == "compare" else "目标点数的可行范围"
        st.html(f"""
        <style>
        .ais-tool-log {{background:#f5fafc;color:#0d3448;border:1px solid #deecf1;
            border-radius:12px;padding:0 16px;font:14px/1.45 "PingFang SC","Microsoft YaHei",sans-serif}}
        .ais-tool-log .reading {{display:grid;grid-template-columns:24px 1fr 1fr;
            gap:8px 14px;align-items:center;padding:12px 0;border-top:1px solid #deecf1}}
        .ais-tool-log b {{font:600 17px ui-monospace,Consolas,monospace;color:#116e69}}
        .ais-tool-log small {{display:block;color:#355869;margin-top:3px;font-size:13px}}
        .ais-tool-log .reading div:last-child strong {{font-variant-numeric:tabular-nums;color:#116e69}}
        .ais-tool-log header {{padding:10px 0;color:#355869;font-size:13px}}
        @media (max-width:640px) {{
            .ais-tool-log .reading {{grid-template-columns:18px 1fr}}
            .ais-tool-log .reading div:last-child {{grid-column:2}}
        }}
        </style>
        <section class="ais-tool-log" aria-label="查询证据">
        <header>工具返回的证据　·　{label}</header>{''.join(rows)}</section>""")


def _tasks(loader):
    cached = st.session_state.get("multi_task_cache")
    if cached is None or cached[0]() is not loader.all_data:
        cached = weakref.ref(loader.all_data), load_tasks(loader)
        st.session_state.multi_task_cache = cached
    return cached[1]


def render_multitool(loader):
    try:
        tasks = _tasks(loader)
    except ValueError as exc:
        st.warning(f"数据分段失败。{exc}")
        return
    a, b, c = st.columns([1.1, 1.8, 1])
    task = a.selectbox("任务", list(TASKS), key="multi_task")
    kind, example, question = TASKS[task]
    choices = {" / ".join(map(str, x.vessels)) + " · " + x.month: x
               for x in tasks if x.question.kind == kind}
    if not choices:
        st.info("当前数据没有可用的同月船对，请切换任务。")
        return
    names = list(choices)
    label = b.selectbox("船号与月份", names, index=names.index(example) if example in choices else 0,
                        key=f"multi_case_{kind}")
    case = choices[label]
    budget = c.selectbox("查询预算", (2, 3, 4), index=1, key="multi_budget")
    st.markdown(f"#### {question}")
    if kind == "conflict":
        first, second = case.question.claims
        st.caption(f"模拟冲突报告　第一份 {first} 个，第二份 {second} 个。两份都可能有误。低速指低于 0.5 节。")
    elif kind == "compare":
        st.caption(f"船 A 为 {case.vessels[0]}，船 B 为 {case.vessels[1]}。按各船当月采样点计算低于 0.5 节的比例。")
    elif kind == "anomaly":
        st.caption("整月剔除连续低速段后，按船计算航速 Z 分数。绝对值超过 2.5 且同一条记录达到 10 节才算命中。")
    else:
        st.caption("用整月记录划分航次。两条记录必须同时处于同一有效航次，间隔归入后一条记录所在的分段。")
    st.caption("每艘船按时间顺序分为三段。索引或单段明细消耗 1，整月明细消耗 2，预算不足可以保留区间。")
    backend = LocalTools(AISQuery(loader), case)
    try:
        fold = next(f for f in split_tasks(tasks) if case in f.test)
        train = [x for x in fold.train if x.question.kind == kind]
    except ValueError:
        train = []
    mode = st.selectbox("查询策略", ([*MODES] if train else []) + ["手动选工具"], key="multi_mode")
    key = f"{kind}_{label}_{budget}"
    choosing = False
    if mode == "手动选工具":
        def manual(state):
            nonlocal choosing
            if state.proof or not state.calls:
                return state.proof or "abstain"
            options = {f"{_name(call, kind)}　消耗 {state.prices.charge(call)}": call for call in state.calls}
            selected = st.selectbox(f"剩余 {state.remaining}，请选择工具", ["选择下一步", *options, "保留区间"],
                                    key=f"multi_action_{key}_{state.mask}")
            choosing = selected == "选择下一步"
            return options.get(selected, "abstain")
        trace = rollout(backend, manual, budget)
        cursor = len(trace.calls)
    else:
        methods, _ = fit_planners(fold.train, kind, budget, Prices(), 10)
        if MODES[mode] == "q_learning":
            methods["q_learning"] = train_q(train, budget, seed=0)
        trace = rollout(backend, methods[MODES[mode]], budget)
        cursor = st.slider("回放至第几次调用", 0, len(trace.calls), len(trace.calls),
                           key=f"multi_step_{key}_{mode}") if trace.calls else 0
    _timeline(case.question, trace, cursor, budget)
    if cursor < len(trace.calls):
        st.info("下一步查询　" + _name(trace.calls[cursor], kind))
    elif not choosing:
        verdict = DECISIONS[trace.decision]
        show = st.success if trace.outcome == "certified" else st.info
        show(f"{verdict}　·　消耗 {trace.credits} / {budget}　·　回报 {trace.reward:.2f}")
    if mode != "手动选工具":
        st.caption("回放使用按船组留出的策略。近邻数为 10，表格 Q-learning 使用种子 0。")
        if cursor == len(trace.calls) and st.toggle("查看同题策略对照", key="multi_compare"):
            if "q_learning" not in methods:
                methods["q_learning"] = train_q(train, budget, seed=0)
            rows = []
            for name, method in MODES.items():
                trial = rollout(backend, methods[method], budget)
                rows.append({"策略": name, "结论": DECISIONS[trial.decision], "消耗": trial.credits,
                             "回报": trial.reward,
                             "查询顺序": " → ".join(_name(c, kind) for c in trial.calls) or "未查询"})
            st.dataframe(rows, hide_index=True, width="stretch", key="multi_results")
