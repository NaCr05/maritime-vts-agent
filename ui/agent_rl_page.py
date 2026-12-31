"""Inspect one held-out query plan without a model server or a training job."""
import streamlit as st

from src.agent_rl.data import load_cases
from src.agent_rl.env import WindowEnv
from src.agent_rl.policies import QueryPolicies, by_order, train_q_learning
from src.agent_rl.rollout import rollout
from ui.asymmetric_page import render_asymmetric
from ui.concurrent_page import render_concurrent
from ui.credit_page import render_credit
from ui.cvar_page import render_cvar
from ui.deadline_page import render_deadline
from ui.exchange_page import render_exchange
from ui.fleet_page import render_fleet
from ui.hierarchical_page import render_hierarchical
from ui.hybrid_page import render_hybrid
from ui.listwise_page import render_listwise
from ui.multitool_page import render_multitool
from ui.nprank_page import render_nprank
from ui.belief_page import render_belief
from ui.preference_page import render_preference
from ui.recurrent_page import render_recurrent
from ui.risk_page import render_risk
from ui.scheduling_page import render_scheduling
from ui.spatial_page import render_spatial
from ui.stream_page import render_stream
from ui.traffic_page import render_traffic
from ui.utility_page import render_utility
from ui.world_page import render_world


def _evidence_strip(state):
    """Only render numbers visible at the selected step."""
    windows = []
    for i, (n, k) in enumerate(zip(state.sizes, state.low), 1):
        label = "未查" if k is None else f"{k} / {n}"
        windows.append(
            f'<div class="{"hidden" if k is None else "seen"}">'
            f'<span>第 {i} 段</span><b>{label}</b></div>'
        )
    lower, upper = state.bounds
    total = sum(state.sizes)
    start, end = 100 * lower / total, 100 * upper / total
    # The hatched region is uncertainty. The threshold stays fixed as it narrows.
    st.html(f"""
    <style>
    .ais-proof {{
        --ink:#0d3448; --sea:#116e69; --fog:#deecf1; --paper:#f5fafc; --mark:#b84317;
        color:var(--ink); background:var(--paper); padding:clamp(10px,2vw,22px);
        border:1px solid var(--fog); border-radius:12px; font-family:"PingFang SC","Microsoft YaHei",sans-serif
    }}
    .ais-proof .windows {{display:grid; grid-template-columns:repeat(5,1fr); gap:4px}}
    .ais-proof .windows div {{padding:10px 0; text-align:center; border-radius:4px; font-size:13px}}
    .ais-proof .seen {{background:var(--ink);color:var(--paper)}}
    .ais-proof b {{display:block; margin-top:6px; font:600 clamp(11px,1.25vw,16px) ui-monospace,Consolas,monospace}}
    .ais-proof .scale {{height:22px; margin:12px 0 6px; position:relative; background:var(--fog); border-radius:3px}}
    .ais-proof .certain {{height:100%; background:var(--sea); width:{start}%}}
    .ais-proof .hidden, .ais-proof .uncertain {{
        background:repeating-linear-gradient(-45deg,var(--paper) 0 4px,var(--fog) 4px 7px)
    }}
    .ais-proof .uncertain {{position:absolute; inset:0 {100-end}% 0 {start}%}}
    .ais-proof .scale::after {{content:""; position:absolute; inset:-5px auto -5px 50%;
        border-left:3px solid var(--mark)}}
    .ais-proof .readout {{display:flex; flex-wrap:wrap; justify-content:space-between;
        align-items:baseline; margin-top:18px; gap:4px}}
    .ais-proof .readout strong {{font:600 clamp(17px,2.1vw,24px) ui-monospace,Consolas,monospace}}
    .ais-proof .ticks {{display:grid; grid-template-columns:1fr auto 1fr; font-size:13px}}
    .ais-proof .ticks span:last-child {{text-align:right}}
    .ais-proof .ticks span:nth-child(2) {{color:var(--mark);font-weight:600}}
    </style>
    <section class="ais-proof" aria-label="采样窗口与低速点占比">
      <div class="windows">{''.join(windows)}</div>
      <div class="readout"><span>全月低速点占比范围</span><strong>{start:.2f}% – {end:.2f}%</strong></div>
      <div class="scale" aria-hidden="true"><div class="certain"></div><div class="uncertain"></div></div>
      <div class="ticks"><span>0%</span><span>50% 判定线</span><span>100%</span></div>
    </section>
    """)


def render_agent_rl_page(loader):
    environments = ["低速占比选段", "多工具决策", "Hybrid 长程决策", "NOAA 分层决策",
                    "动态 AIS 决策", "信息价值与风险", "多船共享预算", "多船并发调度", "世界模型与约束 RL",
                    "任务收益与 CVaR", "截止时间与两阶段查询", "资源预测与多船信用分配", "额度交换与时序预测",
                    "全日等额偏好调度", "列表排序与提前终止", "风险早停与主动查询配平", "全船流联合调度",
                    "循环策略与背景保护", "固定召回与安全调度", "等召回反事实调度", "自适应校准与信念状态",
                    "决策收益与双重约束", "时空建模与任务约束", "覆盖校准与安全调度", "在线风险控制与事件调度"]
    environment = st.radio("实验环境", environments, horizontal=True, key="rl_environment")
    if environment == "在线风险控制与事件调度":
        from ui.event_page import render_event
        render_event()
        return
    if environment == "覆盖校准与安全调度":
        from ui.coverage_page import render_coverage
        render_coverage()
        return
    if environment == "时空建模与任务约束":
        render_spatial()
        return
    if environment == "决策收益与双重约束":
        render_utility()
        return
    if environment == "自适应校准与信念状态":
        render_belief()
        return
    if environment == "等召回反事实调度":
        render_nprank()
        return
    if environment == "固定召回与安全调度":
        render_scheduling()
        return
    if environment == "循环策略与背景保护":
        render_recurrent()
        return
    if environment == "全船流联合调度":
        render_traffic()
        return
    if environment == "风险早停与主动查询配平":
        render_asymmetric()
        return
    if environment == "列表排序与提前终止":
        render_listwise()
        return
    if environment == "全日等额偏好调度":
        render_preference()
        return
    if environment == "额度交换与时序预测":
        render_exchange()
        return
    if environment == "资源预测与多船信用分配":
        render_credit()
        return
    if environment == "截止时间与两阶段查询":
        render_deadline()
        return
    if environment == "任务收益与 CVaR":
        render_cvar()
        return
    if environment == "世界模型与约束 RL":
        render_world()
        return
    if environment == "多船并发调度":
        render_concurrent()
        return
    if environment == "多船共享预算":
        render_fleet()
        return
    if environment == "信息价值与风险":
        render_risk()
        return
    if environment == "动态 AIS 决策":
        render_stream()
        return
    if environment == "NOAA 分层决策":
        render_hierarchical()
        return
    if environment == "Hybrid 长程决策":
        render_hybrid()
        return
    if environment == "多工具决策":
        render_multitool(loader)
        return
    st.markdown("#### 低速采样点是否至少占全月的一半？")
    st.caption("每月按时间顺序分成五段，第一段免费。低速指航速低于 0.5 节，采样点占比不能直接换算成停泊时长。")
    try:
        cases = load_cases(loader)
    except ValueError as exc:
        st.warning(f"无法划分五段。{exc}")
        return
    by_name = {f"{x.vessel} · {x.month}": x for x in cases}
    names = list(by_name)
    example = "18335 · 2019-04"
    left, middle, right = st.columns([2, 1, 2])
    key = left.selectbox("船号与月份", names, index=names.index(example) if example in names else 0, key="rl_case")
    case = by_name[key]
    budget = middle.selectbox("可补查段数", (2, 3), index=1, key="rl_budget")
    train = tuple(x for x in cases if x.vessel != case.vessel)
    options = ["Fitted Q", "按时间顺序", "近邻一次规划", "近邻重规划", "监督式排序", "表格 Q-learning", "手动选段"]
    mode = right.selectbox("查询策略", options if train else ["按时间顺序", "手动选段"], key="rl_mode")
    env = WindowEnv(case, budget)
    if mode == "手动选段":
        selected = st.multiselect("按希望查看的顺序选择补查段", (2, 3, 4, 5),
                                  max_selections=budget, key=f"rl_manual_{budget}")
        queries = [i - 1 for i in selected]
        cursor = len(queries)
    else:
        if mode == "按时间顺序":
            policy = by_order(range(1, 5))
        elif mode == "表格 Q-learning":
            policy = train_q_learning(train, budget, seed=0, episodes=2000)
        else:
            method = {"Fitted Q": "fitted_q", "近邻一次规划": "knn_static",
                      "近邻重规划": "knn_replan", "监督式排序": "supervised"}[mode]
            policy = QueryPolicies(train, budget).policies()[method]
        queries = rollout(env, policy).queries
        cursor = st.slider("回放至第几次补查", 0, len(queries), len(queries),
                           key=f"rl_step_{key}_{budget}_{mode}") if queries else 0

    state = env.reset()
    for i in queries[:cursor]:
        state = env.step(i).observation
    route = " → ".join(str(i + 1) for i in (0, *queries[:cursor]))
    st.caption(f"查看顺序　{route}　 ·　每段显示低速点数 / 采样点数　 ·　斜纹表示尚未知晓的部分")
    _evidence_strip(state)
    lower, upper = state.bounds
    needed = state.required
    if state.proof == "yes":
        st.success(f"达到一半。已看到 {lower} 个低速点，达到所需的 {needed} 个。")
    elif state.proof == "no":
        st.success(f"不足一半。即使未查样本全部低速，也最多有 {upper} 个，少于所需的 {needed} 个。")
    elif cursor < len(queries):
        st.info(f"还无法判断。策略下一步补查第 {queries[cursor] + 1} 段。")
    elif mode == "手动选段" and state.queries:
        st.info(f"还无法判断。可以再选 {state.remaining} 段。")
    else:
        st.info(f"证据不足，保留区间。低速点可能有 {lower} 至 {upper} 个，判定至少需要 {needed} 个。")
    st.caption("离线回放按船留出，训练集排除了所选船的全部月份。表格 Q-learning 展示种子 0 的结果。")
