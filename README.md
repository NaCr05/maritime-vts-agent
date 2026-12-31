# Maritime VTS Knowledge Agent

**English** | [简体中文](README.zh-CN.md)

Explore vessel tracks, query AIS data with an LLM, and retrieve maritime knowledge in one Streamlit demo.

Built around **100 vessels and 131,907 CSV records**, this project connects local AIS analysis with a maritime knowledge base and an Agent that can call data tools. It is a learning and research prototype for Vessel Traffic Service (VTS) scenarios.

## Choose a starting point

| What you want to do | Where to start in the Chinese UI | What it provides | LLM API key |
|---|---|---|---|
| Inspect tracks or detect events | AIS 轨迹分析 | Maps, speed anomalies, geofences, stops and voyages | Not required for analysis |
| Ask about a vessel or month | AIS 轨迹分析 → 自然语言查询 | Text answer with an expandable tool-call log | Required |
| Ask about VTS, AIS or maritime concepts | 海事知识库问答 | Retrieved passages, with optional LLM generation | Optional for retrieval |
| Compile a monthly activity report | AIS 轨迹分析 → 月度报告 | Monthly statistics and Markdown / Word / PDF downloads | Not required |
| Test a query policy | AIS 轨迹分析 → Agentic RL 回放 | Choose tools, replay evidence and compare six strategies on one question | Not required |

## Offline Agentic RL

### Online conformal risk control and event-driven semi-Markov RL

Open **AIS 轨迹分析 → Agentic RL 回放 → 在线风险控制与事件调度** or read the [blind evaluation](docs/event/README.md), [frozen design](docs/event/PROTOCOL.md) and [reproduction guide](docs/event/REPRODUCE.md).

Ten of twelve new NOAA dates across July–September 2026 passed the predefined coverage filter. Ten policies shared identical per-tick query quotas over 93,588 admissions. On sparse reports, joint RL cut the first-seen false positive rate by 0.46 percentage points relative to one-step utility, leaving it at 85.41%. The first-seen delay difference was −0.34 seconds (95% paired interval −9.27 to +10.28). Background recall fell 0.23 points and delay rose 1.30 seconds. On slow movement, first-seen decisions came 35.31 seconds earlier but recall reached only 78.44%. No task and budget combination passed all stability checks.

### Can coverage calibration and safe scheduling protect background traffic?

Open **AIS 轨迹分析 → Agentic RL 回放 → 覆盖校准与安全调度** or read the [forward evaluation](docs/coverage/README.md), [coverage correction](docs/coverage/CALIBRATION.md), [waiting limits](docs/coverage/CONTROL.md) and [source audit](docs/coverage/SOURCES.md).

Ten policies shared the same paid query counts at every tick across 109,254 admissions in July–September 2026. One of 12 new dates exceeded the frozen missing-minute limit. Across the 11 eligible days, joint RL reduced sparse-task false positives for new vessels by 2.51 percentage points and delay by 14.90 seconds versus adaptive supervised scheduling. Background recall fell by 0.82 points. Compared with a guarded one-step policy, joint RL reduced false positives by 0.99 points with no reliable additional speedup. The observed false positive rate of 87.87% remains above the 80% research ceiling.

### Can spatial context reduce false alarms about sparse AIS reports?

Open **AIS 轨迹分析 → Agentic RL 回放 → 时空建模与任务约束** or see the [nine-policy experiment](docs/spatial/README.md), [model](docs/spatial/MODEL.md) and [release protocol](docs/spatial/STATS.md). The study compares three matched Transformers and separately trained query-only, wait-only and joint policies under equal cumulative query budgets. Nine previously unused dates include one March day and eight April days.

On the sparse task, joint RL reached 94.54% recall for new vessels but only 88.85% for background traffic. With the spatial classifier held fixed, the new-vessel false positive rate fell from 86.58% to 85.99%. Mean new-vessel delay fell by 5.62 seconds (paired 95% interval −13.70 to +1.44), while background delay rose by 32.35 seconds. Neither budget met the joint criteria. Omitting the [five-minute gap day](docs/spatial/SOURCES.md) left this conclusion unchanged.

### Can better query timing curb near-universal alerts?

See the [eight-policy evaluation](docs/utility/README.md), [protocol](docs/utility/METHOD.md) and [data split](docs/utility/SOURCES.md), or open **AIS 轨迹分析 → Agentic RL 回放 → 决策收益与双重约束**. We trained causal temporal Transformers, calibrated for recall and false positives in two vessel groups, and learned to schedule queries and waiting from full-day decision costs.

On eight previously unused March and April dates, 5,585 of 50,609 staggered arrivals were new to the study. At the same paid query counts, the share of new vessels flagged fell from 94.25% with the previous RL system to 79.47%. With the new classifier held fixed, supervised scheduling already flagged 79.49%. RL raised new-vessel recall from 94.57% to 95.29% and cut average delay by 48.67 seconds. The false positive rate changed by −0.113 percentage points (paired 95% interval −0.380 to +0.124). None of the four settings consistently improved both outcomes while protecting returning vessels. The separate clustered-arrival analysis uses four exploratory date pairs because one day had no positive slow-speed cases among new vessels.

### Can active queries reduce delays while preserving recall?

Open **AIS 轨迹分析 → Agentic RL 回放 → 自适应校准与信念状态** for the [seven-policy study](docs/belief/README.md) and [data manifest](docs/belief/SOURCES.md). We used 30 complete UTC days from one cleaned NOAA AIS release and held out eight unused dates in March and April. With Group DRO and thresholds conditioned on arrival load and waiting time, observed recall cleared 90% for both new and returning vessels in all eight settings. Under clustered arrivals, the tight-budget sparse-reporting classifier flagged every new vessel, including every negative.

Across 51,355 staggered arrivals, belief-state RL reduced mean delay for new vessels from 1,013.30 to 1,007.67 seconds at identical per-tick query counts and with the same classifier. The false positive rate rose from 93.74% to 93.80% for new vessels and by 0.134 percentage points for returning vessels. None of the four task and budget combinations met the full stability criteria.

### Which scheduling action helps at matched recall?

Open **AIS 轨迹分析 → Agentic RL 回放 → 等召回反事实调度** for the [counterfactual study](docs/nprank/README.md). Eight policies faced identical paid service at each step across 18,330 arrivals in six two-hour NOAA windows from July through September. A frozen Neyman–Pearson classifier with a pairwise ranking loss allowed separate tests of query allocation and early stopping.

At 90% offline recall for unseen vessels, joint RL cut mean delay by 3.31 seconds and raised the false positive rate by 0.109 percentage points. No setting passed all stability and background protections. Under the actual historical cutoff, supervised scheduling reached only 9.80% recall for sparse reports on the tight budget. The [score audit](docs/nprank/shift.json) documents the failure before any recalibration.

### Can a scheduler reduce false alarms at matched recall?

Open **AIS 轨迹分析 → Agentic RL 回放 → 固定召回与安全调度** for the [ten-day study](docs/scheduling/README.md). A frozen classifier scored 65,523 arrivals across March, April and May. Each scheduler spent the same number of queries at every step. The offline comparison matches recall at 90% for 8,191 previously unseen identities. A separate check uses the same development cutoff for every policy in each setting.

Before fallback, the long-horizon policy was 37.80 seconds faster on average than supervised scheduling. Its matched false positive rate rose by 0.822 percentage points for unseen vessels and by 1.058 points for background traffic. No candidate passed the validation screen, so the guarded policy retained the supervised schedule in every setting. These tasks use low speed and sparse reporting as AIS proxies.

### Can a recurrent actor-critic protect both vessel groups and decide earlier?

Open **AIS 轨迹分析 → Agentic RL 回放 → 循环策略与背景保护** for the [seven-day study](docs/recurrent/README.md). Seven policies used identical query counts at each step across 53,379 arrivals. Four adaptive Lagrange multipliers tracked miss and false positive rates for previously unseen and background vessels separately.

Against supervised ranking with shared GRU forecasts, the constrained policy decided 6.20 seconds earlier on average for unseen vessels. Their false positive rate fell 2.849 percentage points and their miss rate rose 2.790 points. The background miss rate rose 2.244 points. Only two of five training seeds were faster on average. None of the four settings passed the joint stability test. These tasks use low speed and sparse reporting as AIS proxies.

### Can an actor-critic improve decisions under full traffic?

Open **AIS 轨迹分析 → Agentic RL 回放 → 全船流联合调度** for the [six-day evaluation](docs/traffic/README.md). All 40,261 eligible arrivals competed for watch capacity and paid service. We scored 8,448 previously unseen identities. Four policies received and spent exactly the same number of queries at every ten-minute step.

Across four task and budget settings, the joint actor-critic cut mean decision time by 18.42 seconds versus soft-label ranking. The miss rate fell by 0.034 percentage points and the false positive rate rose by 0.068 points. No setting passed the joint stability test. The sparse-reporting task still missed about 85% of positives. These are simulated AIS proxy tasks.

### Does risk-aware stopping help when voluntary queries also match?

Open **AIS 轨迹分析 → Agentic RL 回放 → 风险早停与主动查询配平** for the [nine-date study](docs/asymmetric/README.md). All eight policies made the same number of voluntary and compulsory attempts in each of 540 offline comparisons. The study separates six full days before training from three four-hour windows after calibration.

Against soft-label ranking, the full listwise policy missed 0.128 percentage points more positives on the earlier dates and 0.052 points fewer on the later ones. False alarms moved in the opposite direction. Neither cohort showed a stable joint reduction in misses, false alarms and delay. [Matching just those two policies](docs/asymmetric/paired/report.json) allowed more voluntary calls and gave the same joint conclusion. The tasks predict low speed and sparse reporting from AIS data.

### Can a learned stopping rule improve full-day ranking?

Open **AIS 轨迹分析 → Agentic RL 回放 → 列表排序与提前终止** for the [six-day blind evaluation](docs/listwise/README.md). Seven policies made the same number of paid attempts in each of 360 matched groups covering 1,490 vessels. The full-day listwise policy and the supervised ranker used the same training slates, network architecture and learned stopping rule.

Across four equally weighted settings, listwise preferences lowered the miss rate by 0.033 percentage points and the false-alarm rate by 0.042 points, but added 8.35 seconds of mean delay. Pooling all positive replays reversed the miss-rate result. With the listwise ranker fixed, enabling early stopping saved 23.64 seconds and raised the miss rate by 1.081 points. None of the 24 comparisons passed the [joint stability test](docs/listwise/METHOD.md).

### Does planning across a full day help at equal query spend?

Open **AIS 轨迹分析 → Agentic RL 回放 → 全日等额偏好调度** for the [11-day study](docs/preference/README.md). One dispatcher allocates queries across successive arrivals. Counterfactual actions face the same fleet and fault sequence through the end of the day. All six policies used exactly the same number of paid attempts within each of 660 matched comparisons.

Across four task and budget settings, the full-day preference policy reduced the miss rate by 0.184 percentage points relative to supervised imitation, raised the false-alarm rate by 0.140 points and added 0.31 seconds of mean delay. Only the medium-budget sparse-report setting improved both rates on average against imitation. None of 20 comparisons met the [joint stability criterion](docs/preference/METHOD.md).

### Can ships exchange scarce query slots effectively?

Open **AIS 轨迹分析 → Agentic RL 回放 → 额度交换与时序预测** for the [15-day NOAA AIS comparison](docs/exchange/README.md). A GRU estimates how granting a subset of concurrent requests affects the current fleet and later arrivals. The study uses 8,516 training windows from six historical months, 652 validation windows and 4,600 held-out vessels across 65 geographic cells.

Compared with the previous credit policy on the same replays, query spending fell **31.44%** and mean delay changed by less than a second. Misses rose from 20.05% to 20.31% and false alarms fell from 20.94% to 20.91%. Removing the later-arrival term left every low-speed path unchanged. None of the 300 primary comparisons passed the stability test. The [protocol and coverage log](docs/exchange/METHOD.md) explains the short UTC sampling window, one date replacement and three additional dates decided before scoring.

### What does one ship's query cost the rest of the queue?

Open **AIS 轨迹分析 → Agentic RL 回放 → 资源预测与多船信用分配** for the [resource-aware world model and credit assignment study](docs/credit/README.md). Matched grant and denial replays separate the requesting vessel's savings from effects on its peers and later arrivals. The model forecasts changes in resource balances and congestion over the next hour.

Across 20 limited-budget groups on 4,241 unseen AIS windows, query spending fell **17.51%** relative to the previous deadline policy. Average decisions took 0.08 minutes longer. Misses rose from 22.23% to 22.50% and false positives from 23.01% to 23.16%. None of the 100 primary comparisons met the [frozen stability criteria](docs/credit/lock.json). These offline forecasts use historical observations and simulated costs.

### Can the agent save time and queries without missing more positives?

Open **AIS 轨迹分析 → Agentic RL 回放 → 截止时间与两阶段查询** for the [deadline experiment](docs/deadline/README.md). The agent learns when a query is worth its cost, how much it can save and when to reserve a token for the next ship. Each zone must pay for queries and waiting from its arrivals so far.

Across 20 limited-budget groups on 6,000 new AIS windows, the full policy spent **36.55% less on queries** and decided **1.86 minutes earlier** than the previous CVaR policy. Misses rose from **23.48% to 24.05%**, and false positives rose from 18.08% to 20.84%. None of the 100 primary comparisons met the [stability criteria](docs/deadline/lock.json). Planning showed the most promise on sparse reports. These are offline proxy tasks with simulated costs and faults.

### Can an agent miss fewer positives and decide sooner?

Open **AIS 轨迹分析 → Agentic RL 回放 → 任务收益与 CVaR** for the [five-date evaluation](docs/cvar/README.md) on 6,000 fresh AIS windows. The model estimates the cost saved by granting a query. Training penalizes worst-decile loss and screens candidates against the residual policy's miss rate.

Across 20 limited-budget panels, the miss rate fell from **24.53% to 23.36%** and delay fell from **46.64 to 43.87 minutes** versus residual RL. False positives rose from 17.86% to 19.49%. Only 3 panels met all five constraints and none of the 80 [primary contrasts](docs/cvar/paired.csv) passed the [stability criteria](docs/cvar/METHOD.md). AIS histories are observed. Query costs, faults, budgets and alert tasks are simulated.

### Can a world model reduce missed alerts within a shared budget?

Open **AIS 轨迹分析 → Agentic RL 回放 → 世界模型与约束 RL** to compare eight policies across [five held-out AIS dates](docs/world/README.md). The planner learns how allocating a query changes the next queue. Constrained RL adjusts the cost of false alarms, waiting and queries on a separate calibration day.

Across 5,911 windows, the limited-budget panels averaged **25.99% misses** versus **27.82%** for first-come risk-tuned supervision. Query cost fell 35.3% and average delay increased 2.41 minutes. The previous residual policy missed fewer positives (22.40%). The full policy met all limits in 19 of 20 panel means and 224 of 300 runs. Only **1 of 60** [primary contrasts](docs/world/paired.csv) passed the [frozen stability criteria](docs/world/lock.json). Historical AIS drives the replay. Budgets, costs and query failures are simulated.

### Does saving a query improve decisions on a shared clock?

Open **AIS 轨迹分析 → Agentic RL 回放 → 多船并发调度** for a [four-month evaluation](docs/concurrent/README.md) on 4,800 held-out AIS windows. Tasks enter at historical UTC observation times and compete within geographic cells. Credits, refills, failures and monetary weights are simulated.

With the same expanded action space, accounting for future demand reduced mean loss from **0.4508 to 0.4443** and queries by **8.98%** across the constrained panels. Mean loss improved in all eight sparse-report panels, but only five of eight low-speed panels. One of the 48 primary contrasts met both stability tests. Single-vessel value-of-information RL had lower overall loss but missed more positives. See the [frozen protocol](docs/concurrent/lock.json) and [paired results](docs/concurrent/paired.csv).

### When should an agent save a query for the next ship?

Open **AIS 轨迹分析 → Agentic RL 回放 → 多船共享预算** to compare six policies. The [fleet benchmark](docs/fleet/README.md) freezes a residual policy on January data and evaluates it on 2,160 distinct vessel identifiers from three new June dates. Each queue has eight vessels. Their AIS windows come from historical data. Arrival order, query failures and costs are simulated.

With enough credits, a guard preserved all **64,800** matched supervised action sequences. With 2 or 4 credits, residual RL averaged **0.4172** loss, compared with **0.4164** for risk-tuned supervision, **0.4171** for paced quotas and **0.4170** without the future value term. None of the 24 primary comparisons met both prespecified stability conditions. See the [paired intervals](docs/fleet/paired.csv) and [method](docs/fleet/METHOD.md).

### What does a query buy?

Open **AIS 轨迹分析 → Agentic RL 回放 → 信息价值与风险** to compare eight policies. The [risk experiment](docs/stream/risk/README.md) learns the net value of buying a report on held-out training folds, then selects a miss penalty on validation data. The supervised comparator gets the same risk targets and scenario costs.

Across six equally weighted nominal panels, mean loss fell from **0.4651** for the previous RL policy to **0.4390**. Misses declined from **40.63% to 25.82%** while false alarms rose from **13.10% to 19.01%**. The new RL policy made fewer unhelpful calls per window, but more of the remaining calls failed to lower realized cost. Risk-tuned supervised stopping achieved **0.4215** mean loss. These are repeated historical holdouts with simulated costs.

### Waiting for the next AIS report

Open **AIS 轨迹分析 → Agentic RL 回放 → 动态 AIS 决策** to replay six forecasts. A policy can wait, buy a detailed observation or stop. The outcome arrives at minute 80. The [streaming benchmark](docs/stream/README.md) uses 5,000 distinct identifiers from a cleaned NOAA AIS mirror. Query failures, prices and risk penalties are simulated.

On summer low-speed forecasts, multi-step fitted Q reduced mean loss from **0.7724** for one-step replanning to **0.4266**. Adaptive supervised stopping reached **0.4072** and a validation-selected fixed schedule reached **0.3910**. Waiting helped, but RL did not consistently outperform supervised stopping across tasks. See the [paired intervals](docs/stream/paired.csv), [method](docs/stream/METHOD.md) and [CPU reproduction commands](docs/stream/README.md#在-cpu-上复现).

### Learning when to split an investigation

The [NOAA experiment](docs/hierarchical/README.md) adds **1,800 disjoint AIS identifiers** drawn from 2,961,362 observations. A semi-Markov manager can delegate both checks together or choose a subtask and a credit limit. The simulator returns unused credit to the manager. Open **AIS 轨迹分析 → Agentic RL 回放 → NOAA 分层决策** to compare a learned option policy with a supervised manager on the same evidence.

On 240 unseen summer vessels at budget 12, hierarchical RL certified **79.08%**, the earlier staged Hybrid certified **79.06%** and flat fitted Q certified **80.28%**. Hierarchical RL did not consistently beat the baselines across budgets and regions. The [data note](docs/hierarchical/DATA.md) explains the official NOAA sample, the cleaned 2026 mirror, verification and limitations. Only derived evidence is distributed. The map and original demo still use their bundled CSVs.

### Hybrid Agent and long investigations

Open **AIS 轨迹分析 → Agentic RL 回放 → Hybrid 长程决策** to inspect four held-out cases. Step through paid scans, row checks, simulated failures and recovery. The controller starts with adaptive k-NN and can hand off to supervised ranking, fitted Q or tabular Q-learning based on the evidence so far.

On 271 short questions solvable with one tool type at budget 3, Hybrid and adaptive k-NN certified the same **242** answers. Hybrid used slightly more credit. On 129 dual investigations at budget 12, splitting the work into two stages raised Hybrid from **99.2 to 111.4** certified answers on average over five seeds. Removing both RL experts still yielded **111**. The small additional gain reversed on the 2020 holdout. The evidence favors task decomposition, with the contribution from RL still uncertain.

See the [experiment guide and CPU commands](docs/hybrid/README.md), [paired comparisons](docs/hybrid/paired.csv), [failure sensitivity](docs/hybrid/stress.csv) and [data audit](docs/hybrid/coverage.csv). The 1,084 questions reuse 129 vessel-months. All long tasks are retrospective and tool costs are simulated.

### Choosing among tools

The [multi-tool benchmark](docs/multitool/README.md) uses 439 questions about anomalies, voyage gaps, vessel pairs and simulated report conflicts. An agent can buy a summary, request specific rows, switch tools or stop. Each answer needs a proof from the returned evidence. Run it on CPU with the bundled CSVs.

With three credits and a fixed neighborhood size of 10, adaptive k-NN certified **300/439** questions. Tabular Q-learning averaged 290, fitted Q certified 288 and supervised ranking 286. Tuning neighborhood size within training folds put supervised ranking first at 297. The most consistent gain came from replanning after a tool response. See the [paired comparisons](docs/multitool/paired.csv) and [training-only tuning results](docs/multitool/inner-summary.csv).

An exhaustive check identified **93 questions** that require switching tools under this budget. On that subset, tabular Q-learning averaged 65.2 certified answers, ahead of adaptive k-NN at 58 and supervised ranking at 56. We identified the subset after evaluation and withheld this information from all policies.

Open **AIS 轨迹分析 → Agentic RL 回放 → 多工具决策** or run the example below with the dependencies installed.

```sh
python -m src.agent_rl.multitool demo --task anomaly --vessel 18393 --month 2019-09 --policy knn_replan
python -m src.agent_rl.multitool benchmark
```

### Choosing time windows

How should an agent spend two or three extra queries when it must prove its answer? The [experiment guide](docs/agent-rl.md) covers the simulator, disjoint vessel splits, baselines and [reproducible metrics](docs/agent-rl-summary.csv). With three extra queries, fitted Q, supervised ranking and adaptive k-NN each certified **114/129** vessel-months against 107 for chronological order. With two, chronological order led these methods at **65/129**. The experiment trains query selection on masked historical samples. It uses no LLM, API key or GPU.

With the dependencies below installed, run `python -m src.agent_rl demo --vessel 18335 --month 2019-04 --budget 3` or open **AIS 轨迹分析 → Agentic RL 回放**.

## How the parts fit together

Users select a page. RAG, natural-language AIS queries and direct analysis follow separate paths through the application.

<a href="docs/assets/overview.en.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview.en.dark.png">
  <img src="docs/assets/overview.en.png" alt="Streamlit routes the user's page choice to RAGEngine, AISAgent or direct AIS analysis. RAG retrieves local text and vectors. The Agent calls local AIS tools and a configured LLM. Direct analysis reads offline CSV data and drives maps, tables and report code.">
</picture>
</a>

*Click the diagram to view full size.*

- **RAG:** maritime text and optionally injected vessel summaries → exact vessel-ID recall plus cosine retrieval → source passages and, with a key, an LLM answer.
- **AIS Agent:** question → LLM tool selection → local query or analysis → tool result returned to the model → answer and tool log.
- **Direct analysis:** page controls → local computations → maps and tables. The report page assembles monthly results and offers document exports.

The CSV data and vector index are local. With an LLM configured, questions, retrieved passages and tool results can be sent to that service. Map basemaps use external tile services.

## Follow one vessel question

After configuring an LLM, open **AIS 轨迹分析 → 自然语言查询** and select:

```text
船 18330 的统计摘要
```

This asks for the statistical summary of vessel `18330`. One representative route is `vessel_summary` with `{"vessel_id": 18330}`. The model selects the tool; the following sequence is derived from the source, not an actual API trace.

<a href="docs/assets/agent-query.en.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/agent-query.en.dark.png">
  <img src="docs/assets/agent-query.en.png" alt="The UI sends a vessel question to AISAgent. The LLM requests vessel_summary, the Agent executes it against AISQuery, sends the structured result back to the LLM, and returns the answer and tool-call log to the UI.">
</picture>
</a>

*Click the diagram to view full size.*

Expand **查看 AI 调用的工具** to inspect the chosen tool, its arguments and a preview of its result. Maps and full document downloads live on the separate analysis pages.

The Agent offers **13 tools** and allows five model turns. It validates parameters, retries a missing call once and withholds answers after a failed final tool round. Only definition questions may use `direct_answer`. Monthly tools take both `year` and `month` and use samples inside the month, including partial voyages.

For explicit pairs such as *vessel 18330 in 2020-11 and vessel 18331 in 2019-08*, the agent checks those two scopes in order. Independent lists of vessels and months require every combination. For recognized scalar requests such as track point counts, mean speed and low-speed sample counts, [the verifier](src/agent_evidence.py) renders tool values and returns the source call number in `evidence`. A valid call without the requested metric is insufficient. Open-ended analyses and rankings still need manual review against the tool log.

## Quick start

Use Python 3.10+ and a virtual environment. An ASCII-only project or model-cache path is recommended on Windows.

```text
git clone https://github.com/NaCr05/maritime-vts-agent.git
cd maritime-vts-agent
python -m venv .venv
```

<details>
<summary>Windows PowerShell</summary>

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

</details>

<details>
<summary>macOS / Linux</summary>

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

</details>

For AI generation and natural-language AIS queries, fill in `.env` using the settings in [.env.example](.env.example):

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
```

Leave `LLM_API_KEY` empty to use direct AIS analysis after initialization. The natural-language Agent does not provide a keyword-query fallback without a key.

```text
streamlit run app.py
```

The default address is `http://localhost:8501`. Set `VTS_RETRIEVAL=lexical` in `.env` to use local character TF-IDF without an embedding download. The default `auto` path attempts CPU embeddings, then falls back to lexical retrieval on model load errors. Set `VTS_HF_CACHE_DIR` to a writable directory when needed. Restart Streamlit after changes.

For a first direct-analysis example, select **AIS 轨迹分析 → 轨迹地图可视化** and vessel `18330`. The repository's [demo checklist](docs/demo_checklist.md) contains further scenarios; its checkboxes are procedures, not evidence that the current checkout passed them.

## RAG and analysis details

The app looks up vessel IDs in summaries computed from the loaded CSVs. Only the other documents go through CPU embeddings or local TF-IDF. **导出船只摘要** saves optional copies under `data/ais_knowledge/`. Old vessel files cannot override the loaded data. This demo does not receive live AIS.

Explicit vessel IDs select the matching local summaries in question order. Missing IDs or a top-k limit that excludes a requested vessel result in an insufficient-evidence notice. Concept questions use the local index. General model answers are labelled separately.

| Analysis | Approach | Source |
|---|---|---|
| Speed anomalies | Z-score with stop-segment handling | [speed_anomaly.py](src/speed_anomaly.py) |
| Restricted zones | Rectangular and circular geofences | [geo_fence.py](src/geo_fence.py) |
| Anchorage / stop clusters | DBSCAN with Haversine distance | [stay_point_detection.py](src/stay_point_detection.py) |
| Voyages | Boundaries from sustained low-speed periods | [voyage_segmentation.py](src/voyage_segmentation.py) |

## Read the code

| Area | Entry points |
|---|---|
| Navigation and initialization | [app.py](app.py), [ui/ais_analysis_page.py](ui/ais_analysis_page.py) |
| LLM tool loop | [src/ais_agent.py](src/ais_agent.py) |
| RAG and local retrieval | [src/rag_engine.py](src/rag_engine.py), [src/vector_store.py](src/vector_store.py) |
| AIS data and statistics | [src/ais_loader.py](src/ais_loader.py), [src/ais_query.py](src/ais_query.py) |
| Report assembly and export | [ui/report_page.py](ui/report_page.py), [src/report_exporter.py](src/report_exporter.py) |

## Data and scope

The bundled 100 CSV files contain vessel IDs `18330–18429` and **131,907 records**, spanning **2016-11-01 to 2020-11-01**. These counts were calculated from the files at revision `92312c4`.

The loader builds metadata from current CSV rows. It accepts UTF-8 and GBK, normalizes names and explicit time offsets to UTC, and preserves naive wall times. It reports discarded rows with invalid times, positions, vessel IDs, speeds or courses. Month filters cover actual samples in the half-open interval from month start to the next month. Stop ratios count samples. Course averages are circular and can be undefined. After changing the CSVs, use **重新加载 CSV 和知识库**. Older messages stay visible and are excluded from new prompts. Export the summaries only if you also need updated text files. Run `python -m src.scan_dataset` to update the optional metadata snapshot.

## Tests

[Offline regression tests](docs/testing.md) compare real monthly counts with independent CSV parsing and exercise all tool schemas, Streamlit navigation, report exports, retrieval and model failure handling.

```text
python -m pip install -r requirements-test.txt
python -m pytest tests -q
```

These checks do not validate live LLM responses, embedding quality or first-time model downloads. See [diagram sources and regeneration](docs/diagrams/README.md) to maintain the figures.

## Current limitations

- The controlled experiment measures query selection and evidence coverage. It does not evaluate a live LLM, real-time AIS ingestion or multi-agent orchestration.
- Risk scores, geofences and anomaly settings are demo rules. They are not operational maritime decisions.

## License

The code uses the [MIT License](LICENSE). Bundled AIS data and maritime text excerpts are provided for learning, research and demonstration; their original providers' terms still govern reuse.
