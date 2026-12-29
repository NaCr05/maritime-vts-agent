# Maritime VTS Knowledge Agent

[English](README.md) | **简体中文**

在一个 Streamlit Demo 中查看船舶轨迹、用自然语言查询 AIS 数据，并检索海事知识。

项目围绕 **100 艘船、131,907 条 CSV 记录**，连接本地 AIS 分析、海事知识库，以及能够调用数据工具的 Agent，适合学习、研究和演示 VTS（船舶交通服务）场景。

## 先选择你要做的事

| 你想做什么 | 界面入口 | 提供什么 | LLM API Key |
|---|---|---|---|
| 看轨迹、检查异常事件 | AIS 轨迹分析 | 地图、航速异常、围栏、停泊与航次 | 分析计算不需要 |
| 问某艘船或某个月的数据 | AIS 轨迹分析 → 自然语言查询 | 文字回答，可展开工具调用记录 | 需要 |
| 查 VTS、AIS 或海事概念 | 海事知识库问答 | 检索片段，可选 LLM 生成回答 | 仅检索时可不配置 |
| 汇总月度活动 | AIS 轨迹分析 → 月度报告 | 月度统计与 Markdown / Word / PDF 下载 | 不需要 |
| 试验如何选取证据 | AIS 轨迹分析 → Agentic RL 回放 | 手动选工具、逐步查看证据、对照六种策略的查询顺序 | 不需要 |

## 离线 Agentic RL 实验

### 约束循环 Actor-Critic 能否保护两组船舶并提前决策？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 循环策略与背景保护**，查看[七个新日期的独立盲测](docs/recurrent/README.md)。七种策略处理 53,379 个入队船次，每个时段实际查询次数相同。四个自适应拉格朗日乘子分别跟踪未见与背景船舶的漏报率和误报率。

相对共享 GRU 的监督排序，约束循环策略对未见船舶平均快 6.20 秒，误报率低 2.849 个百分点，漏报率高 2.790 个百分点。背景船舶的漏报率高 2.244 个百分点。五个训练种子中只有两个平均更快，四个场景均未通过联合稳定性检验。任务以 AIS 低速或报告稀疏作为代理标签。

### 让所有入队船共同竞争资源，联合 Actor-Critic 能否改善长期决策？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 全船流联合调度**，查看[六个新日期的完整日盲测](docs/traffic/README.md)。全部 40,261 船次共同竞争等待容量和查询服务，主指标只对其中 8,448 个未见身份评分。四种策略每十分钟的实际查询支出一致。

相对软标签监督排序，联合 Actor-Critic 平均快 18.42 秒，漏报率低 0.034 个百分点，误报率高 0.068 个百分点。四个场景均未稳定实现三项同时下降。报告稀疏任务仍漏掉约 85% 的正例。任务标签来自 AIS 观测，无法代表真实事故预警效果。

### 配平主动查询后，非对称早停和完整列表偏好能同时改善三项指标吗？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 风险早停与主动查询配平**，查看 [9 个新日期的独立盲测](docs/asymmetric/README.md)。3,344 艘船参与 540 组离线对照，每组八种策略的主动和强制查询次数分别相等。训练前的六个全天和校准后的三个四小时时段分开统计。

相对软标签排序，完整列表偏好的漏报率在前一组高 0.128 个百分点，在后一组低 0.052 个百分点，误报率的变化方向相反。两组都未稳定实现漏报、误报和延迟同时下降。[仅配平这两种策略](docs/asymmetric/paired/report.json)后主动率提高，联合结论不变。任务标签为 AIS 低速与报告稀疏。

### 学会提前终止后，全天排序能否同时减少漏报、误报和等待？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 列表排序与提前终止**，查看 [6 日独立盲测](docs/listwise/README.md)。1,490 艘船参与 360 组配对，每组七种策略的实际查询次数相同。全日列表偏好和监督排序使用相同的候选列表、网络结构和早停规则。

四组等权平均，全日列表偏好的漏报率低 0.033 个百分点，误报率低 0.042 个百分点，平均延迟增加 8.35 秒。按所有正例回放合并计算，漏报率反而略高。固定全日排序器后，开启早停节省 23.64 秒，漏报率上升 1.081 个百分点。24 项比较均未通过[联合稳定性检验](docs/listwise/METHOD.md)。

### 查询总数相同，全天调度能否同时降低漏报和误报？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 全日等额偏好调度**，查看 [11 日独立盲测](docs/preference/README.md)。同一调度台连续接收 7,462 艘船的任务，比较不同动作直到当日结束的损益。660 组配对中，六种策略每组的实际付费次数都相同。

对四个任务和预算组合等权平均，全日偏好策略相对监督模仿的漏报率下降 0.184 个百分点，误报率上升 0.140 个百分点，平均延迟增加 0.31 秒。只有稀疏任务中预算的两项错误率均值同时下降。20 项比较均未通过[联合稳定性检验](docs/preference/METHOD.md)。

### 把查询额度让给另一艘船，能改善长期决策吗？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 额度交换与时序预测**，查看 [15 日 NOAA AIS 对照实验](docs/exchange/README.md)。GRU 学习不同查询分配对当前船队和后来船舶的影响。训练覆盖六个历史月份、8,516 个窗口，验证使用 652 个窗口。独立盲测包含 65 个地理格网的 4,600 艘船。

相对同批数据上的上一轮策略，查询支出**下降 31.44%**，平均延迟变化不足一秒。漏报率从 20.05% 升至 20.31%，误报率从 20.94% 降至 20.91%。去掉后来船收益后，低速任务的全部路径保持一致。300 项主要比较均未通过稳定性检验。[方法和覆盖审计](docs/exchange/METHOD.md)记录了短时段采样、评分前替换一个日期及追加三日的原因。

### 把一次查询对其他船的影响也算进去，效果如何？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 资源预测与多船信用分配**，查看[五个新日期的独立盲测](docs/credit/README.md)。训练时在同一支船队上分别批准和拒绝查询，计算本船、同队其他船与后到船的损益，预测未来一小时的额度和拥堵变化。

在 4,241 个新窗口的 20 个有限预算组中，相对上一版截止时间策略，查询成本**下降 17.51%**，平均决策延迟增加 0.08 分钟。漏报率从 22.23% 升至 22.50%，误报率从 23.01% 升至 23.16%。100 项主要比较均未通过[冻结的稳定性判据](docs/credit/lock.json)。实验使用历史 AIS 数据和模拟费用。

### 能否少等、少查，同时守住漏报率？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 截止时间与两阶段查询**，可查看[五个新日期的盲测和消融结果](docs/deadline/README.md)。策略学习查询能否获益、能省下多少损失，以及何时为后续船舶保留查询额度。每个格网根据已到达的窗口数，实时限制累计查询次数和等待时间。

在 6,000 个新 AIS 窗口的 20 个有限预算组中，相对上一版 CVaR 策略，平均查询成本**下降 36.55%**，决策**提前 1.86 分钟**。漏报率从 **23.48% 升至 24.05%**，误报率从 18.08% 升至 20.84%。长期规划在稀疏任务上更有潜力，100 项主比较均未通过[稳定性检验](docs/deadline/lock.json)。任务为离线代理预测，费用和故障由实验设定。

### 预测任务收益、保护漏报率后，能否更快做出判断？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 任务收益与 CVaR**，可查看[五个新日期的盲测](docs/cvar/README.md)。本轮使用 6,000 个新 AIS 窗口，学习查询到任务结束能省下多少损失，并加入最差 10% 样本的平均损失约束和漏报保护。预算、故障、成本和告警任务由实验设定。

相对旧残差策略，有限预算下平均漏报率从 **24.53% 降至 23.36%**，决策延迟从 **46.64 分钟降至 43.87 分钟**，误报率从 17.86% 升至 19.49%。20 组中只有 3 组同时满足五项约束，[80 项主比较](docs/cvar/paired.csv)均未通过[稳定性检验](docs/cvar/METHOD.md)。

### 动作条件世界模型和约束 RL 能否稳定减少漏报？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 世界模型与约束 RL**，可按日期查看[五个新日期的盲测](docs/world/README.md)。世界模型预测一次授权对后续队列的影响，约束 RL 在独立校准日调整误报、等待和查询的惩罚。时间和航速来自历史 AIS，额度、故障和成本由模拟器设定。

在 5,911 个窗口上比较八种策略。有限预算下，相比先到先服务的风险监督策略，平均漏报率从 **27.82% 降至 25.99%**，查询成本下降 35.3%，平均延迟增加 2.41 分钟。上轮残差策略的漏报率更低（22.40%）。完整策略有 19 / 20 组均值达标，逐轮达标 224 / 300 次。[60 项主比较](docs/world/paired.csv)中只有 **1 项**通过[冻结的稳定性标准](docs/world/lock.json)。

### 多船同时等待查询时，保留额度有用吗？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 多船并发调度**，可查看[四个新日期的盲测](docs/concurrent/README.md)。4,800 条 AIS 窗口按历史 UTC 观测时间进入系统，同一地理格网的任务竞争查询额度。容量、补充周期、故障和损失权重均由实验设定。

在相同的扩展动作空间下，考虑后续需求后，有限预算下的平均损失从 **0.4508 降至 0.4443**，每船查询减少 **8.98%**。报告稀疏任务 8 组均值全部改善，低速任务改善 5 组。48 项主比较中仅 1 项通过两条稳定性标准。单船信息价值 RL 总损失更低，但漏报更多。详见[冻结协议](docs/concurrent/lock.json)和[配对结果](docs/concurrent/paired.csv)。

### 什么时候该把查询额度留给下一艘船？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 多船共享预算**，可以按日期、任务和额度比较六种策略。[多船实验](docs/fleet/README.md)用 1 月数据冻结策略后，在 6 月三个新日期的 2,160 个不同船舶标识上做盲测。每八艘船共享一份查询预算。AIS 窗口来自历史数据，排队顺序、故障和成本由实验构造。

额度充足时，保护规则让 **64,800** 条残差策略路径与监督策略完全一致。额度为 2 或 4 时，残差 RL 的平均损失为 **0.4172**，风险约束监督为 **0.4164**，分段配额监督为 **0.4171**，去掉未来价值项的短视策略为 **0.4170**。24 个主要比较均未满足稳定领先的两个条件。详见[配对区间](docs/fleet/paired.csv)和[实验设计](docs/fleet/METHOD.md)。

### 一次查询能节省多少损失？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 信息价值与风险**，可以比较八种策略。[本轮实验](docs/stream/risk/README.md)按船舶标识交叉拟合查询的净收益，并在验证集选择漏报惩罚。监督策略使用相同的风险目标和情景成本。

六组常规任务等权平均，原始 RL 到组合 RL 的损失从 **0.4651 降至 0.4390**，漏报率从 **40.63% 降至 25.82%**，误报率从 **13.10% 升至 19.01%**。每个窗口的无收益查询减少了，但它们在实际查询中的占比上升。风险约束监督学习的平均损失更低，为 **0.4215**。实验复用上一轮历史留出组，成本来自模拟器。

### 等下一份 AIS 简报，还是现在结束？

打开 **AIS 轨迹分析 → Agentic RL 回放 → 动态 AIS 决策**，可以逐步查看六个留出样例。Agent 自己决定等待、付费查询或提前结束，第 80 分钟才揭晓结果。[动态实验](docs/stream/README.md)使用 NOAA 清洗镜像中 5,000 个不同标识的历史序列。故障、价格和风险权重由模拟器设定。

夏季低速预测中，多步 Fitted Q 的平均损失为 **0.4266**，低于一步近邻重规划的 **0.7724**，高于自适应监督的 **0.4072** 和验证集选定的固定策略的 **0.3910**。等待新信息有价值，RL 尚未跨任务稳定胜过监督策略。详见[配对区间](docs/stream/paired.csv)、[方法](docs/stream/METHOD.md)和[复现命令](docs/stream/README.md#在-cpu-上复现)。

### NOAA 数据与分层决策

[分层强化学习实验](docs/hierarchical/README.md)新增 **1,800 个互不重复的 AIS 标识**，来自 2,961,362 条观测。高层可以整题委派，也可以选择先查哪一项、给多少额度，拿到证据后再分配剩余预算。在 **AIS 轨迹分析 → Agentic RL 回放 → NOAA 分层决策** 中可以对比同一道题上分层 RL 与监督高层的决策过程。

夏季留出的 240 艘船，预算 12 时分层 RL 完成率为 **79.08%**，上轮分步 Hybrid 为 **79.06%**，直接使用 Fitted Q 为 **80.28%**。分层 RL 尚未跨海域、跨预算稳定领先。详见[数据与抽样说明](docs/hierarchical/DATA.md)。仓库分发的是核查所需的统计量，地图和原演示仍使用原有 CSV。

### Hybrid Agent 与长程决策

打开 **AIS 轨迹分析 → Agentic RL 回放 → Hybrid 长程决策**，逐步查看 4 个留出样例中的计费查询、模拟失败和备用核查。Hybrid 先用近邻重规划收集证据，再决定是否切换到监督式排序、Fitted Q 或表格 Q-learning。

预算 3 时，271 道单类工具可解的短题中，Hybrid 和近邻重规划解出了完全相同的 **242 道**，Hybrid 略贵。预算 12 时，把 129 道双项核查拆成两步，Hybrid 在 5 个种子上平均从 **99.2 题提高到 111.4 题**。移除两个 RL 专家仍能解出 **111 题**，在 2020 年留出集上还多解了一题。当前证据更支持任务分解，RL 的独立增益仍需验证。

详见[实验报告与 CPU 复现命令](docs/hybrid/README.md)、[配对比较](docs/hybrid/paired.csv)、[失败敏感性](docs/hybrid/stress.csv)与[数据覆盖审计](docs/hybrid/coverage.csv)。1,084 道题复用了 129 个船月。长程任务均为历史回查，工具费用由模拟器设定。

### 多工具决策

[多工具实验](docs/multitool/README.md)包含 439 题，覆盖异常核查、航次判断、双船比较和模拟报告冲突。策略可以查摘要、指定分段、取整月明细、切换工具或停止。每个答案都要能用已返回的证据证明。使用仓库里的 CSV 即可在 CPU 上运行。

按船组划分，预算为 3，近邻数固定为 10 时，近邻重规划解出 **300/439** 题，表格 Q-learning 平均 290 题，Fitted Q 288 题，监督式排序 286 题。只用训练折选择近邻数后，监督式排序以 297 题领先。最稳定的收益来自拿到新证据后重新规划。详见[配对比较](docs/multitool/paired.csv)和[嵌套验证结果](docs/multitool/inner-summary.csv)。

穷举后发现，三单位预算下有 **93 题必须切换工具**才能作答。这个子集上表格 Q-learning 平均解出 65.2 题，近邻重规划 58 题，监督式排序 56 题。子集在评测后划分，策略执行时无法预知。

安装下方依赖后，打开 **AIS 轨迹分析 → Agentic RL 回放 → 多工具决策**，也可以运行以下命令。

```sh
python -m src.agent_rl.multitool demo --task anomaly --vessel 18393 --month 2019-09 --policy knn_replan
python -m src.agent_rl.multitool benchmark
```

### 低速占比选段

如果只能多查两三段记录，先看哪段最有助于确定答案？[实验说明](docs/agent-rl.md)介绍环境、按船划分、基线和[完整结果](docs/agent-rl-summary.csv)。允许补查三段时，Fitted Q、监督式排序和近邻重规划都能证明 **114/129** 题，顺序查为 107 题。只允许补查两段时，顺序查以 **65/129** 题领先这三种策略。实验在受控遮蔽的历史样本上训练查询策略，无需 LLM、API Key 或 GPU。

安装下方依赖后，运行 `python -m src.agent_rl demo --vessel 18335 --month 2019-04 --budget 3`，也可以直接进入 **AIS 轨迹分析 → Agentic RL 回放**。

## 各部分如何配合

用户先选择页面。知识问答、自然语言 AIS 查询和直接分析沿各自的路径执行。

<a href="docs/assets/overview.zh-CN.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview.zh-CN.dark.png">
  <img src="docs/assets/overview.zh-CN.png" alt="用户在 Streamlit 选择 RAG、AIS Agent 或直接分析。RAG 检索本地文本与向量；Agent 调用本地 AIS 工具并与配置的 LLM 交互；直接分析读取离线 CSV，并通过页面呈现地图、表格及报告代码。">
</picture>
</a>

*点击图片查看大图。*

- **RAG：** 海事文本与可选船只摘要 → 船号精确召回与余弦相似度检索 → 来源片段；配置 Key 后可生成回答。
- **AIS Agent：** 问题 → LLM 选择工具 → 本地查询或分析 → 工具结果回传模型 → 回答与工具记录。
- **直接分析：** 页面控件 → 本地计算 → 地图和表格。报告页面组装月度结果并提供文档下载。

CSV 和向量索引在本地；配置 LLM 后，问题、检索片段及工具结果可能发送给该服务。地图底图使用外部瓦片服务。

## 跟踪一次船只查询

配置 LLM 后，进入 **AIS 轨迹分析 → 自然语言查询**，选择这个示例：

```text
船 18330 的统计摘要
```

一条代表路径是调用 `vessel_summary`，参数为 `{"vessel_id": 18330}`。实际工具由模型选择；下图根据源码绘制，并非一次真实 API 调用的留档。

<a href="docs/assets/agent-query.zh-CN.png">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/agent-query.zh-CN.dark.png">
  <img src="docs/assets/agent-query.zh-CN.png" alt="查询页面把问题交给 AISAgent；LLM 请求 vessel_summary，Agent 通过 AISQuery 执行工具，将结构化结果回传模型，再向界面返回回答与工具调用记录。">
</picture>
</a>

*点击图片查看大图。*

展开 **查看 AI 调用的工具**，可检查工具名称、参数和结果预览。地图与完整文档下载使用独立的分析页面。

Agent 提供 **13 个工具**，最多执行 5 轮模型调用。每次先检查参数，首轮漏调工具时重试一次。最后一轮工具出错时会提示无法核实。只有定义类问题可走 `direct_answer`。按月工具同时接收 `year` 和 `month`，只统计月内采样点，跨月航次也只计算月内部分。

问“船 18330 在 2020-11、船 18331 在 2019-08 各有多少个轨迹点”时，Agent 只核对这两对，依次得到 **74、766**。独立列出两艘船和两个月时，默认核对四种组合。对能识别的轨迹点数、平均航速、低速点数等标量问题，[校验器](src/agent_evidence.py)直接用工具字段生成答案，并在 `evidence` 里标出来源调用编号。缺少对应指标时会提示无法核实。开放式分析和排名仍需对照工具记录核实。

## 快速开始

使用 Python 3.10+，并创建虚拟环境。Windows 建议采用纯 ASCII 项目路径或模型缓存路径。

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

要使用 AI 生成和自然语言 AIS 查询，按 [.env.example](.env.example) 填写 `.env`：

```dotenv
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
```

将 `LLM_API_KEY` 留空，可在初始化成功后直接进行 AIS 分析。自然语言 Agent 当前没有无 Key 的关键词查询降级。

```text
streamlit run app.py
```

默认本地地址为 `http://localhost:8501`。在 `.env` 设 `VTS_RETRIEVAL=lexical` 可直接使用本地字符 TF-IDF 检索，无需下载嵌入模型。默认 `auto` 会先尝试加载语义模型，加载失败时回退到本地文本检索。通过 `VTS_HF_CACHE_DIR` 指定可写目录。修改后请重启 Streamlit。

首次体验直接分析，可进入 **AIS 轨迹分析 → 轨迹地图可视化**，选择船 `18330`。更多场景见仓库的 [Demo 检查清单](docs/demo_checklist.md)；清单中的步骤不代表当前版本已经验证通过。

## RAG 与分析细节

船号直接匹配当前 CSV 生成的全期摘要。其他文档使用 CPU 嵌入模型或本地 TF-IDF 检索。侧边栏的 **导出船只摘要** 可将摘要另存到 `data/ais_knowledge/`。旧文件不会覆盖当前统计。项目目前未接入实时 AIS。

明确指定船号时按提问顺序精确匹配本地摘要。资料缺失或检索数不足以覆盖所有船号时会提示证据不足。概念问题检索本地资料，通用知识回答另行标注。

| 分析任务 | 方法 | 源码 |
|---|---|---|
| 航速异常 | 排除停泊段影响的 Z-score | [speed_anomaly.py](src/speed_anomaly.py) |
| 限制区域 | 矩形与圆形地理围栏 | [geo_fence.py](src/geo_fence.py) |
| 锚地 / 停泊聚类 | 使用 Haversine 距离的 DBSCAN | [stay_point_detection.py](src/stay_point_detection.py) |
| 航次识别 | 以持续低速区间作为分界 | [voyage_segmentation.py](src/voyage_segmentation.py) |

## 从哪里读代码

| 关注点 | 入口 |
|---|---|
| 导航与初始化 | [app.py](app.py)、[ui/ais_analysis_page.py](ui/ais_analysis_page.py) |
| LLM 工具循环 | [src/ais_agent.py](src/ais_agent.py) |
| RAG 与本地检索 | [src/rag_engine.py](src/rag_engine.py)、[src/vector_store.py](src/vector_store.py) |
| AIS 加载与统计 | [src/ais_loader.py](src/ais_loader.py)、[src/ais_query.py](src/ais_query.py) |
| 报告组装与导出 | [ui/report_page.py](ui/report_page.py)、[src/report_exporter.py](src/report_exporter.py) |

## 数据与适用范围

仓库中 100 个 CSV 对应船号 `18330–18429`，共 **131,907 条记录**，时间范围为 **2016-11-01 至 2020-11-01**。上述统计来自版本 `92312c4` 的实际文件。

加载器从当前 CSV 生成元数据，支持 UTF-8、GBK 和列名别名。有明确偏移量的时间统一转为 UTC，未注明时区的时间保留原钟面值。无效时间、位置、船号、航速或航向会计入过滤行数。月度统计按实际采样点从月初到次月初左闭右开计算。停泊率为点数占比，平均航向使用圆周均值，方向抵消时无定义。更换 CSV 后请点击 **重新加载 CSV 和知识库**。旧消息仍会显示，后续提问会使用本次加载后的对话。需要更新文本文件时再导出摘要。如需更新元数据快照，运行 `python -m src.scan_dataset`。

## 测试

[离线回归测试](docs/testing.md)独立读取原始 CSV 核对月度船数和轨迹点，覆盖工具参数、界面导航、报告导出、检索以及模型失败路径。

```text
python -m pip install -r requirements-test.txt
python -m pytest tests -q
```

这些检查不验证在线 LLM 回答、embedding 质量或首次模型下载。图稿维护方法见[图源与重新生成](docs/diagrams/README.md)。

## 当前限制

- 离线实验衡量查询选择和证据覆盖率。在线大模型回答质量、实时 AIS 接入和多智能体编排仍未评测。
- 风险评分、围栏和异常参数属于 Demo 规则，不能视为实际海事处置结论。

## License

代码采用 [MIT License](LICENSE)。AIS 数据和海事文本片段用于学习、研究与演示，复用仍须遵循原始提供方的授权条款。
