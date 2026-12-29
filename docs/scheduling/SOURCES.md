# 跨月 AIS 船流与身份复核

[NOAA 的 2026 年 AIS 元数据](https://www.fisheries.noaa.gov/inport/item/80362)列出美国海岸警卫队导航中心与 NOAA 海岸管理办公室为数据提供方。实验采用 [BigRatz 清洗版](https://huggingface.co/datasets/BigRatz/ais-2026-clean)的[固定版本美国每日 Parquet](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/1b24c8213765517918f8089015a19f05e36b11ba/clean/us)。每次提取只读船舶标识、UTC 时间、航速和经纬度五列。下载文件与缓存均须通过完整对象的 SHA-256 校验，摘要见[开发期数据代码](../../src/agent_rl/traffic/data.py)和[本轮数据代码](../../src/agent_rl/scheduling/data.py)。

## 四个阶段

| 阶段 | 2026 年 UTC 日期 | 用途 |
| --- | --- | --- |
| 训练 | 1 月 14、24 日，2 月 3、8、11、22 日 | 沿用监督预测器，训练调度策略 |
| 校准 | 3 月 3、21 日 | 确定监督分类阈值和同分处理规则 |
| 策略验证 | 3 月 22、23、25、26、27、28、29 日 | 检查候选调度策略是否满足预设风险约束，冻结回退决策 |
| 盲测 | 3 月 30、31 日，4 月 5、10、16、19、21、28 日，5 月 1、2 日 | 冻结后评估，覆盖七个工作日和三个周末日 |

**十个盲测日全部晚于本轮验证期。** 在[上轮发布版本](https://github.com/NaCr05/maritime-vts-agent/tree/5889acb52f8e5a0663b4d492bfa930e86072a35b)中，以下检索未发现这十个日期的明文引用，包括带常用分隔符及连续数字的日期。该检查的范围是仓库已记录的日期。这些日期早于上轮五月的盲测，属于本次新留出的历史记录。直接比较不同轮次的均值还会受到样本差异影响。

```bash
git grep -IlE '2026[-_/]?(03[-_/]?(30|31)|04[-_/]?(05|10|16|19|21|28)|05[-_/]?(01|02))' 5889acb52f8e5a0663b4d492bfa930e86072a35b --
```

3 月 25、29 日曾属于[早期全船流研究](../traffic/SOURCES.md)的盲测。本轮仅将它们用于策略验证。程序重建两日的完整船流，核对每个匿名窗口与原文件，再按新增的中间日期重算身份标志。前期研究中不属于本轮时间序列的日期不会加入身份排除表。

## 入队和计数

1. [历史重建](../../src/agent_rl/scheduling/history.py)逐日复核八个训练与校准日的原始文件、匿名窗口和[训练期掩码](../recurrent/cases/train_masks.json)。截至 3 月 21 日，私有身份并集有 17,733 个 MMSI，与[开发清单](../traffic/cases/dev.json)的数量和摘要一致。
2. [入队代码](../../src/agent_rl/preference/ingest.py)按同一套[分钟聚合规则](../../src/agent_rl/stream/prepare.py)处理每日数据，先去除无效值及同船同时间的冲突，再取各分钟的最后一条有效报告。从每船预先指定的筛查时段开始，选第一个有至少四分钟报告且最高航速达到两节的十分钟预热窗。按预热期最后一个位置检查区域。每船每天最多保留一个完整的 80 分钟窗口，后续缺报也保留。
3. 每日开始时，历史并集之外的身份计入未见组，其他入队记录计入背景组。两组共同竞争服务与等待名额，身份标志不进入调度决策。每天结束后将全部入队身份加入并集。此处首见仅指本轮所选日期及入队规则下的首次 MMSI 记录，无法保证物理船体唯一。
4. [验证清单](cases/gate.json)记录七天的逐日支持数和摘要。解码盲测日之前，程序核对[冻结配置](lock.json)、已选策略、验证窗口及私有身份表。[盲测清单](cases/blind.json)同时绑定冻结配置和验证清单。公开 CSV 仅包含按日匿名编号、四度网格、到达时段、离散航速序列和评分标志。
5. 同一天内的船舶、重复出现的背景身份和相近日期的接收条件可能相关。五月仅覆盖两日，本轮不能用于推断整个季节的表现。报告稀疏还可能来自接收覆盖变化。

## 从原始日文件重建

常规回放直接使用仓库中的匿名窗口。以下命令仅用于重新核验身份和数据来源。需要 25 个完整日文件，合计约 2.16 GB。请在仓库根目录的虚拟环境中执行，保留所有已发布的上游数据和权重。下载命令可追加 `--mirror`，两种来源使用相同文件摘要。

```bash
python -m pip install -r requirements-test.txt pyarrow
work=$(mktemp -d)
python -m src.agent_rl.scheduling.history --scratch "$work/raw"
python -m src.agent_rl.scheduling.data --stage gate --scratch "$work/raw" --output "$work/study/cases"
cp docs/scheduling/lock.json docs/scheduling/validation.csv "$work/study/"
cp -R docs/scheduling/weights "$work/study/"
python -m src.agent_rl.scheduling.data --stage blind --scratch "$work/raw" --output "$work/study/cases"
diff -ru docs/scheduling/cases "$work/study/cases"
```

工作目录含原始船舶标识和未匿名化数据。复核完成后请清理临时目录。
