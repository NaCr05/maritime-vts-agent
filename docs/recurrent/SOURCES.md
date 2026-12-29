# 七个新日期的选择与船舶身份复核

## 日文件

数据源为 [NOAA 2026 年全国 AIS 数据](https://www.fisheries.noaa.gov/inport/item/80362)的 [BigRatz 清洗版](https://huggingface.co/datasets/BigRatz/ais-2026-clean)，使用[固定版本的美国日文件](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/1b24c8213765517918f8089015a19f05e36b11ba/clean/us)。该版本覆盖 2026 年 1 月 1 日至 6 月 30 日。需要从原始日文件复建时，下载和缓存命中都必须通过完整 Parquet 的 SHA-256 核对。文件摘要分别列在[上轮数据代码](../../src/agent_rl/traffic/data.py)和[本轮数据代码](../../src/agent_rl/recurrent/data.py)中。

在[上轮发布版本](https://github.com/NaCr05/maritime-vts-agent/tree/1f4753fa1a7d3939c4ca83079928623ae68a70b7)中检索明确写出的日期，排除上轮最后一天 5 月 5 日及以前的所有日期，也排除仓库其他实验已列出的日期，包括只筛查过的日期。该版本余下的七个完整日全部纳入盲测。可以在仓库中运行以下命令核对这七个日期在此前文件中的出现情况，预期无匹配行。

```bash
git grep -IlE '2026[-_/]?05[-_/]?(07|08|11|12|14|15|18)' 1f4753fa1a7d3939c4ca83079928623ae68a70b7 --
```

| 阶段 | 2026 年 UTC 日期 | 用途 |
| --- | --- | --- |
| 训练 | 1 月 14、24 日，2 月 3、8、11、22 日 | 全部 32,788 船次参与调度，按此前训练日的入队记录划分首见和背景 |
| 验证 | 3 月 3、21 日 | 12,447 船次，沿用上轮 3,334 个首见身份的评分标志 |
| 历史排除 | 3 月 25、29 日，4 月 14、25 日，5 月 3、5 日 | 上轮 40,261 个盲测船次只用于核对历史记录与排除身份 |
| 新盲测 | 5 月 7、8、11、12、14、15、18 日 | 每个完整日均保留全部入队船。分开检查首次入队和重复出现的身份 |

七天均为星期一至星期五，跨度仅十二个自然日。不能据此判断周末或跨季节的表现。相近日的天气、港口活动、接收站覆盖和背景船可能相关。按日重采样仍受独立日期数量有限的影响。

## 身份、顺序与标签

入队规则沿用[全船流流程](../traffic/SOURCES.md)。每天每个身份最多一个窗口。预热筛查只看当时已经到达的数据，保留符合条件的所有候选，不用后续是否有报告或是否为正例筛选。真实船流限于所用区域和入队规则，查询故障和资源开销来自模拟。

1. 按日期从原始文件重建六个训练日，逐日与[上轮开发清单](../traffic/cases/dev.json)和匿名 CSV 比对。以每天开始前已见的候选 MMSI 为准，生成[训练掩码](cases/train_masks.json)。每串字符按该日 `case_id` 升序排列。1 表示首次入队，0 表示此前已入队。CSV 本身按到达时段和编号排列，因此加载时将掩码按编号映射回行，不能按文件行号直接拼接。
2. 第一个训练日 5,862 船次全部首见，后五日依次首见 2,759、1,938、1,382、1,207、1,251 个身份。总计 14,399 个首见身份和 18,389 个背景船次。验证日沿用原评分标志。首见与背景的划分可用于计算训练约束与评估，不应作为策略观测。
3. 复核两个验证日后，身份并集为 17,733。继续重建上轮六个盲测日，与[上轮盲测清单](../traffic/cases/blind.json)比对，最终并集 26,181 个身份。两次核对均要求所有匿名 CSV 与排序后的私有身份清单摘要一致。
4. 冻结模型并核验[开发清单](cases/dev.json)、掩码和排除表后，按 UTC 日期顺序解码七个新盲测日。首次入队的身份在后续日期归入背景。每次都把全部到达船舶加入调度台和后续排除表。逐日人数、已见身份数和文件摘要保存在[盲测清单](cases/blind.json)。

首见以这条全船流实验链中符合筛查条件的 MMSI 为准，不保证物理船体唯一，也不意味着该标识从未出现在其他独立研究或原始广播中。公开材料包含匿名窗口、掩码和摘要，原始身份仅用于私有复核。

## 从原始日文件重建

常规训练与回放可直接加载仓库材料。以下操作用于重新审计身份来源。需要 21 个日文件，原始输入约 1.86 GB。请在仓库根目录执行，保持上轮 `docs/traffic` 原位。可在每个调用 `recurrent.data` 的命令末尾加 `--mirror` 切换下载源，仍使用相同的摘要。

```bash
python -m pip install -r requirements-test.txt pyarrow
work=$(mktemp -d)
python -m src.agent_rl.recurrent.data --stage dev --scratch "$work/raw" --output "$work/study/cases"
python -m src.agent_rl.recurrent.data --stage history --scratch "$work/raw" --output "$work/study/cases"
cp docs/recurrent/lock.json "$work/study/"
cp -R docs/recurrent/weights "$work/study/"
python -m src.agent_rl.recurrent.data --stage blind --scratch "$work/raw" --output "$work/study/cases"
diff -ru docs/recurrent/cases "$work/study/cases"
```

开发阶段只需要六个训练日的原始文件。历史阶段恢复另外八个历史日的身份。盲测阶段核对冻结版本后才读取新日。工作目录包含未经匿名化的材料，验证完成后请清理。
