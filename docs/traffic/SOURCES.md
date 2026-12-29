# 全船流的来源、入队与评分

[NOAA 2026 年 AIS 元数据](https://www.fisheries.noaa.gov/inport/item/80362)列出的数据提供方为美国海岸警卫队导航中心与 NOAA 海岸管理办公室。本实验从 [BigRatz 的清洗数据集](https://huggingface.co/datasets/BigRatz/ais-2026-clean) 读取其 [固定版本的美国每日 Parquet 文件](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/1b24c8213765517918f8089015a19f05e36b11ba/clean/us)。仅读取船舶标识、UTC 时间、航速、经纬度五列。下载和缓存命中时都比对[固定的 14 个文件摘要](../../src/agent_rl/traffic/data.py)。第三方清洗、接收站覆盖和报告缺失均会影响样本。

| 分组 | 2026 年 UTC 日期 | 哪些船参与评价 |
| --- | --- | --- |
| 训练 | 1 月 14、24 日，2 月 3、8、11、22 日 | 全部入队，可跨日重复 |
| 验证 | 3 月 3、21 日 | 排除已在训练或更早验证日入队的身份 |
| 盲测 | 3 月 25、29 日，4 月 14、25 日，5 月 3、5 日 | 排除已在训练、验证或更早盲测日入队的身份 |

六个盲测日期均晚于验证，每月含一个工作日和一个周末日。开发日期在之前的独立研究中使用过，本轮从日文件重新生成完整候选。这里的未见身份以本轮入队的 MMSI 为准。它不说明该船从未出现在其他数据集，也不能保证一个 MMSI 永远对应同一船体。

## “全船流”的范围

沿用[等额偏好研究的入队逻辑](../../src/agent_rl/preference/ingest.py)与[分钟聚合规则](../../src/agent_rl/stream/prepare.py)。每艘船每天最多入队一次。去除无效值和同船同时间冲突后，每分钟取最后一条有效记录。日期和船舶标识的固定散列为每艘船选定当天首个筛查时点，范围为 UTC 01:00 到 20:30。自该时点起，取第一个至少四分钟有报告且最高航速达到两节的十分钟预热窗。当天最晚可从 22:40 开始预热，确保整个 80 分钟窗口落在同一个 UTC 日内。用预热期最后一个位置判定是否落在研究区域，拒收后不按后续位置复选。

完整保留所有这些合格船舶，重复身份占用相同的调度资源。身份掩码只影响汇总指标，不能用于确定到达顺序、队列优先级或动作。没有按未来报告、标签或调度效果选择样本。结果适用于该筛查流程覆盖的船流，未覆盖所有原始广播或全部海上活动。

## 复建和复核

原始 Parquet 和身份表只保存在临时目录。公开 CSV 仅有按日分配的匿名编号、四度网格、预热结束的 UTC 十分钟时段、80 个离散分钟航速符号和评分标志。航速按 1、2、3、8 节切成五档，缺失记为点号。每个日期的录取、重复、评分数量和输入输出摘要见[开发清单](cases/dev.json)与[盲测清单](cases/blind.json)。开发阶段导出临时身份并集。盲测阶段在解析新日期之前校验模型锁、开发清单、每个开发日和私有身份表。每次用所有入队身份更新并集。

以下命令从仓库根目录执行，另需实验的常规依赖。原始输入约 1.2 GB。保留同一临时目录和冻结版本，避免覆盖已有文件。可在两次构建命令中均追加 `--mirror` 从镜像下载，摘要检查相同。

```bash
python -m pip install pyarrow
work=$(mktemp -d)
python -m src.agent_rl.traffic.data --stage dev --scratch "$work/raw" --output "$work/study/cases"
cp docs/traffic/lock.json "$work/study/"
cp -R docs/traffic/weights "$work/study/"
python -m src.agent_rl.traffic.data --stage blind --scratch "$work/raw" --output "$work/study/cases"
diff -ru docs/traffic/cases "$work/study/cases"
```
