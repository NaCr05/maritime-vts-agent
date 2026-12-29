# 跨月 AIS 盲测数据

[结果与复现](README.md) · [实验方法](METHOD.md) · [匿名样本](cases/) · [覆盖记录](cases/blind.json) · [冻结清单](lock.json)

## 从历史身份到新日期

历史部分采用[上一轮公开样本](../scheduling/SOURCES.md)，用 [BigRatz 固定版本美国 Parquet](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/1b24c8213765517918f8089015a19f05e36b11ba/clean/us)重新构建全部 25 天的入队身份并集。31,618 个历史身份与此前发布的摘要一致。重新训练、定阈值、更新调度和验证只使用历史数据。前一轮盲测结果已经公开，故这次只在新日期检验泛化。

本轮盲测直接读取 [NOAA 2026 AIS 索引](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html)中的 CSV.zst 日文件。[NOAA 元数据](https://www.fisheries.noaa.gov/inport/item/80362)列出数据提供方和原始字段。在本轮开始前的仓库数据清单中未发现这六个日期。屏蔽盲测内容直至模型、验证裁决与[源文件版本](../../src/agent_rl/nprank/source.py)全部固定。下载可提前缓存压缩字节，解码和入队前必须通过冻结校验。

| 2026 年日期 | 压缩前缀 MiB | 两次读取每分钟最少身份 | 新增记录比例 | 船舶分钟增减比例 | 入队 | 首见 | 背景 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [07-07](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-07-07.csv.zst) | 56 | 3,681 | 1.360% | 1.359% | 2,909 | 455 | 2,454 |
| [07-25](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-07-25.csv.zst) | 56 | 2,783 | 1.046% | 1.045% | 3,669 | 702 | 2,967 |
| [08-16](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-08-16.csv.zst) | 56 | 3,285 | 0.000% | 0.000% | 3,086 | 564 | 2,522 |
| [08-21](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-08-21.csv.zst) | 56 | 3,132 | 0.467% | 0.469% | 3,173 | 418 | 2,755 |
| [09-07](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-09-07.csv.zst) | 56 | 2,543 | 0.000% | 0.000% | 2,460 | 360 | 2,100 |
| [09-19](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-09-19.csv.zst) | 56 | 3,430 | 1.824% | 1.835% | 3,033 | 332 | 2,701 |

共 18,330 个入队船次，其中 2,831 个首见身份。按区域汇总为墨西哥湾 5,738、东海岸 4,559、太平洋沿岸 4,503、内陆 1,801、五大湖 1,349、加勒比海 217、夏威夷 163。

## 如何判断时段覆盖

1. 每个日文件从开头按 4 MiB 分块读取。核对 ETag、完整文件长度与服务端声明的整文件摘要，再逐块核对字节范围、长度和 MD5。只对实际读取的压缩前缀计算 SHA-256。完整日文件未全部下载。
2. [覆盖检查](../../src/agent_rl/exchange/ingest.py)从 56 MiB 开始，将当前前缀与少 12 MiB 的前缀比较。仅解码完整记录。两者在 01:00 到 03:30 UTC 的每分钟有效身份数必须同时达到 500 和各自中位数的 40%。最后半小时只作为覆盖缓冲。
3. 01:00 到 03:00 UTC 的新增记录比例以及增减船舶分钟数占比都不得超过 2%。分母分别为较长前缀的区间记录总数和有效船舶分钟总数。检查失败才扩展 16 MiB，最多 232 MiB。每次失败与原因均写入清单。该检查无法排除更晚到达的报告。
4. [提取器](../../src/agent_rl/nprank/data.py)按身份哈希从 01:00、01:10、01:20 选定起始点。每次检查十分钟的预热数据，至少四分钟有记录且至少一次达到两节才可入队，预热起点最晚 01:40。首次合格时的最后位置决定区域，不在预设范围内则排除。每个身份每天最多一个 80 分钟窗口。未来的慢速或稀疏标签不参与筛选。
5. 按日历顺序处理日期。历史已入队或在此前盲测日出现过的 MMSI 进入背景组，其余为未见组，当日处理完后更新身份并集。未见仅指这 25 个历史日和更早测试日的入队记录，无法保证物理船体唯一。原始标识只用于私有去重。公开样本保留当日匿名编号、四度网格、到达时段、离散航速序列和评分标志。

本轮入队集中于五个相邻时段，强烈挤占共享等待容量。开发期用清洗版全天数据，盲测用原始广播文件的两小时窗口，来源、清洗、时段和季节同时变化。只比较同批船流内的配对策略。无法由此推断全天服务效果、单独的季节效应或真实事故风险。

## 从原始数据复核

日常离线回放直接读仓库里的 CSV。需要重新审计来源时，在仓库根目录的虚拟环境执行以下命令。第一步可加 `--mirror`，两种下载方式核对相同的历史文件摘要。第二步会从 NOAA 读取盲测前缀，下载中断后可保留同一工作目录继续。临时目录包含未匿名化标识，使用完毕后请清理。

```bash
python -m pip install -r requirements-test.txt pyarrow
work=$(mktemp -d)
python -m src.agent_rl.nprank.history --scratch "$work/raw"
mkdir -p "$work/study"
cp docs/nprank/lock.json docs/nprank/validation.csv "$work/study/"
cp -R docs/nprank/weights "$work/study/"
python -m src.agent_rl.nprank.data --scratch "$work/raw" --sources "$work/sources" --output "$work/study/cases"
diff -ru docs/nprank/cases "$work/study/cases"
```
