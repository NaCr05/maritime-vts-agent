# NOAA 全天数据与独立性

[主报告](README.md) · [每日源文件清单](dates.json) · [日历排除程序](calendar.py) · [入队与覆盖处理](../../src/agent_rl/coverage/data.py)

## 日期与来源

本轮直接读取 NOAA Office for Coastal Management 的 [2025 年](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/index.html)和 [2026 年](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html)日广播归档。每份文件是美国水域的 CSV.zst 全对象。与[前一轮](../spatial/SOURCES.md)的 BigRatz 清洗数据来自同一 AIS 系统。两种分发渠道的上游清洗可能影响空白分钟、船群密度和标签分布。不能把跨版本、跨日历的原始分数变化解释为模型改进。

| 阶段 | UTC 日期 | 可学习的部分 |
| --- | --- | --- |
| 覆盖修正 | 2025 年 1 月 14、3 月 12、5 月 10、7 月 18、8 月 4、9 月 17、10 月 11、12 月 14 日 | 条件校准函数 |
| 继承模型 | 2026 年 1 月 5 日至 3 月 11 日间原有的 22 天 | 保持原预测器、查询回复似然和旧对照不变 |
| 阈值校准 | 3 月 18、29 日和 4 月 10、24 日 | 全局和覆盖修正两套阈值 |
| 策略学习 | 5 月 4、19 日和 6 月 3、12 日 | 查询、等待和联合动作 |
| 验证 | 6 月 21、28 日 | 固定所有种子，核验账本与验收条件 |
| 独立盲测 | 7 月 3、12、20、29 日，8 月 5、14、22、31 日，9 月 3、12、20、29 日 | 仅评估 |

开发期允许重新使用旧研究日期，例如 4 月 24 日。冻结的预测器已经在 2026 年初训练过，2025 年部分仅用于回溯拟合校准修正。新盲测日期都晚于本轮全部训练和验证日期。以[上轮版本](https://github.com/NaCr05/maritime-vts-agent/tree/4a4117bfae54b570cbdfe9048e95442a652ded7c)为界，检查 99 次提交、1,622 个不同文件对象的日期、编号和对象校验值，包含旧的局部时段实验。12 天均未命中。这项审计只覆盖仓库可追溯记录。每月四天不能代表整个季度的交通构成。

30 份官方日文件共 7,979,299,842 字节。先用 HTTPS HEAD 固定长度、Azure 对象 MD5 和 ETag。分段下载使用 If-Match 和逐块 MD5，整文件重新核对发布方长度与 MD5，并在[开发清单](cases/dev/manifest.json)和[盲测清单](cases/blind/manifest.json)记录本地 SHA-256。允许在冻结前验证压缩文件，解码盲测记录要求提供[冻结清单](lock.json)的 SHA-256。日期有缺口时保留原样，全日缺失超过 30 分钟或有整小时缺失则终止。若有短缺口，同时按原分组汇总完整日，保留原先的身份历史。

## 标签与身份

- 只读取船舶标识、UTC 时间、经纬度和对地航速。检查日期和有效范围，同船同秒出现多条记录时全部丢弃，每分钟保留最后一份有效报告。沿用[原始入队规则](../../src/agent_rl/preference/ingest.py)和八个地区的边界。每艘船每天至多一次，以独立散列选定筛查起点，使用第一个满足条件的十分钟预热窗口。后续轨迹不影响入队。
- 预热后每十分钟决策一次，最多六个决策点。最后二十分钟有报告的分钟数小于五记为稀疏，至少五分钟航速低于一节记为慢速。稀疏可能由接收状况、船舶行为或数据处理引起。这里没有事故真值。
- 原模型的 22 个开发日从[已固定的清洗版](../belief/SOURCES.md)重建，两种到达模式下的 44 份匿名文件与原版逐字节一致。私有历史名单包含 25,865 个身份。在 2025 年八天的名单上合并原名单，然后依次追加本轮校准、学习、验证和盲测日。首见表示在已纳入研究的名单中首次入队。已见船继续参与查询和等待，按背景船次计分，可能跨日重复。
- 匿名编号、粗网格、相对时刻、分钟档位、评估分组和八项量化覆盖统计保存在仓库内。原始标识与名册只在仓库外临时使用。分组仅进入开发损失和离线评分。区域公告按原[时空模型](../spatial/MODEL.md)假设持续广播，不扣减主动查询配额。

## 从源文件重建

常规复跑直接读取仓库中的匿名数据。需要重建时，请在独立的完整克隆中使用下列命令。约 9.82 GB 的压缩数据之外还需要解析和输出空间。原始文件名为 `ais-YYYY-MM-DD.csv.zst`，下载脚本使用清单约束请求并复核摘要。使用旧开发集重建命令时，如已缓存可以追加 `--cache-only`。

```bash
python -m docs.coverage.calendar
scratch=$(mktemp -d)
python -m src.agent_rl.belief.data --stage dev --scratch "$scratch" --output "$scratch/reference"
python -m docs.coverage.download --scratch "$scratch"
mv docs/coverage/cases "$scratch/published"
python -m src.agent_rl.coverage.data --stage dev --scratch "$scratch"
lock=$(python -c 'from src.agent_rl.coverage.data import ROOT,digest; print(digest(ROOT/"lock.json"))')
python -m src.agent_rl.coverage.data --stage blind --scratch "$scratch" --lock-sha256 "$lock"
diff -rq "$scratch/published" docs/coverage/cases
```

核对完成后删除专用临时目录，其中包含原始文件和身份名单。官方对象更新会触发校验失败，禁止用新内容代替原对象继续标称同一实验。
