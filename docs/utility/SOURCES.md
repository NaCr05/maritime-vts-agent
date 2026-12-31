# 独立日期与同源复现

[研究结果](README.md) · [冻结清单](lock.json) · [新日期摘要](dates.json) · [开发日清单](../belief/cases/dev.json) · [独立盲测清单](cases/blind.json)

本轮继续使用 [NOAA MarineCadastre AIS 的美国水域清洗版](https://huggingface.co/datasets/BigRatz/ais-2026-clean)。[NOAA 数据说明](https://www.fisheries.noaa.gov/inport/item/80362)列出来源和用途。使用的是 [BigRatz 固定版本的日文件](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/1b24c8213765517918f8089015a19f05e36b11ba/clean/us)。该版本的美国日文件覆盖 2026 年上半年。30 份 Parquet 共 2,515,042,818 字节，含 232,429,408 条清洗后记录。传输通过镜像完成，慢文件按区间补齐后仍逐文件核对固定版本的完整 SHA-256 与长度。

## 时间顺序

| 阶段 | 2026 年 UTC 日期 | 用途 |
| --- | --- | --- |
| 训练 | 1 月 5、9、14、18、21、24、28 日，2 月 3、8、11、14 日 | 训练两版 Transformer，上轮 GRU 和回复似然也只用这些日期 |
| 校准 | 2 月 18、22、25、28 日 | 拟合各终止模型的阈值 |
| 策略学习 | 3 月 1、3、5、7 日 | 分别训练五个随机种子 |
| 验证 | 3 月 9、10、11 日 | 两条故障序列，保留所有策略 |
| 独立盲测 | 3 月 12、14、17、18 日，4 月 4、11、20、30 日 | 冻结后才解码，三条故障序列 |
| 旧问题复查 | 3 月 13、16、19、20 日，4 月 2、8、17、24 日 | 只重放上轮已公开的匿名数据，不进入上述 30 个原始日文件、训练过程或独立成绩 |

新增八天在[实验前的项目版本](https://github.com/NaCr05/maritime-vts-agent/tree/f1b6ab2a78182e6132de891163146cb82524d8dd)中无使用记录，已排除旧实验清单中出现过的日期、日文件摘要和匿名编号。新日期全部晚于本轮开发期。新旧盲测日期在日历上相互穿插。旧盲测没有加入本轮身份排除表，不能把这两轮的身份视为完全独立的物理船舶。研究约束与模型设计参考了前一轮暴露的问题。

22 个开发日从原始文件重新提取，44 份 CSV 和开发清单逐字节复核，恢复 25,865 个历史入队身份。训练用 62,121 个全天分散窗口和 24,245 个集中到达窗口，两种模式有重叠。八个盲测日文件共 678,255,229 字节。首次解码前已锁定日期、权重、校准、策略、验证结果、比较方法和验收条件。[解码前清单](lock-predecode.json)的 SHA-256 为 `a1275fe1d35bf5061bdf23632d0a7503d06ddbf06df1aac2665ff09e81964cb1`。

因集中到达样本的[缺失分母](METHOD.md#集中到达的缺失分母)，新增双日组汇总并重新生成[回放清单](lock.json)。重建命令使用此版本。两批提取的 16 个匿名 CSV 完全一致，清单仅更新了冻结文件摘要。

## 船流与身份

[提取程序](../../src/agent_rl/utility/data.py)复用[上轮预处理](../belief/SOURCES.md)。过滤无效值和同一身份同一时刻的冲突报告，按分钟取最后一次有效报告，核对每天 1,440 分钟均有有效记录。全天场景按日期和身份把预热起点分散在 01:00 至 20:30 UTC，若未满足资格则按十分钟间隔继续筛查，最晚 22:40。集中模式从 01:00、01:10、01:20 选择起点，最晚 01:40。全天指覆盖完整的日文件，入队时刻是观测窗口的起点，不能解释为实际到港。

两种场景的入队资格均只看预热十分钟，要求至少四分钟有记录且至少一次达到两节。网格取预热内最后一次有效位置。每个日文件先按截至前一天的同一身份集合分配两种模式的首见标记，再把当天入队的并集加入历史。判定首见与否不影响获得服务的资格。公开记录仅含日内匿名编号、四度网格、入队时段、离散航速序列和评分标记。

| 日期 | 全天船次 | 全天首见 | 集中船次 | 集中首见 | 同日重叠船次 | 新增身份并集 | 每分钟最少身份 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-03-12 | 5,710 | 247 | 2,217 | 20 | 1,755 | 255 | 195 |
| 2026-03-14 | 6,362 | 604 | 2,442 | 80 | 1,962 | 640 | 2,449 |
| 2026-03-17 | 5,771 | 365 | 1,962 | 109 | 1,557 | 411 | 1,757 |
| 2026-03-18 | 6,007 | 302 | 2,191 | 17 | 1,811 | 307 | 2,463 |
| 2026-04-04 | 6,307 | 1,141 | 2,244 | 227 | 1,714 | 1,223 | 2,328 |
| 2026-04-11 | 6,635 | 984 | 2,297 | 200 | 1,754 | 1,070 | 821 |
| 2026-04-20 | 6,434 | 836 | 1,964 | 200 | 1,503 | 927 | 2,245 |
| 2026-04-30 | 7,383 | 1,106 | 2,942 | 294 | 2,337 | 1,217 | 1,013 |
| 合计 | 50,609 | 5,585 | 18,259 | 1,147 | 14,393 | 6,050 | 195 |

每天各列的身份可能重叠。合计行最后一列为八天最低值。地理和时间覆盖不保证每艘船有连续报告，报告稀疏也可能反映接收条件。

## 从原始日文件重建

常规复查仅需仓库内的 CSV。若要独立复核身份排除，在仓库根目录、独立的 Python 环境中执行以下命令。原始数据和身份名单只留在仓库外的临时目录。下载时也可将 `--mirror` 去掉，或把预先核验的日文件放入 raw 目录并给开发提取程序使用 `--cache-only`。

```bash
python -m pip install -r requirements-test.txt pyarrow
work=$(mktemp -d)
python -m src.agent_rl.belief.data --stage dev --scratch "$work/raw" --output "$work/dev" --mirror
cmp "$work/dev/dev.json" docs/belief/cases/dev.json
python - "$work/raw" <<'PY'
from pathlib import Path
import sys
from src.agent_rl.hierarchical.prepare import obtain
from src.agent_rl.utility.data import PINS, source
for d, (sha, size) in PINS.items():
    name = f"ais-{d}.parquet"
    path = obtain(Path(sys.argv[1]), name, source.BASE + name, sha)
    assert path.stat().st_size == size
PY
lock=$(python -c "from src.agent_rl.concurrent.data import digest; print(digest('docs/utility/lock.json'))")
python -m src.agent_rl.utility.data --scratch "$work/raw" --lock-sha256 "$lock" --output "$work/heldout"
diff -ru docs/utility/cases "$work/heldout"
```
