# 离线复现

普通复跑只读取仓库中的匿名窗口，不下载原始 AIS。请从仓库根目录执行。发布时使用 Python 3.12、NumPy 2.5.5。只有重建原始输入需要 PyArrow，发布使用 26.0.1。源代码和文本摘要统一换行。Windows 用户可在 Git Bash 执行以下命令。

## 复算报告

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests/test_event*.py -q
python -m docs.event.verify
python -m docs.event.calendar
```

[核验](verify.py)会检查冻结摘要、四个校准日、80 条策略更新轨迹、全部任务标签、每组查询额度、主检验独立统计和报告。附加 `--paths` 可重放全部验证和盲测动作。日历扫描需要非浅克隆。

## 从已冻结策略回放

```bash
out=$(mktemp -d)
python -m src.agent_rl.event.benchmark --output "$out/smoke" --smoke --workers 2
python -m docs.event.verify --results "$out/smoke" --smoke
python -m src.agent_rl.event.benchmark --output "$out/full" --workers 3
python -m docs.event.verify --results "$out/full"
```

快速模式仅重放两个开发验证日，一个训练种子和两条不同于验证的故障序列，重采样 100 次。完整模式保留每个任务与预算、日期、策略、训练种子、故障序列的计数。检查结果后可清理 `$out`。回放为每条实际执行路径独立核对账本，无训练随机性的基线跨训练种子复用。

## 从开发集重新学习

```bash
models=$(mktemp -d)
python -m src.agent_rl.event.risk --folder "$models"
python -m src.agent_rl.event.control --folder "$models"
python -m src.agent_rl.event.benchmark --folder "$models" --freeze --workers 2
diff "$models/lock.json" docs/event/lock.json
```

训练可按 `--task slow` 或 `--task sparse` 和 `--profile tight` 或 `--profile medium` 分为四次执行。写入全新目录以免改变发布版本。浮点库差异可能导致冻结摘要不同，需检查对应数值。检查后可清理 `$models`。冻结使用实际源文件、输入与验证结果，切勿手工编辑摘要或用盲测重选参数。

## 从官方源文件重建

仅在独立、干净的完整克隆中执行。会下载约 9.8 GB 的压缩数据，还需解析和输出空间。[日文件下载器](download.py)可跳过已验证的完整文件，旧开发集使用[既有清洗版](../belief/SOURCES.md)。本轮只需原有的开发日，不用上轮盲测文件。先把原匿名目录移到专用临时目录，全部一致后清除临时目录，其中包括原始船舶标识及去重名单。请勿提交这些私有中间文件。

```bash
set -eu
python -m pip install pyarrow==26.0.1
scratch=$(mktemp -d)
python -m src.agent_rl.belief.data --stage dev --scratch "$scratch" --output "$scratch/reference"
python -m docs.event.download --scratch "$scratch"
mv docs/coverage/cases/dev "$scratch/development"
python -m src.agent_rl.coverage.data --stage dev --scratch "$scratch"
diff -rq "$scratch/development" docs/coverage/cases/dev
mv docs/event/cases "$scratch/published"
lock=$(python -c 'from src.agent_rl.event.data import ROOT,digest; print(digest(ROOT/"lock.json"))')
python -m src.agent_rl.event.data --scratch "$scratch" --lock-sha256 "$lock" --workers 2
diff -rq "$scratch/published" docs/event/cases
python -m docs.event.verify
```
