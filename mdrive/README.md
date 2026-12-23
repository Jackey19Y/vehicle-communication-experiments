# M-Drive World 研究工作区

最新迭代见 [Q1 宽动作复核](report/WIDE.md) 和 [检验方案](report/WIDE_PLAN.md)。新增入口使用 Python 3.12 标准库与 C++17 编译器，运行时在临时目录编译，含编译限时 9 秒。可在本目录单独运行 `../.conda-env/bin/python run_small.py wide_check` 核查旧表、反例和历史信息。其他单项为 `wide_fixed`、`wide_random`、`wide_ar`、`wide_switch`，分别对应报告的四行。每次只选一项。旧快照校验清单留在 `report/SHA256SUMS.original`。

迁移后在「车辆通信实验」目录下保留整个 `mdrive` 文件夹。直接在本地 Codex 里打开 `mdrive`，请它先读 [研究交接](report/HANDOFF.md) 和 [原始 V4.2](report/M-Drive-V4.2.txt)。交接记录概括了研究目标、最近的推导、反例和下一步。这是一份工作快照，尚未完成正式投稿论文。

## 只查看已有结果

无需装 Python。先看 `results/actions.json` 的连续动作界、`results/audit.json` 的数值复核，以及 `results/paired.json` 的参数区间和上界。所有路径以本目录为根。完整文件校验在更改或重跑前做一次。

```bash
cd mdrive
shasum -a 256 -c SHA256SUMS
```

## 在 Mac 上继续开发

Linux 的虚拟环境无法直接复用。下面命令需要本机已有 Python 3.12，安装步骤会联网。仅阅读代码或已有结果可以跳过。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

可选的单项检查用 `python run_small.py verify`。每次仅启动一个实验，含导入限时 9 秒。在不同硬件上可能超时。各脚本会在 results 中写入同名或对应结果，保留原压缩包可恢复初始版本。构建上界用 main，核查现有上界用 verify，核查连续动作下界用 actions，查看前车遮蔽例子用 witness。不要自动串跑。其他入口见 run_small.py。

## 目录

- `report/` 保存原始提案、研究交接、来源索引。
- `src/` 是模型、反例构造和统计界。`experiments/` 是运行入口和早期方案。
- `results/` 保存已得结果。`tmp/` 是中间数值文件，不能作为新版结论。
- 仅 SMART 重推理或重新提取原始 HEE 数据需要额外资源，见 [数据说明](DATA.md)。默认依赖足以执行核心数值核查。
