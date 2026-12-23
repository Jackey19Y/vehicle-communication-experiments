# 备份范围与恢复

Git 保存本项目的代码、方案、实验记录、结果、报告、演示文稿与视频。SMARTS、Flow-Planner、SMART 通过 Git 子模块记录原始版本，首次克隆请加 `--recurse-submodules`，或在已有仓库执行 `git submodule update --init --recursive`。上游仓库需要仍可访问。

## 独立 Conda 环境

在项目根目录按需要运行以下脚本。锁定清单针对 Apple Silicon macOS，禁止覆盖已有环境。env 用于标准库通信实验，smarts 用于仿真、Flow-Planner 和 SMART。恢复需要网络，编译 torch-cluster 需要 Xcode Command Line Tools。两个 yml 记录包版本，优先使用脚本以便从指定的上游提交安装 SMARTS。尚未在全新机器验证全部依赖重建。

```bash
bash environment/restore.sh env
bash environment/restore.sh smarts
```

## 本地外部资源

下列原始资源不在 Git 内。换机器前应单独复制这些文件，并保留目录结构。不可仅凭仓库重建完整数据集。

- [Flow-Planner 权重来源](../v2v_smarts/flow/README.md) 对应 `v2v_smarts/flow/model.pth`。
- [SMART 的 Bosch 权重来源](../mdrive/DATA.md) 对应 `study/sources/bosch.ckpt`。
- [Waymo 单场景来源](../v2v_smarts/waymo/README.md) 对应 `v2v_smarts/waymo/motion_data_one_scenario.tfrecord`。复制后可运行下面的命令生成适配副本。已生成的场景文件与日志可能包含原机器的绝对路径。
- [nuScenes 下载页面](https://www.nuscenes.org/download) 提供 mini、trainval 元数据及 CAN bus。保留 `study/nuscenes/` 下的 `v1.0-mini.tgz`、`v1.0-trainval_meta.tgz`、`can_bus.zip`。恢复解压文件需要约 13 GB 可用空间，脚本先验证三个压缩包的 SHA-256。

```bash
shasum -a 256 -c environment/external.sha256
.conda-smarts/bin/python -B -c 'from pathlib import Path; from v2v_smarts.waymo.prepare import prepare; prepare(Path("v2v_smarts/waymo"))'
bash environment/restore-nuscenes.sh
```

清理前已核对原始压缩包与本机解压副本。仓库包含派生实验数据，分享前请核对相应的数据使用和分发条件。保留私有仓库设置。
