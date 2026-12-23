# nuPlan + SMART 分级下载与目录部署方案

本方案针对本机实测剩余磁盘空间（当前可用约 **`308 GB`**）与 [NUPLAN_PLAN.md](NUPLAN_PLAN.md) 的实验需求定制。

**最核心的省空间原则：全流程【绝对不要下载】任何 `sensor_blobs`（相机 `.jpg` 与激光雷达 `.pcd` 原始点云包）！**
无论是 `SMART` 词元仿真模型，还是 `IDM` / `PDM-Closed` / 分叉门控规划器，100% 仅使用 **矢量化 SQLite 轨迹数据库（`.db`）** 与 **高精语义地图（`maps`）**。跳过 `sensor_blobs` 可在 `mini` 阶段省下 `25+ GB`、在 `val` 阶段省下 **`1.5 TB` 以上**。

---

## 一、 分级下载预算（建议严格按 Tier 0 $\to$ Tier 1 $\to$ Tier 2 推进）

| 级别 | 下载内容 | 压缩包大小 | 解压后占用 | 支撑的实验模块 | 建议部署位置 |
| --- | --- | ---: | ---: | --- | --- |
| **Tier 0** | `SMART` 源码与词表 + Bosch 闭环权重 `bosch.ckpt` | `~200 MB` | `~250 MB` | `np0`、`np3`（平行车道 8 步闭环反事实） | 本机 `../study/` |
| **Tier 1** | **`nuplan-maps-v1.0.zip` + `nuplan-v1.1_mini.zip`（仅 `.db`）** | **`~3.5 GB`** | **`~9 GB`** | **`np1`–`np4` 全链路跑通与小样本实测** | **本机 `../study/nuplan/`（首选）** |
| **Tier 2** | `nuplan-v1.1_val.zip`（覆盖 `val14` 全部 1,118 个评测场景的 `.db`） | `~97 GB` | `~110 GB` | `val14` 大规模正式榜单扩展 | 解压后即删 `.zip`（或放服务器/外置盘） |

> **本机 `308 GB` 磁盘安全红线**：Tier 0 + Tier 1 合计仅占 **`~10 GB`**，本机毫无压力，足以跑通 `NUPLAN_PLAN.md` 的全部代码并拿到第一批真实人类 PIT 自相关与闭环规划结果。只有在 Tier 1 信号完全确认后才需下载 Tier 2；本机下载 Tier 2 时必须**解压完立刻删除 `97 GB` 的 `.zip` 原包**，避免峰值占用超过 `210 GB`。

---

## 二、 标准目录结构约定（一次对齐 `mdrive` 与 `nuplan-devkit`）

按 [DATA.md](../DATA.md) 既有约定，所有大型外部资产统一放在工作区根目录下的 `study/`（即 `/Users/dukangshao/Documents/车辆通信实验/study`，不污染 `mdrive` 校验清单）：

```text
/Users/dukangshao/Documents/车辆通信实验/
├── mdrive/                                      # 当前研究工作区（保持纯净）
└── study/                                       # MDRIVE_ASSETS 默认指向此处
    ├── SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36/
    │   └── smart/tokens/
    │       ├── cluster_frame_5_2048.pkl         # 2048 轨迹词表（需过 SHA-256）
    │       └── map_traj_token5.pkl              # 地图词表（需过 SHA-256）
    ├── sources/
    │   └── bosch.ckpt                           # Bosch epoch=07_1180.ckpt（需过 SHA-256）
    ├── interactive-closed-loop/                 # Bosch nuPlan + SMART 闭环评测仓库
    └── nuplan/
        ├── exp/                                 # NUPLAN_EXP_ROOT（实验输出缓存）
        └── dataset/                             # NUPLAN_DATA_ROOT
            ├── maps/                            # NUPLAN_MAPS_ROOT
            │   ├── nuplan-maps-v1.0.json
            │   ├── sg-one-north/
            │   ├── us-ma-boston/
            │   ├── us-nv-las-vegas-strip/
            │   └── us-pa-pittsburgh-hazelwood/
            └── nuplan-v1.1/
                ├── splits/
                │   ├── mini/                    # 存放 64 个 mini *.db 文件
                │   └── val/                     # （Tier 2 可选）存放 val *.db 文件
                └── sensor_blobs/                # 仅建空目录占位，不下载内容！
```

---

## 三、 下载渠道与具体执行步骤

### 步骤 1：准备目录与断点续传工具
推荐使用 `aria2c`（多线程断点续传）或 `curl -C -` / HuggingFace CLI（国内网络可配 `HF_ENDPOINT=https://hf-mirror.com`）：

```bash
mkdir -p /Users/dukangshao/Documents/车辆通信实验/study/sources
mkdir -p /Users/dukangshao/Documents/车辆通信实验/study/nuplan/exp
mkdir -p /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/maps
mkdir -p /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/nuplan-v1.1/splits/mini
mkdir -p /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/nuplan-v1.1/sensor_blobs
```

---

### 步骤 2：下载 Tier 0（`SMART` 固化版本 + Bosch `nuPlan` 闭环权重）
必须严格使用 [experiments/smart.py](../experiments/smart.py) 锁定的提交哈希，确保词表与权重 100% 匹配：

1. **`SMART` 指定版本（含 `smart/tokens/*.pkl`）**：
   ```bash
   cd /Users/dukangshao/Documents/车辆通信实验/study
   git clone https://github.com/rainmaker22/SMART.git SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36
   cd SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36
   git checkout 42e658542b03dd14e1c36c63e214994e4b8c7b36
   ```
   *(注：若词表文件受 Git LFS 管理，确认执行 `git lfs pull` 拉取真文件而非百字节指针文件。)*

2. **Bosch `interactive-closed-loop` 仓库与 `epoch=07_1180.ckpt`**：
   ```bash
   cd /Users/dukangshao/Documents/车辆通信实验/study
   git clone https://github.com/boschresearch/interactive-closed-loop.git
   cd interactive-closed-loop
   git checkout 1092c1ad0005e667e12f631b435d49cb8f80c704
   ```
   按该仓库 `checkpoint/` 说明获取 `epoch=07_1180.ckpt` 并另存为 `study/sources/bosch.ckpt`。

3. **Tier 0 完整性硬校验（哈希必须一字不差）**：
   ```bash
   cd /Users/dukangshao/Documents/车辆通信实验/study
   shasum -a 256 sources/bosch.ckpt \
     SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36/smart/tokens/cluster_frame_5_2048.pkl \
     SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36/smart/tokens/map_traj_token5.pkl
   ```
   核对输出前缀应依次为：
   - `bosch.ckpt`: `7c58228dd2cca3b6...`
   - `cluster_frame_5_2048.pkl`: `90f727d4753e576b...`
   - `map_traj_token5.pkl`: `efc4aa79d57cd60a...`

---

### 步骤 3：下载 Tier 1（`nuplan-maps-v1.0` + `nuplan-v1.1_mini`）

提供 **三条互补下载通道**（任选其一，国内网络优先选通道 B 或 C）：

- **通道 A（官方直链 / Motional 门户，推荐有稳定国际网络时使用）**
  1. 访问官方门户 `https://www.nuscenes.org/nuplan` 注册账号并同意非商业学术许可协议；
  2. 在 Downloads 页面仅勾选下载两个包（**切勿勾选 `camera` 或 `lidar` 包**）：
     - `nuplan-maps-v1.0.zip`（约 `1.0 GB`）
     - `nuplan-v1.1_mini.zip`（约 `2.5 GB`）
     *(若官方 CloudFront 公开链接可用，也可在同意条款后用 `aria2c -x 16 -s 16 -c` 拉取对应签名 URL。)*

- **通道 B（OpenDataLab 国内学术加速源，适合国内直连高速拉取）**
  1. 登录 `https://opendatalab.com` 搜索 **`nuPlan-v1.1`**；
  2. 安装 CLI：`pip install openxlab`（或 `odl`），登录后仅指定下载 `nuplan-maps-v1.0.zip` 与 `nuplan-v1.1_mini.zip` 两个分卷文件，不拉取全集。

- **通道 C（Hugging Face 社区镜像 + `hf-mirror` 加速）**
  在终端配好 `export HF_ENDPOINT=https://hf-mirror.com` 后，用 `huggingface-cli download` 按文件名过滤仅拉取地图包与 `mini` 数据库分卷（如社区镜像仓 `pengxiang/nuplan_maps`、`kesai-labs/nuPlan` 中的对应 `.zip` 或 `mini/*.db`），不拉取整仓。

---

### 步骤 4：避开 `nuPlan` 解压最常见的两个“目录层级坑”

90% 的 `nuplan-devkit` 初次报错（`Map not found` / `No log db found`）都是解压多套了一层目录导致的。解压时务必执行以下展平核查：

1. **解压地图包**：
   解压 `nuplan-maps-v1.0.zip` 后，确保 `nuplan-maps-v1.0.json` 与 4 个城市文件夹**直接位于 `dataset/maps/` 下**（若解压出了 `maps/maps/...` 或 `nuplan-maps-v1.0/...`，将其上移一层）：
   ```bash
   ls /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/maps/nuplan-maps-v1.0.json
   ```
2. **解压 `mini` 日志数据库**：
   官方 `nuplan-v1.1_mini.zip` 解压后内部路径通常为 `data/cache/mini/*.db`。需将全部 `.db` 文件移至 `splits/mini/` 下：
   ```bash
   # 解压到临时目录后移动全部 .db
   mv /path/to/unzipped/data/cache/mini/*.db \
      /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/nuplan-v1.1/splits/mini/
   ls /Users/dukangshao/Documents/车辆通信实验/study/nuplan/dataset/nuplan-v1.1/splits/mini/*.db | wc -l
   # 正常应输出 64 个 .db 文件
   ```

---

### 步骤 5：（后续按需）Tier 2 `val14` 的两种低占用扩容法

等 Tier 1 上的 `np1`–`np4` 全部跑通并验证有效后，如需扩展到 `val14`（1,118 个场景）：
- **方式一（按需抽取 `.db`，仅占 `~20 GB`）**：先读取 `interactive-closed-loop` 仓库中 `val14`（或变道/汇入交互场景 YAML 清单）实际引用的 `log_names` 列表；若从拆包镜像源（HuggingFace / S3 单文件源）拉取，只下载清单中命中的几十个 `.db` 文件，无需拉齐全部 `val` 集。
- **方式二（完整 `nuplan-v1.1_val.zip`）**：若整包下载 `nuplan-v1.1_val.zip`（`~97 GB`），解压将 `.db` 移入 `splits/val/` 后立即删除 `.zip` 原包，最终稳态占用约 `110 GB`（或直接挂载外置高速 SSD / 放在 Linux 服务器跑全量 `val14`）。

---

## 四、 Python 运行环境隔离建议（避开 Mac 依赖冲突）

`SMART`（依赖新版 PyTorch 2.x + PyG）与官方老版 `nuplan-devkit`（常锁死 Python 3.9 + 旧版 `shapely==1.8.5` / `ray`）在同一虚拟环境内极易冲突，建议分两步配置：

1. **轻量主环境（先跑通 `np0`–`np3`，推荐 Python 3.11 / Mac 原生 `arm64`）**：
   - 仅安装 `torch`、`torch-geometric`、`torch-cluster`、`easydict`、`numpy`、`scipy`；
   - `nuPlan` 的 `.db` 日志与 `.gpkg` 地图本质上都是标准 **SQLite3 数据库**！`np1`（人类 PIT 持久度与 Voronoi 死区）、`np2`（4 秒多步拟真度）、`np3`（反事实双胞胎提取）可直接用 Python 内置 `sqlite3` 读取车辆轨迹与车道多边形喂给 `SMARTDecoder`，**零 `nuplan-devkit` 依赖冲突、启动速度毫秒级**。
2. **完整 `nuplan-devkit` 评测环境（仅 `np4` 跑官方 `PDM-Closed` / CLS 综合分时使用）**：
   - 按 Bosch `interactive-closed-loop` 的 `environment.yml` 单独建一个 `conda` 环境（若在 Apple Silicon Mac 上遇到 `ray` 或旧版 `shapely` 轮子缺失，在 Linux 服务器或 `CONDA_SUBDIR=osx-64` 下创建最稳），导入以下环境变量即可启动：
     ```bash
     export MDRIVE_ASSETS="/Users/dukangshao/Documents/车辆通信实验/study"
     export NUPLAN_DATA_ROOT="$MDRIVE_ASSETS/nuplan/dataset"
     export NUPLAN_MAPS_ROOT="$MDRIVE_ASSETS/nuplan/dataset/maps"
     export NUPLAN_EXP_ROOT="$MDRIVE_ASSETS/nuplan/exp"
     ```

---

## 五、 全部就绪后的 10 秒验收清单

下载部署完成后，依次确认以下 3 条命令全部通过，即可正式启动 `NUPLAN_PLAN.md`：
1. `cd mdrive && python experiments/smart.py` $\implies$ 输出 `Strict state dict: 818 entries; A/A matched`（证明 Tier 0 的 `SMART` 权重与词表哈希 100% 就位）；
2. `ls $NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json` $\implies$ 文件存在且同级含 4 个城市目录；
3. `sqlite3 $(ls $NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini/*.db | head -n 1) "SELECT count(*) FROM scene;"` $\implies$ 正常返回正整数场景数（证明 SQLite 日志库完好可读）。
