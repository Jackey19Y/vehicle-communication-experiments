# 车辆通信与自动驾驶仿真实验

本仓库保留原始三车通信实验和后续的 SMARTS、Flow-Planner、SMART 研究记录。首次使用请先看[环境和外部资源恢复说明](environment/README.md)。克隆时加 `--recurse-submodules`。原始 nuScenes 压缩包、预训练模型权重、Waymo 原始样本和本机 Conda 环境未提交到 Git。

- [SMARTS 实施记录](v2v_smarts/实施记录.md) 和 [Waymo 单场景回放](v2v_smarts/waymo/README.md)
- [Flow-Planner 适配](v2v_smarts/flow/SMARTS_DIRECT.md)、[ABC 对照视频](results_bypass/direct_20261221_161810/FlowPlanner.mp4) 和 [F3 对照实验](results_bypass/no_f3_20261222_0913/README.md)
- [行人与车辆交互](v2v_smarts/vru/README.md)、[M-Drive](mdrive/README.md) 和 [nuScenes 转向实验](study/nuscenes/turn_experiment/README.md)

## 三车制动预警通信实验

本机项目位于 `/Users/dukangshao/Documents/车辆通信实验`。实验只用Python标准库，适合macOS和Linux，不用服务器、GPU、SUMO或外部网络。已在本机用Conda前缀环境 `.conda-env` 和Python 3.12.16运行。该环境直接使用本机缓存中已有的安装包创建，和代码分开放置，压缩包不含环境。

## 运行与清理

在Mac终端执行下列命令，或双击项目里的run.command。启动器只调用项目环境，找不到它会停止。默认重写results内同名输出。

```sh
cd "/Users/dukangshao/Documents/车辆通信实验"
./run.command
open results/V2V-report.html
```

换种子、增加轮数并保留原结果，或运行8项测试。

```sh
./run.command --seed 142 --runs 1000 --out results-new
.conda-env/bin/python -I -B test_experiment.py
```

没有激活环境的必要。若需交互使用，在项目目录执行 `conda activate "$PWD/.conda-env"`，用完执行 `conda deactivate`。按路径创建的环境可能不显示在具名环境列表，可用 `conda list -p "$PWD/.conda-env"` 查看。

**仅删除环境，保留代码和结果**。先退出手动激活的项目环境，再在项目目录运行下面的命令。已在独立临时副本验证删除操作。若要彻底清理，确认不需保留结果后再把整个“车辆通信实验”目录移至废纸篓。

```sh
conda env remove --prefix "$PWD/.conda-env"
```

**删除后重建或在其他设备解压运行**。在有可用Conda软件源的情况下，在包含experiment.py的目录执行以下命令。重建可能需要联网。若解压后启动器没有可执行权限，可使用 `zsh run.command`。

```sh
conda create --prefix "$PWD/.conda-env" --no-default-packages python=3.12 -y
zsh run.command
```

## 本次验证的问题

车队中A为头车，B为中间车，C为尾车。A与C不能直接通信。A急刹后，B能否在自己开始刹车前把消息转给C？丢包或过期时，后车能否继续依靠本地感知？

- 单个Python进程，3个车辆状态对象，每条相邻链路用一对Unix域数据报套接字。未被模型丢弃的每个数据报都调用send和recv并逐字节校验。模拟时钟控制消息对车辆可见的时刻。没有开放端口，没有连接外部车辆。
- 载荷为10字节，按网络字节序依次编码版本、制动类型、源车编号、序号、原始采样时刻和跳数。B只转发通过校验的消息，保留原始时间戳。每次更新独立计龄。接收端丢弃超过300 ms的消息、重复序号和旧序号。
- 单车道长直路，车长4.5 m，初速18 m/s，初始净距18 m。步长0.05 s，共7秒，A在第1秒以6 m/s²制动至停。后车在前车制动后0.80 s按本地规则制动，或在收到预警后0.25 s制动，取较早者。每辆车制动强度相同。没有驾驶模型训练、换道、误报或无线竞争。
- 默认按100个种子（42至141）运行每组。两组弱网使用配对种子，每跳独立丢包30%，额外延迟为50、100或150 ms等概率取值。其余组是确定性对照，重复运行不会增加统计证据。除单发组外A每100 ms更新一次，共5次。正常链路每跳50 ms，过期组每跳200 ms，全丢包组在第一跳就全部丢弃。
- 推荐先比较one与relay，两组B都在A刹车后0.30 s制动。仅增加B转发，C从1.10 s提前到0.35 s。比较off与relay时，B自身的反应也发生了变化。弱网下要同时看采用比例和发送成本，不能把97/100轮采用预警当成单个包的成功率。
- 净距是两车车身间隙。相同初速和制动强度下，若后车开始制动更晚，停车净距等于初始净距减去初速与两车制动时差的乘积。因此净距变化是时差的运动学结果。这项实验只验证消息传递与决策联动，无法推出真实道路安全收益。若要接入此前的驾驶模型，可先替换Car.request对应的固定反应规则，保留通信对照。

## 输出目录

| 文件 | 内容 |
| --- | --- |
| V2V-report.html | 离线图文摘要，可用浏览器打开 |
| summary.csv | 各组均值，以及C收到和采用有效预警的轮数 |
| trials.csv | 每轮制动延迟、触发来源、净距和消息计数 |
| packets.csv | 所有发送尝试，包括丢包、接收、过期和原始采样时刻 |
| trajectories.csv | 每组首个种子的逐步位置、速度、制动状态和净距 |
| sensitivity.csv | 本地反应时间为0.25、0.40、0.60、0.80秒时的对照 |

轨迹和消息时间戳从仿真开始计时。B_delay_s、C_delay_s、C_first_rx_s从A开始制动计时。attempts为尝试发送数，datagrams为实际经过套接字的数据报数，含后来被判过期的数据报。accepted表示通过时效和序号检查，是否实际采用以C_source为准。程序按固定场景生成报告，修改动力学和链路参数时也应更新report.py中的说明文字。
