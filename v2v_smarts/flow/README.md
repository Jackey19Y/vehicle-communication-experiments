# Flow-Planner 与 SMARTS 接口

在本机项目根目录执行 `./v2v_smarts/flow/run.command`，将生成 results_flow 下的新批次。再执行 `.conda-smarts/bin/python -B v2v_smarts/flow/review.py results_flow/20261221_105302`，将命令末尾改成新批次目录，复核后重绘特定工况视频。review.py 包含本次基准接触时刻的回归断言，参数变化需要重审。运行依赖本地 SUMO、TraCI 和 macOS 字体。仅做模型推理，未训练。

[首批报告](../../results_flow/20261221_105302/README.md)

## 来源与运行记录

- 依据本地 Flow Planner 实验设计确定 [DiffusionAD/Flow-Planner](https://github.com/DiffusionAD/Flow-Planner/tree/366df7654d7b7fa77f9d2577279da63127c6d2f8)。`git clone --depth 1 https://github.com/DiffusionAD/Flow-Planner.git v2v_smarts/flow/upstream`，版本 366df7654d7b7fa77f9d2577279da63127c6d2f8。直连 README 失败后通过 GitHub 文件接口核对权重来源。无需修改上游。
- 官方 README 指向 [ttwhy/flow-planner](https://huggingface.co/ttwhy/flow-planner/tree/b627934a8db3021892afd13f5278ba0149532efc)。用 curl 获取该修订的 model_config.yaml 和 model.pth，下载脚本依次尝试主站和镜像。下载文件哈希记录在 SHA256SUMS。只用 weights_only=True 加载张量，去除 module. 前缀并严格匹配所有键，共 14,274,384 个参数。
- 在项目隔离环境执行 `.conda-smarts/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 timm==1.0.10 einops==0.8.0 flow-matching hydra-core==1.3.2 torchdiffeq 'numpy<2'`。实际版本见 environment.txt。上游训练清单为 PyTorch 2.3.0，本次使用 arm64 CPU 版 2.8.0。未安装完整 nuPlan 仿真或训练栈。pip check 通过。
- 缺失的训练配置插值补为 uniform 和 0 个邻车预测。初次运行遇到两套 OpenMP 库，启动器对当前进程设置 DYLD_LIBRARY_PATH 指向新环境 lib。第二次严格加载成功，顶层构造器仍默认 CUDA，改为显式传入 CPU。第三次成功。可在项目根运行 `DYLD_LIBRARY_PATH="$PWD/.conda-smarts/lib" .conda-smarts/bin/python -B v2v_smarts/flow/adapter.py`。相关日志在 ../logs/flow-*.log。
- 首次闭环用 run.command，首次复核用 review.py。原代码和原结果摘要一致，SMARTS 与 Flow-Planner 仓库无改动，原实验 8 项、之前的 SMARTS 10 项测试通过。

## 控制方式

取原三车道事故 12 m 工况，复制地图并向入口加长 40 m，所有受控车以初速实跑 2 秒得到历史。记录时减去额外 40 m，零时刻重新校验位置速度。SMARTS 以 50 ms 步长运行，Waymo 数据未参与本轮。

只替换 C 车。C 只看到 B 的位置、尺寸及速度，B、C 历史取 10 Hz 共 21 帧，其他动态目标隐藏。手工编码固定直路的车道中心、边界、限速、中间车道路线及未知灯态，车道每段 40 m 采 20 点。坐标以 C 车中心为原点，沿直路方向，未做 nuPlan 车辆后轴及完整传感器标定。模型配置未启用独立自车历史编码。官方权重输出 80 个未来点，间隔 0.1 秒。每隔两步重规划，按 42 加规划序号固定随机噪声。取前 1 秒纵向坐标按当前速度拟合常加速度，限于 −6 至 +2 m/s²，速度约束 0 至 20 m/s。执行 Direct 动作，角速度为零，不执行横向变道。

单跳和无通信时，C 只跟踪模型轨迹。转发时独立逻辑收到有效包后等待 5 个 tick，接管并制动到停车。此逻辑没有用本地规则的减速检测。模型未改动，也不接收伪造的障碍物或消息特征。动作来源按 warmup、Flow、V2V、rule、contact 分别标注。碰后保持停车与先前规则工况一致。
