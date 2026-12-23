# Waymo 追尾绕行实验

[实跑报告与视频](../../results_bypass/20261221_110704/README.md) · [样本来源](../waymo/README.md) · [Flow-Planner 权重与环境](../flow/README.md)

## 本机复现

在项目根目录执行下列命令。第一条会打印并创建新的批次目录。第二条示范对已有批次复核，复核新实验时换成第一条输出的目录。

```bash
./v2v_smarts/bypass/run.command
./v2v_smarts/bypass/review.command results_bypass/20261221_110704
```

环境固定在项目 .conda-smarts。复用 waymo/scene 中的 SMARTS 地图和 build/waymo.shf、waymo 下的原始小样本、flow 下的模型代码及权重。仅做推理，无需联网、通信服务或 SUMO。绘图使用本机冬青黑体。run.command 可单独指定 free、crash、route、assist，一个参数对应一组。复核脚本要求完整四组。movie.py 的中文字幕绑定本次工况，部分事件有防误标断言，改变参数后请重审字幕。复核会重写同一批次下的图表、视频与汇总，不会重写原始轨迹。

## 仿真与控制

- 用原始样本的西向车道折线分三组。右侧为 482/446/444/434/437，中间为 499/447/439，左侧为 484/450/440。画面向左行驶，驾驶员左侧对应屏幕下方。纵向位置 s = −7800 − x，横向正值表示相对初始车道中心线向驾驶员左侧偏移。路口车道 ID 多且有重叠，因此用几何位置判断通过。
- 继承之前用于 SMARTS 的地图副本，补齐单点车道 529。每次复制历史库，在副本中移除 1629、1644、1645 的轨迹以腾出空间，仅在相邻有效的 0.1 秒记录间补一帧。余下车辆按历史运动，无法对新车让行。原始 TFRecord 始终只读。
- 五辆注入车使用 SMARTS Direct 和 BoxChassis，车长 3.68 米，宽 1.47 米。中间车道 D、E 的初始 s 为 22.5、15.8 米，均为 5 m/s。F1、F2 的 s 为 −37、−56 米，均为 11.8 m/s。右侧 F3 的 s 为 −45 米，初速 10.5 m/s。场景时钟从 0.10 跑到 9.00 秒，20 Hz。前两秒直行积累历史。事故组 D 自 2.10 秒起以 8 m/s² 的减速度刹停，E 维持原速，实际接触由 SMARTS 报告。接触后下发停车动作，不模拟车体变形及撞击动量传递。
- 3 辆车每 0.2 秒以各自视角构造输入，共享同一套已训练权重，按批次同时推理，固定随机种子 42 + tick 整除 4 的商。没有通信包、共享规划结果或事故标签。每车收到本车状态、10 Hz 的 21 帧历史、至多 32 个近邻、70 段地图及 25 段路线。按车辆中心构造 nuPlan 格式，邻车按车辆编码，车道半宽近似 1.65 米，信号未知，静态物体张量置零，未做完整传感器、后轴或车型标定。模型每次输出 80 个点，取前 1 秒纵向位移拟合常加速度，限幅 −6 至 +2 m/s²，向 0.9 秒的预测点做纯追踪，角速度限制 ±0.38 rad/s。
- 默认给三条可选路线。route 和 assist 中，中间车道车辆若在本车前方 42 米内观察到接近中线、速度低于 0.25 m/s 的车，此后仅输入左侧路线。assist 额外检查左车道车辆相对位置与速度，后方检查距离取 10 米与 6 米加 3.5 秒相对接近量两者的较大值，前方检查 5.5 米。空隙不足时限制加速度，目标让行速度 7.4 m/s。找到空隙后锁定左侧中心线，用几何追踪接管转向，纵向保持模型输出。该启发式未覆盖所有冲突或交通法规。
- frames.csv 的 source 区分预热、Flow、让行限速 yield、外加转向 assist、脚本与碰后停车。plans.csv 保存模型原始预测和限幅控制量。碰后为了保持三车批次及随机噪声对应关系继续计算的轨迹会标为 active=False，不执行。background.csv 为当帧回放车。events.log 只记每对对象首次接触。check.py 重新计算轨迹控制量并核对来源，plot.py 在首次接触截断曲线。

## 追尾原因排查

[排查报告、复核记录与候选轨迹](../../results_bypass/audit_20261221_112335/README.md)。项目根目录执行 `./v2v_smarts/bypass/audit.command` 可按顺序在新目录生成八组闭环结果和固定观测实验。仍使用原模型权重和独立环境，不启动通信框架。原始基线与上述报告中的 20261221_110704 逐字节核对，因此需要保留该批次。单独复核已有排查数据可执行下列命令。

```bash
.conda-smarts/bin/python -B v2v_smarts/bypass/audit_plot.py results_bypass/audit_20261221_112335
```

为维持历史对照，原 run.command 保留旧输入格式。排查入口 diagnose.py 的 fixed 分支应用类别与历史修正，long、select、cautious、axle 四组均基于该分支。select 和 cautious 的 source=Flow 表示执行模型候选的跟踪动作，候选由额外评分器选定，评分及索引保存在 ranking.csv 与 cautious_ranking.csv。原有报告中的转向接管在这些实验中全部关闭。

## 采样引导与制动保护

[修复报告与三组同步视频](../../results_bypass/guided_20261221_113517/README.md)。项目根执行 `./v2v_smarts/bypass/guided_review.command`，在独立 Conda 环境重跑主批次 8 组并复核、制作视频。只复核已有主批次可执行 `./v2v_smarts/bypass/guided_review.command results_bypass/guided_20261221_113517`。保留旧 run.command 作为原始实验入口。

单组运行示例为 `./v2v_smarts/bypass/guided.command guided`。允许指定多个实验名及模型采样种子，例如 `guided_7`。baseline 仅修复邻车输入，brake 仅加纵向制动保护，only 仅在采样阶段施加引导，guided 同时开启两项。额外触发条件对照可执行 `./v2v_smarts/bypass/guided.command delayed queue spacing`，再以 `.conda-smarts/bin/python -B v2v_smarts/bypass/guided_check.py 新批次目录 delayed queue spacing` 重算指标。delayed 要求 0.4 秒持续观测，queue 要求两辆停车，spacing 在 queue 上增加并线后的车头时距代价。扩展组仅报告结果，不把到片段末未完全通过计作通过。

实现位于 guided.py。运行时向 PyTorch 解码器临时注册前向钩子，每次推理后立即移除，未写入模型权重或上游源码。模拟器内 policy 在 5 Hz 规划，guard 在 20 Hz 仅针对纵向控制。*_plans.csv 保存引导后的模型轨迹和跟踪值，*_choice.csv 保存选择的参考车道和代价，*_references.npz 为几何参考，*_ode.csv 为每次解码调整幅度，*_guard.csv 区分跟踪器请求值和执行值。最后一帧仅用于记录状态，不向仿真器执行动作。guided_check.py 复算跟踪量和车身矩形间距。视频字幕及断言仅适用本次默认工况。

## 直接使用 Flow-Planner

最新的 [SMARTS Direct 适配说明](../flow/SMARTS_DIRECT.md) 与 [实跑结果](../../results_bypass/direct_20261221_161810/README.md)。运行 `./v2v_smarts/bypass/direct.command direct`。该入口不使用前述混合引导或制动保护，原有实验入口保留。
