# Waymo 路口三车制动干预

[观看分屏视频](Waymo三车制动.mp4) · [原始回放](../../v2v_smarts/waymo/Waymo路口回放.mp4) · [汇总](summary.csv)

场景 637f20cafde22ff8。原始第 4 秒按 1645、1670、1678 的中心、航向和速度分别初始化 A、B、C，速度为 10.897、10.543、10.842 m/s。仿真运行 5 秒，步长 50 ms。接管后 1 秒注入 −6 m/s² 制动，原始记录没有这一急刹。SMARTS 2.0.1 WaymoMap 和 Direct BoxChassis 推进车辆，TrafficHistoryProvider 回放每帧 40 至 50 个背景参与者，无 SUMO 进程。

|条件|B 延迟 s|C 延迟 s|A–B 最小纵距 m|B–C 最小纵距 m|
|---|---:|---:|---:|---:|
|无通信 / 第一跳全丢|0.80|1.60|17.31|4.05|
|单跳 / 第二跳过期|0.30|1.10|22.58|4.20|
|立即转发 / 固定种子复跑|0.30|0.35|22.58|12.33|

速度差分连续两帧 ≤ −2 m/s²，取首个区间右端，延迟以 A 首次降速为零点。预警序号 0 在第 20 步发出，21 步 B 转发，22 步 C 收到，27 步 C 下令，28 步 C 降速。单跳 C 在 43 步降速。主对照 A、B 的动作与轨迹以及背景交通逐帧相同。两组回退和固定种子复跑均通过检查。6 轮均停稳，未记录受控车碰撞或驶离道路。详见 frames.csv、actions.csv、packets.csv、background.csv。

## 解释限制

三车使用统一 3.68 × 1.47 m 底盘，保持接管朝向，纵距按西行 x 方向中心距离减半车长之和。初始车道为 446_93、446_33、446，按西行、横向差小于 1.8 m、方向余弦大于 0.95 过滤，C 只看 B。未要求处处车道 ID 相同。背景按历史回放，不响应干预。视频局部放大，箭头表示真实 Unix 数据报的仿真交付过程。时间优势受既定检测和通信等待时间决定，不能从单样本推断普遍效果。

## 问题与复跑

- SMARTS 不支持单点车道 529。在远离实验路段的场景副本中沿 544 末段方向延长一点。保留原 TFRecord，构建前核对 CRC。见 prepare.py、build.log。
- 历史库路径要用目录项。直接跳时会错过入场，带 vehicle_spec 的历史任务被 TrapManager 跳过，reset 长时间等待。调试期间重建历史副本使一次旧进程出现 SQLite 表缺失，后续改为串行运行。用 3.9 秒历史偏移加 0.1 秒入场期，在历史副本移除三车并用中心坐标创建受控任务。10 Hz 相邻有效记录插值到 20 Hz。信号传感器报告部分状态缺失，控制器未使用信号。见 start*.log、debug.log。
- 首次导出背景时误读 Vehicle.dimensions，改读 chassis.dimensions，见 run.log、run2.log。全部日志在 v2v_smarts/waymo 下。
- 项目根在原 .conda-smarts 已安装 protobuf==3.20.3 与 imageio-ffmpeg==0.6.0 后运行 ./v2v_smarts/waymo/run.command。单独验证用 PYTHONPATH=v2v_smarts .conda-smarts/bin/python v2v_smarts/waymo/check.py results_waymo/20261220_234405 。视频 1920×1080，20 fps，428 帧。
