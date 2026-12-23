# Flow-Planner 直连 SMARTS

[实跑结果](../../results_bypass/direct_20261221_161810/README.md) · [模型适配](smarts_adapter.py) · [应用示例](../bypass/direct.py)

在项目根使用隔离环境。直接运行 `./v2v_smarts/bypass/direct.command direct` 只跑默认单轨迹模型。用 `./v2v_smarts/bypass/direct_review.command` 可运行主实验、无事故组、旧地图组及排序对照，随后校验并生成视频。加 `--all` 重跑全部 23 组。传入现有汇总目录可复核而不重新跑全套仿真。

```bash
./v2v_smarts/bypass/direct_review.command results_bypass/direct_20261221_161810
```

复核会在同一批次目录写入测试日志、CSV 以及视频。视频要求包含 oldmap、direct 和 midpoint 且事件与默认工况相符。实际运行方式见 direct.command 中针对当前进程的环境变量设置。无需启动通信框架或修改上游项目。

## 接入自己的场景

使用 AgentType.Direct、原始 SMARTS Observation、20 Hz 固定仿真步长，启用邻车观测。例中 rec 指已经解析的 Waymo Scenario，route_ids 是导航走廊的原始 Waymo 车道 ID 集合，需覆盖整个行驶路径及可选的平行车道。不要只传入初始车道。主实验在 direct.py 中从历史场景的 GROUPS 读取这些 ID。每辆车单独创建一个 Agent，模型可以共享。

```python
from v2v_smarts.flow.adapter import load
from v2v_smarts.flow.smarts_adapter import FlowAgent, waymo_map, signal_colors

model = load()
roadmap = waymo_map(rec, route_ids)
types = {f"history-vehicle-{t.id}": t.object_type for t in rec.tracks}
agent = FlowAgent(model, roadmap, types=types,
                  signals=lambda t: signal_colors(rec, t), plan_hz=5)
agent.reset()
# 每个仿真步调用一次，返回 (m/s², rad/s)
action = agent.act(obs)
```

多车同步用 `FlowAgent.act_batch(agents, observations)`。两个列表顺序须固定并对应同一批车，使用相同模型、时钟、种子与推理频率。每个仿真步只调用一种入口。每轮 reset 时同步调用各 Agent 的 reset。前 2 秒直行采集历史，随后以 5 或 10 Hz 推理。采用相同种子时，同一批次的位置决定抽到的随机噪声，不能把三个各自重置相同随机种子的单车调用当成同一批次。模型返回的 80 个后轴点保存在 agent.raw，变换到车心的点保存在 agent.path。

在非 Waymo 场景中，若道路实现提供 center_polyline、width_at_offset 和 speed_limit，可用 `smart_map(lanes, route_lane_ids)` 传入 SMARTS RoadMap.Lane 列表和同一坐标系下的 SMARTS lane_id。灯态函数按车道返回绿、黄、红、未知对应的 0、1、2、3。未知邻车类型默认为汽车，可用 types 按车辆 ID 指明汽车 1、行人 2、骑行者 3。此通用入口只在当前 WaymoMap 的 SMARTS 道路片段做了短程测试，未验证其他地图提供器。Geometry 默认参数对应当前轿车几何，改车型时需显式提供后轴偏距和轴距。
