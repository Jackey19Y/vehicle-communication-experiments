# 转向灯反事实实验

[位移分布](shifts.png) · [逐样本对照](cases.csv) · [分组统计](summary.csv) · [真实记录误差](observed_check.csv)

固定 149 条历史窗口和每条窗口的 12 条 SMART 轨迹，仅切换重排器的无灯、左灯、右灯输入。沿用行车日志五折划分。每折重新训练后只评价留出日志，原始信号的输出概率与上一轮存档逐项一致。缓存中的 full_model_probs 单列全量权重结果，表格只使用 oof_probs。

| 对照 | 首选改变 | 首选终点相差超过 1 米 | 加权终点中位偏移 | 加权终点平均偏移 |
|---|---:|---:|---:|---:|
| 无灯与左灯 | 48 | 22 | 4.03 cm | 12.85 cm |
| 无灯与右灯 | 89 | 42 | 4.38 cm | 25.28 cm |
| 左灯与右灯 | 75 | 34 | 3.61 cm | 25.72 cm |

终点为 3 秒处。首选取最大概率候选，加权终点是候选位置按概率的均值，可能不对应实际可行路径。左右灯对照中，偏移最大的 15 条窗口占加权终点总偏移的 65.6%，其余 134 条平均偏移 9.83 cm。没有使用模型输出控制真实车辆。

在 27 份日志的 49 条实际打灯记录上，将同一组候选相对已观测终点的距离按各自概率求期望。真实灯向为 2.264 m，关灯为 2.288 m，反向为 2.308 m。按日志聚类重采样 3,000 次，真实减关灯的 95% 区间为 −8.72 至 +3.23 cm，真实减反向为 −16.30 至 +5.75 cm。重采样未重新训练。两个区间均含零。这里测量模型输入敏感性与观察数据的拟合程度，不具备真实干预后的反事实轨迹，不能推断人会因灯光让行。

在项目根目录复现

```bash
DYLD_LIBRARY_PATH="$PWD/.conda-smarts/lib" .conda-smarts/bin/python -B study/nuscenes/turn_counterfactual.py
MPLCONFIGDIR="$PWD/.work/mpl-vru" DYLD_LIBRARY_PATH="$PWD/.conda-smarts/lib" .conda-smarts/bin/python -B study/nuscenes/plot_turn_counterfactual.py
```
