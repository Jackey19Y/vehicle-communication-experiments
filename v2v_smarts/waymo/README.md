# Waymo 单场景回放

[官方样本](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/utils/testdata/motion_data_one_scenario.tfrecord) 952963 字节。官方仓库默认分支为 master，查询 main 返回 404，raw 直连 TLS 失败后使用 GitHub API 的 blob 接口下载。git hash-object 与官方树中 2d6d33709b25ca4a21186dc398f5e951206d0343 一致。仅下载一个场景。

项目环境中安装 protobuf==3.20.3，通过 SMARTS 附带的 Scenario protobuf 解析单条 TFRecord。项目根执行 `.conda-smarts/bin/python -B v2v_smarts/waymo/replay.py`。日志见 ../logs/waymo.log。91 帧，首末相距 9.00004 秒，以 10 fps 编码含最后一帧共 9.1 秒。tracks.csv 包含全部有效观测，视频为局部地图，车道宽度仅示意。三辆西行车 1645、1670、1678 全程有效，最前方 1645 任意连续 10 步最大降速约 2.02 m/s，未出现原方案持续急刹。后两车最大 y 向差约 2.55 m，未确认全程同道。未运行 SMARTS 控制或 V2V 干预。
