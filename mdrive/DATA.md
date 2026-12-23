# 附加资源和署名

核心核查只需项目内的文件。当前压缩包未收录大型外部下载、论文全文和 Linux 依赖。以下相对位置均以 mdrive 为起点。

- [HEE 数据集](https://github.com/boschresearch/hee_dataset)，Geiger & Straehle，AAAI 2021。按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 保留署名并对派生数据沿用相同许可。results/hee_short.csv 由 videoid 2、1506 至 1606 帧、50/54/56 号车筛选并转换为近似相对米制坐标，含原始速度。单项 hee 使用随附片段即可。若重新提取，需将 [objectposition.csv](https://media.githubusercontent.com/media/boschresearch/hee_dataset/main/objectposition.csv) 和 [map.kml](https://raw.githubusercontent.com/boschresearch/hee_dataset/main/map.kml) 分别存为 ../data/hee.csv 与 ../data/hee.kml。
- 可选的 SMART 结果已经在 results/smart.json。[SMART 源码](https://github.com/rainmaker22/SMART/tree/42e658542b03dd14e1c36c63e214994e4b8c7b36) 放入 ../study/SMART-42e658542b03dd14e1c36c63e214994e4b8c7b36/，须保留 smart/tokens。[Bosch 仓库](https://github.com/boschresearch/interactive-closed-loop/tree/1092c1ad0005e667e12f631b435d49cb8f80c704/checkpoint) 的 epoch=07_1180.ckpt 放入 ../study/sources/bosch.ckpt。可用 MDRIVE_ASSETS 覆盖 ../study。脚本加载前核对固化的 SHA-256。原 CPU 环境使用 torch 2.7.1、torch-geometric 2.6.1、torch-cluster 1.6.3、easydict 1.13、pandas 2.2.3。Mac 上这条可选流程尚未验证。
- 参考 [Hagedorn et al.](https://arxiv.org/abs/2510.14677)、[SMART](https://github.com/rainmaker22/SMART) 和 [Holley et al.](https://arxiv.org/abs/2305.12014)。各外部资源按其原许可使用。
