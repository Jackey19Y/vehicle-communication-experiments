# nuPlan + SMART 第一阶段实验方案（运行前固定）

本方案对应 [IDEA_sim.md](../IDEA_sim.md) 的第二层核心实验，先在 **`nuPlan` + 冻结 `SMART`（Bosch `InteractiveClosedLoop` 权重）** 上验证“自回归仿真器步间人格失忆”、“离散词表量化死区”、“零重训持久分位数耦合（`Copula-SMART`）”与“等价集准入门控”。

严格保持 `mdrive` 现有基线与 [SHA256SUMS](../SHA256SUMS) 不变。实验按 **从轻量无依赖微基准到真实 `nuPlan` 闭环场景集** 分为 5 个渐进模块（`np0` 至 `np4`），每一级通过前置检验后再进入下一级，杜绝一次性跑数小时黑盒大任务。

---

## 一、 现有本地资产与环境对齐

1. **已就绪模型与词表接口**（沿用 [DATA.md](../DATA.md) 与 [experiments/smart.py](../experiments/smart.py) 的 SHA-256 固化校验）：
   - `SMARTDecoder` 源码与 `2048` 离散轨迹词表（`cluster_frame_5_2048.pkl`，每词元 $0.5\text{ s}$ / $5$ 帧 $10\text{ Hz}$；`map_traj_token5.pkl`）；
   - Bosch 闭环预训练权重 `epoch=07_1180.ckpt`（`bosch.ckpt`）；
   - `nuPlan` 数据集：优先使用 `nuplan-v1.1_mini` 完成 `np1`–`np3` 快速闭环验证，确认无误后扩展至 `nuPlan val14` 交互子集（仅筛选事前锁定的三类交互标签：`changing_lane_left/right`、`on_pickup_dropoff`/`merging`、邻道存在 $25\text{ m}$ 内跟驰车的 `following_lane_with_lead`，不在看结果后增删场景）。
2. **双层运行策略（兼顾速度与真实度）**：
   - **轻量推理层（无需启动 Ray / Hydra 全套 `nuplan-devkit`）**：直接在 `experiments/smart.py` 的 `SMARTDecoder + TokenProcessor` 确定性接口上，将原先的“单步 $0.5\text{ s}$ 开环检查”扩展为 **$8$ 步（$4.0\text{ s}$）闭环自回归推进**，几秒内即可在单核 CPU 上完成单步分布不变性、Voronoi 死区与配对反事实双胞胎验证；
   - **真实日志与闭环评测层（接入 `nuPlan` 地图与日志）**：读取真实 `nuPlan` 场景做人类 PIT 持久度实测与 4 类规划器闭环对比。

---

## 二、 核心数学与采样器规格（锁定实现细节，防边界失真）

### 1. 候选词元的单调物理排序准则
在每个 $0.5\text{ s}$ 决策步 $t$，对任意受控反应背景车 $B$，以该车当前局部航向角 $\theta_{B,t}$ 建立车体纵向轴 $e_\parallel = (\cos\theta_{B,t}, \sin\theta_{B,t})$。每个候选词元 $k \in \{0,\dots,2047\}$ 具有精确的 $0.5\text{ s}$ 局部纵向平均位移增量 $\Delta s_\parallel(k)$（与 [smart.py](../experiments/smart.py#L110-L111) 完全一致）：
- 按 $\Delta s_\parallel(k)$ **从小到大（从最礼让减速到最激进抢行）** 对候选词元严格排序（若出现并列则按词元编号固定打破平局）。

### 2. 真实人类轨迹的随机化/中点 PIT（避免 Top-5 截断饱和）
由于 `SMART` 默认 `beam_size = 5` 仅覆盖约 $18\% \sim 20\%$ 的概率质量（见 [smart.json](../results/smart.json) `top5_mass`），**实测真实人类日志的 PIT 必须在未截断的全 `2048` 词元 Softmax 分布 $p_{\text{full}}(\cdot \mid h_t)$ 上计算**（同时单独记录真实人类落入 Top-5 / Top-32 的覆盖率）：
- 计算真实人类在 $[t, t+0.5\text{ s}]$ 的局部纵向位移 $s_{t+1}^{\text{real}}$，定义连续化中点分位数与正态得分：
  $$u_t^{\text{real}} = \sum_{\Delta s_\parallel(k) < s_{t+1}^{\text{real}}} p_{\text{full}}(k \mid h_t) + \frac{1}{2}\sum_{\Delta s_\parallel(k) = s_{t+1}^{\text{real}}} p_{\text{full}}(k \mid h_t), \qquad z_t^{\text{real}} = \Phi^{-1}\!\big(\text{clip}(u_t^{\text{real}}, 10^{-4}, 1-10^{-4})\big).$$
- **统计独立性护栏**：自相关系数 $\hat{\gamma}(\Delta k) = \text{Corr}(z_t^{\text{real}}, z_{t+\Delta k}^{\text{real}})$（滞后 $\Delta k \in \{1, 2, 3, 4\}$，即 $0.5 \sim 2.0\text{ s}$）必须在**不同 `nuPlan` 独立场景（Log/Scenario 级）**上做块自举（Block Bootstrap，1000 次）构建 $95\%$ 置信区间，严禁把同一辆车重叠滑窗当作独立样本检验显著性。

### 3. 零重训 `Copula-SMART` 闭环采样器（静态因子与 AR(1) 双模式）
在闭环仿真中，背景车 $B$ 在每个回合初始化持久人格标准正态变量 $\eta_B \sim \mathcal{N}(0, 1)$ 及步间独立创新序列 $\{\varepsilon_{B,t}\}_{t=1}^T \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$。同时实现两种保持单步边缘分布严格不变的高斯 Copula 结构：
- **持久人格型（Static-Factor Copula）**：$Z_{B,t} = \sqrt{\gamma}\,\eta_B + \sqrt{1-\gamma}\,\varepsilon_{B,t}$，跨任意步相关系数恒为 $\gamma \in [0, 1]$；
- **衰减记忆型（AR(1) Copula，防长时方差膨胀护栏）**：$Z_{B,0} = \eta_B$，$Z_{B,t} = \rho Z_{B,t-1} + \sqrt{1-\rho^2}\,\varepsilon_{B,t}$，滞后 $k$ 步相关系数为 $\rho^k$。
- 每步令 $U_{B,t} = \Phi(Z_{B,t}) \in (0, 1)$，在按 $\Delta s_\parallel(k)$ 排序后的截断分布 $p_{\text{beam}}(\cdot \mid h_t)$（主测 Bosch 默认 `beam_size = 5`，辅测 `beam_size = 32` 消融）上取离散逆 CDF 词元。当 $\gamma = 0$（或 $\rho = 0$）时，采样律与原版 `Stock-SMART` 严格同分布。
- **配对反事实协议（Common Random Numbers）**：比较同一背景车在主车不同动作分支（如 `Hold` vs `Commit`，或不同试探前缀 $\pi$）下的反应时，**冻结同一个外生随机种子 $(\eta_B, \{\varepsilon_{B,t}\})$**，从而在黑盒生成式仿真器内严格定义配对反事实最小净距 $G_\pi(\eta_B, \varepsilon_B)$。

---

## 三、 五个渐进实验模块规格

### 模块 0：`np0_smoke`（单步边缘分布恒等与确定性复现核查）
- **目标**：在不碰真实评测集的前提下，验证 `Copula-SMART` 实现零 Bug。
- **核查项**：
  1. 在 [smart.py](../experiments/smart.py) 平行三车道场景上，固定初始历史 $h_0$，解析积分或大样本核查 $\gamma \in \{0, 0.3, 0.6, 1.0\}$ 下的**第 1 步词元边缘选择概率**与原版 `SMART` 最大绝对偏差 $< 10^{-12}$（解析分位数区间长度恒等于 $p_{\text{beam}}(k \mid h_0)$）；
  2. 验证固定 $(\eta_B, \{\varepsilon_{B,t}\})$ 时 A/A 两次运行 $8$ 步（$4.0\text{ s}$）闭环轨迹逐比特完全一致。
- **输出**：`results/np0_smoke.json`。

### 模块 1：`np1_pit_voronoi`（真实 `nuPlan` 人类 PIT 持久度与词表量化死区实测）
- **目标**：用真实人类驾驶日志直接回答“原版 `SMART` 是否真的丢掉了持久人格”以及“离散词表吞掉了多少微探动作”。
- **具体做法**：
  1. 从 `nuplan_mini`（随后 `val14`）提取邻道并线/汇入交互片段（背景后车与主车或并线车纵向间距 $\in [5, 35]\text{ m}$、横向中心距 $\in [2.5, 4.5]\text{ m}$、持续至少 $4.0\text{ s}$）；
  2. 计算真实背景后车在冻结 `SMART` 下的 $z_t^{\text{real}}$ 序列，报告滞后 $0.5, 1.0, 1.5, 2.0\text{ s}$ 的样本自相关 $\hat{\gamma}(\Delta t)$、场景级块自举 $95\%$ 置信区间，以及按“有前车紧压 vs 前方开阔”分组的条件持久度；
  3. **Voronoi 动作死区扫描**：在提取的真实初始场景上，将主车前 $2.0\text{ s}$ 连续合法试探轨迹族（满足 V3 含加加速度相空间退路核 $d_1 \in [0, 0.50]\text{ m}$）离散为 $0.01\text{ m}$ 网格，统计有多少比例的相邻试探幅度被 `TokenProcessor` 映射为**完全相同的 `ego_code` 词元序列**（在该 Voronoi 胞腔内 `SMART` 对试探的局部导数恒为零）。
- **输出**：`results/np1_pit_voronoi.json`（同时锁定后续实验使用的实测耦合参数 $\hat{\gamma}_{\text{human}}$ 与 $\hat{\rho}_{\text{human}}$）。

### 模块 2：`np2_realism_check`（多步群体分布保真度护栏检验）
- **目标**：防止审稿人质疑“加入持久耦合 $\gamma > 0$ 会不会让背景车一直猛刹或一直猛冲，破坏 WOSAC / `nuPlan` 群体分布真实度”。
- **具体做法**：
  - 在 `np1` 的同一批真实场景上，从 $t=0$ 开始对背景车做 $4.0\text{ s}$（$8$ 步）自回归推演，对比 `Stock-SMART (γ=0)`、`Static-Copula (γ ∈ {0.25, 0.5, γ_human, 0.85, 1.0})` 与 `AR1-Copula (ρ = ρ_human)`；
  - 评估指标：① $4.0\text{ s}$ 累积纵向位移与速度分布相对真实人类的 Wasserstein-1 距离 / JSD；② 背景车加速度超限率与出界率；③ 多步 PIT 方差校准比。
  - **判定规则**：选取**不恶化 $4.0\text{ s}$ 边缘分布 JSD（相对 `Stock-SMART` 劣化不超过 $5\%$）且最匹配实测跨步自相关**的耦合模型（Static 或 AR(1)）作为后续闭环评测的标准 `Copula-SMART`。
- **输出**：`results/np2_realism.json`。

### 模块 3：`np3_counterfactual_twins`（`SMART` 内的 $q$-$G$ 倒挂、准入盲区与双胞胎现象）
- **目标**：将 V3 在 `MR-IDM` 上发现的核心物理机制直接投射到神经网络仿真器 `SMART` 上，对比 `γ=0`（失忆）与 `γ=γ_human`（持久人格）的根本差异。
- **具体做法**（先在扩展为 $8$ 步闭环的 [smart.py](../experiments/smart.py) 平行车道基准上精确运行，再在 `nuPlan` 真实汇入初态上运行）：
  1. 沿用 V3 的五条含加加速度退路认证前缀（`smooth`, `early`, `wait`, `small`, `large`）加承诺切入分支（$2\sim 4\text{ s}$ 切入目标车道）与保持回退分支；事前按初速与制动能力固定安全净距门槛 $g_{\text{req}}$；
  2. 对 `200` 个外生隐人格种子 $(\eta_B, \varepsilon_B)$ 执行严格配对反事实推演，统计：
     - **$q$-vs-$G$ 倒挂率**：有多少对种子满足 $q(\text{种子}_2) > q(\text{种子}_1)$（看似让行增量更大）但承诺分支全程最小净距 $G(\text{种子}_2) < G(\text{种子}_1)$；
     - **试探反馈预测力坍缩对比**：计算前 $1.5\text{ s}$ 可行动观测分数 $S_{\text{pre}}$ 与后 $2.0\text{ s}$ 承诺最小净距 $G_{\text{commit}}$ 的秩相关 $\text{Spearman}(S_{\text{pre}}, G_{\text{commit}})$ 及经验准入盲区宽度 $w_{95,90}$——定量对比 `Stock-SMART (γ=0)` 与 `Copula-SMART (γ=γ_human)`（以及 `beam_size = 5 vs 32`）；
     - **自动提取 `nuPlan` 反事实双胞胎场景库**：筛出承诺前三次读数差在噪声分辨门槛内（$D < 2.9264$）、但承诺后最小净距分居 $g_{\text{req}}$ 两侧的配对种子，存为 `np4` 的双胞胎压力测试子集。
- **输出**：`results/np3_twins.json`。

### 模块 4：`np4_planner_eval`（`nuPlan` 闭环规划器评测失真与等价集门控验证）
- **目标**：证明修复 `SMART` 人格失忆会实质改变交互式规划器的安全风险评估，并验证“观测等价集准入门控”的有效性。
- **三套闭环仿真背景环境**：
  1. `nuPlan-IDM`（官方默认被动跟驰背景车）；
  2. `Stock-SMART (γ=0)`（Bosch 原版无记忆自回归背景车）；
  3. `Copula-SMART (γ=γ_human)`（本文零重训持久人格背景车，含全交互集与 `np3` 双胞胎压力子集）。
- **四类被测主车规划器**（共用相同的底层运动学与安全退路约束，确保公平）：
  1. **保守基线（`PDM-Closed` / 非试探被动准入）**：仅在当前物理空隙满足制动安全时并线，不赊账后车未来减速；
  2. **乐观试探分叉规划器（`Optimistic-Probing Branch`）**：执行试探前缀，按后验均值或反事实增量点估计 $q$ 放行并线（代表无单侧风险保护的主流交互规划）；
  3. **熵驱动主动试探器（`MI-Active Prober`）**：在退路核内选择最大化下一步词元分布互信息 / KL 散度的试探动作；
  4. **观测等价集分叉门控（`Equivalence-Set Gate`，本文方法）**：在内部世界模型推演中将承诺前白化观测距离 $\le K$ 的粒子归并入不可区分等价团，仅当等价团单侧下界 $L \ge g_{\text{req}}$ 时批准切入；处于盲区或 Voronoi 量化死区时停止无效摇摆，优先选取开环物理净距塑形最优的可行前缀或平顺回退。
- **核心报告指标**（与 V3 严格对齐）：
  - `nuPlan` 官方闭环综合分（CLS）、主责碰撞率（At-Fault Collision）与最小 TTC 违例率；
  - 准入批准率（Merge Completion Rate）、**获准样本条件危险率 $P(\text{不达标或碰撞} \mid \text{批准切入})$**；
  - **评测翻转矩阵**：同一规划器在 `Stock-SMART (γ=0)` 与 `Copula-SMART (γ=γ_human)` 下的安全违规率差值与排名变化。
- **输出**：`results/np4_planner_eval.json`。

---

## 四、 事前锁定的止损与撤回判据

每跑完一个阶段立刻对照下表，绝不带着证伪的前提硬往下跑：

| 阶段检查点 | 通过并推进条件 | 触发撤回或转向规则 |
| --- | --- | --- |
| **`np1` 真实日志 PIT 检验** | 邻道交互片段的滞后 $0.5\text{ s}/1.0\text{ s}$ PIT 自相关 $\hat{\gamma}_{\text{human}}$ 块自举 $95\%$ 置信下界显著大于 $0$（例如 $> 0.15$） | 若 $\hat{\gamma}_{\text{human}} \approx 0$，立即撤回“原版 `SMART` 存在严重步间人格失忆”的主张，主线转向已实测确认的 **Voronoi 词表量化死区 + 步间高方差随机性导致的不可辨识盲区** |
| **`np2` 多步群体真实度** | `Static-Copula` 或 `AR1-Copula` 在 $\hat{\gamma}_{\text{human}}$ 下 $4\text{ s}$ 位移/速度 JSD 相对原版劣化 $\le 5\%$ | 若静态 $\gamma$ 导致 $4\text{ s}$ 尾部发散，强制切换为带指数衰减的 `AR1-Copula`，并在正文中如实报告持久度与长时边缘分布的权衡曲线 |
| **`np3` `SMART` 内 $q$-$G$ 与预测力** | `Copula-SMART` 下的 $\text{Spearman}(S_{\text{pre}}, G_{\text{commit}})$ 显著高于 `Stock-SMART (γ=0)`，且仍存在非退化准入盲区 | 若 `beam_size = 5` 因支持集太窄掩盖差异，同步报告 `beam_size = 32`；若两者均无差异，如实报告 `SMART` 局部历史编码已主导后续走势 |
| **`np4` 闭环规划器对比** | `Equivalence-Set Gate` 在双胞胎压力集与全交互集上将获准条件危险率控制在目标水平内，同时避免乐观试探的高碰撞与保守基线的过低通过率 | 若 `γ=0` 与 `γ=γ_human` 下所有规划器指标几乎重合，不宣称“修复失忆改写规划器排行榜”，仅报告双胞胎压力集与等价集门控对安全违规的削减作用 |

---

## 五、 建议起步执行顺序

1. **先跑最轻量的两步（无需全套 `nuplan-devkit`，单机几秒至几分钟即可出决定性信号）**：
   - `np0_smoke` + `np3` 的平行车道 $8$ 步闭环版（直接基于 [experiments/smart.py](../experiments/smart.py) 现成接口把 $1$ 步扩展到 $8$ 步）：第一时间看清 `Stock-SMART (γ=0)` 与 `Copula-SMART (γ=0.6)` 在 $4.0\text{ s}$ 闭环下的 $S_{\text{pre}}$–$G_{\text{commit}}$ 相关性差距与 $q$-$G$ 倒挂；
2. **再接 `nuplan_mini` 跑 `np1_pit_voronoi` 与 `np2_realism_check`**：拿到真实人类日志上的 $\hat{\gamma}_{\text{human}}$ 置信区间与 Voronoi 词表死区比例；
3. **最后在 `nuPlan` 交互场景集上跑 `np4_planner_eval`**：产出闭环评测对比主表。
