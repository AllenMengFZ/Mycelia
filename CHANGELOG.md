# Mycelia（智丝）演进与改动日志 (CHANGELOG)

本文件配合 Git 提交树记录 **Mycelia（智丝）通识自生长千脑框架** 的每一次关键架构迭代、设计动机与真实实验对比，方便在 `SourceGit` / `GitHub Desktop` 中随时溯源复盘。

---

## [v0.3] — 80 步完全无干预自然演化 & 本机 Origin 2024 科研自动化出图
- **核心理念升级**：撤除人工阶段切分接口，改为极简底层自然律驱动的 `AutonomousMycelia`（[autonomous_evolution.py](autonomous_evolution.py)），初始仅 **1 根种子柱**，在 80 个连续高密度时间窗口（6,600 条样本流 × 3 纪元）中自主犯错、积累困惑度蓄水池、自发分裂与连续“用进废退”代谢。
- **实测真实发现**：
  - 多物理场监测：Step 27 爆发 `8.54σ` 瞬间自发分裂（1→2 柱），Era 1/2 保持 95%~99.6%（固定基线暴跌至 50%）；Step 54~58 在 Era 3 到来时因母柱尚未封存发生延迟分裂，真实暴露出“延迟分裂写坏 Era 2 短期记忆”现象，Step 59 蓄水池溢出醒悟分裂（2→3 柱），最终综合 `66.4%`（固定基线 `33.3%` 的 2 倍），Era 1 长期记忆稳守 `100.0%`。
  - 2D 视觉探索：暴露出 80 步对视觉模态学习时间不足的问题，验证了不同模态需要不同的自主发育周期。
- **Origin 2024 专业科研绘图**：离线 COM 首次跑通 `plot_mycelia_origin.ps1`，输出 4 张 3216×2461 白底 SCI 出版级 PNG 与原生可编辑工程 `Mycelia_Autonomous_80Steps.opju`。

## [v0.2] — 一核双界（视觉 + 6 测点物理监测）无 Task ID 持续学习 3 种子验证
- **核心架构**：完成领域无关的 `MyceliaBrain`（[mycelia_brain.py](mycelia_brain.py)）与跨模态 `VisualWorld` / `PhysicsSensorWorld`（[worlds.py](worlds.py)）。
- **核心机制打通**：
  - 2 层旋转不变几何偏置融合 + 24 维紧致瓶颈 + Tied 全协方差马氏能量 + 自顶向下预测编码（Top-Down Predictive Verification）；
  - 消除 `mean(min)` 的 Jensen 向下偏置，引入抗离群 Median + MAD 能量标定；
  - 严格 **100% Replay-Free（零旧数据回放）** 与 **Task-ID-Free** 持续学习及赫布跨柱剪枝。
- **3 种子实测战绩**：
  - 视觉世界：全部 3 种子自动触发 2→4 柱生长并精准剪断跨团废边至边密度 `33.3%`，旧类留存 `74.7%` / 综合 `72.2%`（固定 Transformer & 固定 JEPA 均为 `0.0%` / `50.0%`）。
  - 物理监测：全部 3 种子自动触发 2→4 柱生长并剪枝至 `33.3%`，旧工况留存 `100.0%` / 综合 `97.4%` / 坏探头诊断 `85.7%`（固定基线仅 `0.0%` / `50.0%` / `35.6%`）。

## [v0.1] — 三大开源底座源码解剖与核心“器官移植”
- 完成 `thousandbrainsproject/tbp.monty` (MIT)、`facebookresearch/eb_jepa` (Apache-2.0)、`mlech26l/ncps` (Apache-2.0) 源码级解剖，编写 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md) 与规范合规声明 [NOTICE.md](NOTICE.md)。
- 移植并构建 [cmp_protocol.py](cmp_protocol.py)（统一可微皮层消息协议 `CorticalPacket` + E(2) 旋转不变参考系）与 [organs.py](organs.py)（`CfCLiquidOrgan` 液态时间单元 + `EppsPulleyBCSLoss` 特征函数防塌缩 + 单次并行对角掩码 `JEPAEnergyOrgan`）。
