# Mycelia（智丝）演进与改动日志 (CHANGELOG)

本文件配合 Git 提交树记录 **Mycelia（智丝）通识自生长千脑框架** 的每一次关键架构迭代、设计动机与真实实验对比，方便在 `SourceGit` / `GitHub Desktop` 中随时溯源复盘。

---

## [v0.4] — 能力驱动成熟 + 困惑写保护 (Surprise Write-Gate) + 200 步长周期自然演化
- **核心自然律升级**（[autonomous_evolution.py](autonomous_evolution.py)，依然 100% 无阶段通知 / 无 Task ID / 零旧数据回放）：
  1. **能力驱动成熟律（Competence-Based Maturation）**：柱子须同时满足基础发育期与近期在线掌握度达标才进入成熟态，让慢学习模态拥有足够发育时间，避免未学会前提前误分裂。
  2. **困惑写保护（Surprise Write-Gate / Metaplasticity）**：成熟柱突遇高度陌生新流时本能暂停覆盖写入（并阻止陌生样本污染自身流形标定缓存），只将困惑积攒进蓄水池，彻底杜绝延迟分裂覆盖坏短期记忆，同时偶发 1 步噪点不触发误分裂。
  3. **200 步大规模长周期演化**：数据池扩展至单世界 9,000 条样本流 × 200 高密度连续时间窗（3 纪元自然涌现）。
- **实测重大突破（对比 v0.3）**：
  - **多物理场 6 测点监测（200 步）**：v0.3 中被延迟分裂写坏为 `0.0%` 的 **Era 2 记忆被 100% 救活至 `100.0%`**！最终三纪元并驾齐驱：**`Era 1 = 96.7% / Era 2 = 100.0% / Era 3 = 99.6%`**，无 Task ID 全局综合 **`98.8%`**（坏探头下 **`86.5%`**），较死锁在 `33.3%` 的固定 Transformer 与固定 JEPA 净胜 **`+65.5%`**！且 Step 74 偶发 1 步尖峰成功防抖未误分裂。
  - **2D 视觉空间探索（200 步）**：真实展现“摸索震荡 → 慢慢追上来”过程，在 Era 2 尾段（Step 125~133）与 Era 3 后段（Step 165~200）均成功反超死锁的固定基线，且远古 Era 1 记忆全程维持 `40%~70%` 未归零。
- **永久 Origin 2024 Skill 实战出图**：通过 `origin_v04_spec.json` 一键调用 `origin-scientific-plotting` Skill 自动生成 4 张 3216×2461 白底出版级 PNG (`Origin_v04_Fig1~4*.png`) 与原生工程 `Mycelia_v04_200Steps.opju`。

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
