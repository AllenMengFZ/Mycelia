# 大厂开源底座“器官解剖”与移植蓝图（Mycelia 智丝框架）

本文档记录我们在动手编写 **Mycelia（智丝）** 之前，对三大顶级开源神经/世界模型底座进行**真实源码级解剖**的结果，用零基础大白话讲清：**我们到底从每个开源仓库里摘了哪颗“器官”、对应原代码的哪几行、又为什么要剔除它们的冗余包袱。**

---

## 一、器官 1：来自 `thousandbrainsproject/tbp.monty`（MIT 协议）

- **官方开源仓库**：https://github.com/thousandbrainsproject/tbp.monty
- **核心解剖文件**：
  - `src\tbp\monty\cmp.py`（L56–295，`Message` 类）
  - `src\tbp\monty\frameworks\models\abstract_monty_classes.py`（`RuntimeMonty`、`SensorModule`、`LearningModule` 抽象协议）
- **原版精华（摘取移植）**：
  - 原版定义了一套极其优雅的 **皮层消息协议（CMP, Cortical Messaging Protocol）**：不论外界是相机、触觉还是其他传感器，所有模块之间只传递统一格式的 `Message`——包含 `location`（空间坐标）、`morphological_features`（姿态/位移等形态几何特征）、`non_morphological_features`（非几何内容特征）、`confidence`（0~1 置信度）和 `sender_type`（`SM`/`LM`）。
  - 这正是实现**“通识性（不换内核即可跨模态切换数据集）”**的秘诀。
- **原版包袱（主动剔除）**：
  - 强绑定 Meta 的 3D 渲染物理引擎 `habitat-sim`（Windows 下部署极重），且原版学习模块偏非微分稀疏查表，难以通过无标注数据梯度自动进化。
- **在 Mycelia 中的移植落点**：
  - `cmp_protocol.py` 中的 `CorticalPacket` 数据类与通用参考系几何提取器，将原版不可微字典改造成了 **PyTorch 原生可微张量协议**。

---

## 二、器官 2：来自 `facebookresearch/eb_jepa`（Apache-2.0 协议）

- **官方开源仓库**：https://github.com/facebookresearch/eb_jepa
- **核心解剖文件**：
  - `eb_jepa\jepa.py`（L36–205，`JEPA` 联合嵌入预测与 `JEPAProbe` 范式）
  - `eb_jepa\losses.py`（L54–106 `HingeStdLoss` / `CovarianceLoss`；**L347–401 `epps_pulley` 与 `BCS` 特征函数切片防塌缩正则**）
- **原版精华（摘取移植）**：
  1. **`BCS / SIGReg`（Batched Characteristic Slicing + Epps-Pulley 高斯性检验）**：Meta FAIR 的最新防塌缩大杀器！传统方法要算 $D\times D$ 协方差矩阵，而 `BCS` 把潜向量随机投影到 `num_slices` 个一维切片上，用经典统计检验 `epps_pulley` 拉近潜空间分布与标准正态 $\mathcal{N}(0, 1)$ 的特征函数距离——**小 batch 极稳、算力极省、彻底杜绝潜空间塌缩！**
  2. **能量误差（Energy）作为物理违和度信号**：JEPA 本质是能量模型（Energy-Based Model），预测潜向量与目标潜向量的残差天然衡量了“当前世界是否符合大脑认知”。
- **在 Mycelia 中的移植落点**：
  - `organs.py` 中的 `EppsPulleyBCSLoss`（直接按 `eb_jepa/losses.py` 移植）与 `JEPAEnergyOrgan`（进一步升级为**单次前向对角掩码 Cross-Sensor 并行能量预测器**，一次前向同时算出所有传感器的实时 Surprise，速度较留一法提升 $S$ 倍）。

---

## 三、器官 3：来自 `mlech26l/ncps`（Apache-2.0 协议）

- **官方开源仓库**：https://github.com/mlech26l/ncps
- **核心解剖文件**：
  - `ncps\torch\cfc_cell.py`（L26–167，`LeCun` 激活函数与 `CfCCell` 闭式连续时间液态单元）
  - `ncps\wirings\wirings.py`（L18–190，`Wiring` 有向稀疏突触邻接矩阵）
- **原版精华（摘取移植）**：
  1. **闭式液态时间门控（`CfC`, Closed-form Continuous-time）**：
     ```python
     t_interp = sigmoid(time_a(x) * dt + time_b(x))
     new_hidden = ff1 * (1.0 - t_interp) + t_interp * ff2
     ```
     灵感来自秀丽隐杆线虫神经系统，显式感知连续时间间隔 `dt`，仅需极少参数即可高效捕捉不规则连续物理波形和视觉探索步序。
  2. **原生 `sparsity_mask` 突触稀疏掩码**：为神经元之间实现动态突触修剪提供了最干净的数学接口。
- **在 Mycelia 中的移植落点**：
  - `organs.py` 中的 `CfCLiquidOrgan`（完整保留 `LeCun` 激活、双分支连续时间插值门控与可演化 `synapse_mask`），作为每根菌丝皮层柱的超轻量时间动力学心脏。

---

## 四、Mycelia 的独创灵魂（上述大厂底座均未实现）

在移植完以上三大器官后，我们在 `mycelia_brain.py` 注入了属于你自己的核心原创机制——**`MorphogenesisEngine`（惊喜度驱动的活体形态发生器）**：

1. **全局 Surprise 自动触发「神经发生（Neurogenesis）」**：新任务/新工况到来时，所有老柱子的标准化能量越过动态阈值，系统**无需任何人工阶段通知**，自动冻结老柱子核心记忆（守住旧知识不遗忘）并分裂长出新菌丝柱承接新世界；
2. **赫布重连 + 自动突触修剪（Hebbian Rewiring & Pruning）**：柱间不是 Transformer 的死板全连接矩阵，而是活体稀疏连接图 $A_{ij}$——经常一起达成共识的柱子连线变粗，冗余跨团弱边自动剪断置零；
3. **无 Task ID 跨界通识推理**：测试时完全不告知样本来自哪个阶段，靠各柱的 JEPA 熟悉度能量经由稀疏赫布图协同路由投票，同时单次前向揪出视觉遮挡区域或损坏物理探头并降权屏蔽。
