<div align="center">

# Mycelia（智丝）— 通识自生长千脑神经形态框架

**融合千脑理论（Thousand Brains）、能量预测模型（EB-JEPA）与液态连续时间神经回路（CfC）的活体自演化原型框架**

*“结构决定功能，功能反过来重塑结构。”*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![零旧数据回放](https://img.shields.io/badge/持续学习-100%25_零旧数据回放-10B981.svg)](#二核心实测战绩跨越-5-个物理与视觉世界)
[![无 Task ID](https://img.shields.io/badge/在线推理-100%25_无_Task_ID-8B5CF6.svg)](#二核心实测战绩跨越-5-个物理与视觉世界)

[**English README**](README.md) | **简体中文** | [**完整演进日志**](CHANGELOG.md) | [**源码器官解剖**](ANATOMY_AND_TRANSPLANT.md) | [**开源合规声明**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia-Lite v1.0 系统架构与活体形态发生原理" width="100%"/>
</p>

## 一、为什么造 Mycelia（智丝）？

当今主流大模型（Transformer、固定骨干 JEPA）在训练前就锁死了网络结构，只能靠堆叠海量数据与旧数据回放对抗灾难性遗忘。一旦面对真实物理世界与工业监测流——**新工况不断涌现、老数据不可回放、传感器随时漂移或损坏**——固定结构模型往往新旧互相覆盖，老工况留存率直接归零（`0%`）。

**Mycelia（智丝）** 取意于自然界最具自组织生命力的**真菌菌丝网络**：
出生时仅有一根极轻量化种子微柱（**68,017 参数**），全程在**零人工阶段通知、零 Task ID、零旧数据回放**下靠五条极简生物自然律自主演化：
1. **能力驱动成熟律（Competence-Based Maturation）**：微柱既要度过基础发育期，又需在线掌握当前世界达到达标线后才进入成熟态，杜绝“没学会就乱分裂”；
2. **困惑写保护（Surprise Write-Gate / 元可塑性）**：成熟柱突遇高困惑新工况时，本能暂停权重覆写、保护短期记忆不被写坏，同时对偶发单步噪点天然免疫；
3. **自发有丝分裂（Spontaneous Mitosis）**：持续困惑溢出蓄水池时，自动锁定共享初级感官底座（仅 ~1.2K 参数）、封存母柱记忆，并分叉长出全新极轻微柱（仅 ~67K 参数）；
4. **连续突触代谢（Continuous Metabolism）**：在存活演化中持续按“用进废退”修剪冗余 `CfC` 液态突触与跨柱赫布弱连接；
5. **无 Task ID 能量共识路由与坏探头自愈屏蔽**：推理时单次前向算出所有传感器违和度，自动屏蔽漂移/损坏探头并由最熟悉当前物理流形的皮层柱主导投票。

> **颠覆性减重里程碑**：即便自发长完 **3 根完整皮层微柱（202,131 参数）**，`Mycelia-Lite` 依然**比固定结构 `FixedTransformer`（230,694）轻 12.4%，比 `FixedJEPA`（619,782）轻 67.4%（轻 3.1 倍）**——却在 **COMSOL Multiphysics 5.4 真实有限元（FEM）** 与 **GitHub 真实水循环台架（`waico/SKAB`）** 上全面反杀固定基线 **+45% ~ +65%**！

---

## 二、核心实测战绩（跨越 5 个物理与视觉世界）

> 下列全部实验均在 **100% 零旧数据回放（Replay-Free）**、**100% 无 Task ID**、**零人工阶段切分信号** 严苛条件下测得，且全部使用**同一套一字未改的大脑内核**。

| 实验世界 / 真实数据源 | 对比模型 | 最终总参数量 | 自发分裂记录 | 未见测试综合准确率 | 各纪元终态留存 | 重度坏探头 / 遮挡准确率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL 5.4 真实有限元 (FEM)** *(v0.6)*<br>180 组非结构三角网格 BDF 隐式瞬态求解（20 训练 / 10 未见测试 Run），8 探针、360° 随机旋转，3 纪元 6 工况 × 200 步 | **`Mycelia-Lite`** | **202,131** *(轻于 TF 12.4%)* | Step 67 (`8.72σ`)<br>Step 134 (`2.84σ`) | **98.19%**<br>*(Step 180 峰值 **99.9%**)* | **99.2% / 96.3% / 99.2%** | **64.17%** *(90% 故障)* |
| | `FixedTransformer` | 230,694 | 固定结构 | 33.33% | 0.0% / 0.0% / 100% | 26.46% |
| | `FixedJEPA` | 619,782 | 固定结构 | 33.33% | 0.0% / 0.0% / 100% | 20.21% |
| **GitHub 开源水循环真实台架 `waico/SKAB`** *(v0.6)*<br>46,806 条 1Hz 物理传感器实测 × 8 传感器，严格按独立实验 CSV 文件划分未见测试，2 纪元 4 状态 × 140 步 | **`Mycelia-Lite`** | **135,010** *(轻于 TF 41.4%)* | Step 71 (`3.50σ`) | **91.56%** | **85.9% → 85.9%（0.0% 遗忘！）**<br>Era 2：**97.2%** | **79.75%** *(85% 故障)* |
| | `FixedTransformer` | 230,500 | 固定结构 | 45.78% | 严重遗忘 | 43.50% |
| | `FixedJEPA` | 619,588 | 固定结构 | 37.66% | 严重遗忘 | 32.50% |
| **GPU 2D ADR-PDE 多物理场** *(v0.5)*<br>10,200 条严格 $\text{CFL}\le 0.42$ 瞬态场，8 探针，3 纪元 × 200 步 | **`Mycelia-Lite`** | **202,131** | Step 67 (`6.55σ`)<br>Step 135 (`2.24σ`) | **95.83%** | **99.6% / 97.5% / 90.4%** | **62.29%** *(90% 故障)* |
| | `FixedTF` / `FixedJEPA` | 231K / 620K | 固定结构 | 33.33% / 33.33% | 0% / 0% / 100% | 20.21% / 20.21% |
| **6 测点连续物理监测** *(v0.4)*<br>9,000 条不规则 $\Delta t$ 样本流，3 纪元 × 200 步 | **`Mycelia v0.4`** | 595,683 | Step 67 (`6.44σ`)<br>Step 134 (`4.10σ`) | **98.75%** | **96.7% / 100.0% / 99.6%** | **86.46%** |
| **2D 视觉局部探索（3 种子均值）** *(v0.2)*<br>360° 随机旋转 + 大块遮挡持续学习 | **`Mycelia v0.2`** | ~950K (4 柱) | 3/3 自动 2→4 柱 | **72.2%** *(旧类 74.7%)* | 旧类 74.7% vs 基线 **0.0%** | 31.3% *(基线 26.7%~29.9%)* |

---

## 三、核心科研可视化成果（COMSOL 5.4 + Origin 2024 出版级实拍）

### 1. COMSOL Multiphysics 5.4 真实有限元 6 工况物理场云图与 8 探针空间布设
<p align="center">
  <img src="v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 工况云图" width="96%"/>
</p>

### 2. 无干预自生长、零遗忘与模型“边长边瘦”证据（Origin 2024 白底 300+ DPI）
| COMSOL 5.4 真 FEM 准确率与故障探头鲁棒性 | COMSOL 5.4 困惑度脉冲触发 1→2→3 柱自发分裂 |
| :---: | :---: |
| <img src="Origin_v06_Fig1_COMSOL_FEM_Accuracy.png" width="100%"/> | <img src="Origin_v06_Fig3_COMSOL_Morphogenesis_DualY.png" width="100%"/> |
| **GitHub `waico/SKAB` 真实水循环台架（0.0% 遗忘！）** | **全程轻于 FixedTF 基准线 + 液态突触代谢锯齿** |
| <img src="Origin_v06_Fig4_SKAB_Real_WaterLoop.png" width="100%"/> | <img src="Origin_v05_Fig4_Lite_Params_And_Synapses.png" width="100%"/> |

> 仓库已随附 6 个可双击在 COMSOL 5.4 打开的原生 `.mph` 模型（`comsol_sim/comsol_regime0..5.mph`）与多份可二次编辑的 Origin 2024 原生 `.opju` 工程文件。

---

## 四、30 秒零门槛快速体验（支持 GPU / 笔记本 CPU）

```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -r requirements.txt

# 30 秒极速实测：在内置 COMSOL 5.4 真有限元数据集上亲眼见证 1→2→3 柱自发分裂与抗遗忘
python quick_demo.py
```

### 复现全量科研实验
```bash
# v1.1 SCI Q1 统计补强套件：5 随机种子 × 5 模型（含 EWC/LwF）+ 阈值敏感性 + CPU/GPU 边缘测速
python run_v11_sci_reinforcement.py --skab-dir external_data/SKAB/data

# v0.6 Track A：200 步 COMSOL 5.4 真有限元全量复现（开箱即跑）
python run_v06_comsol_skab_experiment.py --skip-skab

# v0.6 Track A + Track B：叠加 GitHub 开源水循环真实台架 waico/SKAB（需单独克隆）
git clone https://github.com/waico/SKAB.git external_data/SKAB
python run_v06_comsol_skab_experiment.py --skab-dir external_data/SKAB/data

# v0.5：200 步 GPU 2D ADR-PDE 与轻量化对比
python run_v05_pde_experiment.py

# v0.4：200 步物理 + 视觉双世界长周期自然演化
python autonomous_evolution.py
```

---

## 五、开源底座移植与合规署名

本项目在严谨解剖三大国际开源项目源码后进行模块化移植，所有引用与协议边界详见 [NOTICE.md](NOTICE.md) 与 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md)：

| 本项目模块 | 借鉴/移植来源 | 开源协议 | 说明 |
| :--- | :--- | :---: | :--- |
| `cmp_protocol.py` | [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) | MIT | 统一皮层消息协议（CMP）可微张量化 + E(2) 旋转不变参考系 |
| `organs.py` | [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) | Apache-2.0 | Epps-Pulley BCS 特征函数防塌缩 + 单次并行跨传感器能量雷达 |
| `organs.py` | [`mlech26l/ncps`](https://github.com/mlech26l/ncps) | Apache-2.0 | 闭式连续时间液态单元 CfC + 动态 `synapse_mask` 突触剪枝 |
| `mycelia_lite.py` / `mycelia_brain.py` | **Mycelia 原创核心** | MIT | 共享冻结底座、困惑写保护、能力驱动成熟、自发分裂、赫布重连与无 Task ID 路由 |
| `v06_real_worlds.py` *(仅评测加载)* | [`waico/SKAB`](https://github.com/waico/SKAB) | GPL-3.0 | 外部开源水循环实测基准（本仓库不附带其数据文件，仅在用户本地克隆后只读评测） |

---

## 六、保持清醒：当前局限性与后续演进方向

1. **高维复杂视觉模态仍逊于物理传感器流**：在 2D 重度遮挡视觉演化中，纯从零发育的浅层卷积底座表现（`31.3%–36.5%`）显著低于物理/COMSOL/SKAB 监测任务（`91.6%–98.8%`），后续接入冻结的视觉基础特征底座（如轻量 DINOv2 / ConvNeXt）是关键突破口；
2. **超长寿命（50~100+ 纪元）的柱合并与睡眠巩固**：当前每遇全新纪元长出一根 ~67K 微柱，面向终身学习还需引入“离线睡眠蒸馏合并”机制以防柱数无限线性增长；
3. **极微弱分布漂移的预测误差协同感知**：面对输入分布几乎重叠、仅语义标签漂移的隐性工况变化，可进一步融合生物多巴胺预测误差信号（RPE）与无监督流形困惑度协同触发写保护。
