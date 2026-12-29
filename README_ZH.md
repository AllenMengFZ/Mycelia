<div align="center">

# Mycelia（智丝）`v2.0` — 通识自生长千脑神经形态框架

**融合千脑理论（Thousand Brains）、能量预测模型（EB-JEPA）与液态连续时间神经回路（CfC）的活体自演化开源 PyTorch 框架**

*“结构决定功能，功能反过来重塑结构。”*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](pyproject.toml)
[![零旧数据回放](https://img.shields.io/badge/持续学习-100%25_零旧数据回放-10B981.svg)](#二核心实测战绩主流-ai-视觉基准--真实多物理场)
[![无 Task ID](https://img.shields.io/badge/在线推理-100%25_无_Task_ID-8B5CF6.svg)](#二核心实测战绩主流-ai-视觉基准--真实多物理场)
[![零边界自发分裂](https://img.shields.io/badge/形态发生-零时代边界自发分裂-F59E0B.svg)](#二核心实测战绩主流-ai-视觉基准--真实多物理场)

[**English README**](README.md) | **简体中文** | [**完整演进日志**](CHANGELOG.md) | [**源码器官解剖**](ANATOMY_AND_TRANSPLANT.md) | [**开源合规声明**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia 系统架构与活体形态发生原理" width="100%"/>
</p>

## `v2.0` 重大升级亮点

- **正式攻克国际主流 AI 持续学习基准 —— 10 时代 Split-CIFAR-100（100 类，3 随机种子，自监督 `DINOv2-ViT-S/14`）**：
  - **27/27 全盲精准自发分裂**：3 个随机种子 × 9 次时代切换全部自主精准触发 `1 → 10` 微柱生长（0 边界提示、0 Task ID、0 旧图回放），10 根完整微柱总可训练参数仅 **1.43M**（比 ViT-S 轻 15 倍、比 ViT-B 轻 60 倍）。
  - **纯净 100 类达 `83.43 ± 0.11%`**：较 `v1.1` 直接移植版（`55.98%`）暴涨 **`+27.45%`**，大幅碾压享有“上帝边界提示”的 `LwF (14.34%)`、`EWC (10.06%)` 与 `Naive (9.86%)`，稳压 `NCM-CLS (81.25%)` **`+2.18%`**，逼平静态白化表 `Whitened-NCM-CLS (83.66%)`（且第 1 时代 `85.5%` vs 第 10 时代 `86.2%`，**跨 10 时代几乎零灾难性遗忘**）。
  - **真 RGB 像素重度遮挡（44.4% 图像面积毁损）反超非持续学习 Joint 上界**：`Mycelia v2.0` 达 **`57.18 ± 0.23%`**，**反超 100 类全量混训的 `Joint Upper-Bound MLP (54.66%)` 高达 `+2.52%`**；无监督 JEPA 跨块雷达在从未被告知遮挡位置的前提下，将遮挡图像块权重自动压低 **`9.10×`（33% 遮挡）/ `4.31×`（44% 遮挡）**！
- **升级为标准可安装 PyTorch 开源库（`mycelia/` + `pyproject.toml`）**：
  - 支持 `pip install -e .`，提供清晰高层 API（`from mycelia import MyceliaCorticalBrain, MyceliaLiteBrain, CorticalPacket`）与 **7 项核心自动化单元测试**，同时 100% 向下兼容全部 `v0.1–v1.1` 实验脚本。
- **通用底座在线无回放白化路由（彻底根治多柱“黑洞吞噬”）**：
  - 仅凭各柱在自身生命期内累积的紧致类内散度矩阵（零旧样本存储）实时合成全局白化算子 $W = \Sigma_{\text{reg}}^{-1/2}$，将 10 柱无 Task-ID 路由准确率从 `56.27%` 跃升至 **`84.72%`**，10 根微柱负载极其均衡（每柱分得 `933–1,058 / 1,000` 张测试图）。

---

## 一、为什么造 Mycelia（智丝）？

当今主流大模型（Transformer、固定骨干 JEPA）在训练前就锁死了网络结构，只能靠海量旧数据回放对抗灾难性遗忘。一旦面对真实世界持续演化——**新类别/新工况不断涌现、老数据不可回放、传感器或视觉画面局部损坏/遮挡**——固定结构模型要么灾难性遗忘归零，要么必须昂贵重训。

**Mycelia（智丝）** 取意于自然界最具自组织生命力的**真菌菌丝网络**，靠五条极简生物自然律让**结构与经验共同演化**：
1. **能力驱动成熟律**：微柱先完成基础发育与在线掌握达标，杜绝“未学会前乱分裂”；
2. **双通道自由能惊喜度 + 生物 LIF 漏积分写保护**：融合无监督感官流形陌生度与更新前预测误差惊喜度（RPE），遇高惊喜新流瞬间暂停旧权重覆写；
3. **自发有丝分裂（Neurogenesis）**：持续困惑溢出蓄水池时，锁定共享感官底座、封存母柱记忆，并长出全新极轻微柱（边缘物理 `~67K` / 百类视觉 `~143K`）；
4. **连续突触代谢**：存活期内持续按幅值修剪冗余 `CfC` 液态突触与跨柱弱连接；
5. **无 Task ID 能量路由 & 单次并行 JEPA 坏块屏蔽**：单次前向自动识别并屏蔽故障探头或遮挡图像块，同时把样本路由到最匹配的皮层微柱。

---

## 二、核心实测战绩（主流 AI 视觉基准 + 真实多物理场）

> 下列全部 Mycelia 结果均在 **100% 零旧数据回放**、**100% 无 Task ID**、**零人工时代边界信号** 下实测获得。

### 赛道 1：主流 AI 持续学习基准 —— 10 时代 Split-CIFAR-100（`v2.0`，3 种子均值 ± 标准差，`DINOv2-ViT-S/14`）

| 对比模型 | 时代边界提示 | 可训练参数量 | 自发分裂（3 种子） | 纯净 100 类 | 33.3% 真像素遮挡 | 44.4% 真像素遮挡 | JEPA 干净/遮挡权重比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Joint Upper-Bound MLP（非持续学习上界）* | *全量混训* | *710K* | *固定结构* | *87.76%* | *66.58%* | *54.66%* | — |
| **`Mycelia v2.0 (Foveal10)`** | **0（全盲）** | **1.43M (10 柱)** | **9/9 精准 (27/27)** | **`83.43 ± 0.11%`** | **`66.20 ± 0.09%`** | **`57.18 ± 0.23%`** *(反超 Joint +2.52%!)* | **`9.10× / 4.31×`** |
| *└ 消融：`Foveal10` 关闭 JEPA 门控* | 0（全盲） | 1.43M | 9/9 精准 | 83.53 ± 0.09% | 65.39 ± 0.26% *(↓0.81%)* | 55.95 ± 0.49% *(↓1.23%)* | 1.00× |
| **`Mycelia v2.0 (9-Patch 纯空间块)`** | **0（全盲）** | **1.43M (10 柱)** | **9/9 精准 (27/27)** | **`81.14 ± 0.26%`** | **`62.61 ± 0.38%`** *(超 WNCM-Patch)* | **`51.92 ± 0.14%`** *(超 WNCM-Patch)* | **`7.34× / 4.00×`** |
| *└ 消融：`9-Patch` 关闭 JEPA 门控* | 0（全盲） | 1.43M | 9/9 精准 | 81.75 ± 0.09% | 60.89 ± 0.34% *(↓1.72%)* | 48.79 ± 0.55% *(↓3.13%)* | 1.00× |
| `Whitened-NCM (DINOv2 CLS)` *(静态白化表)* | 无需 | 186K | 静态查表 | 83.66 ± 0.00% | 66.63 ± 0.00% | 58.00 ± 0.00% | — |
| `Whitened-NCM (PatchAvg)` *(静态白化表)* | 无需 | 186K | 静态查表 | 82.19 ± 0.00% | 62.29 ± 0.00% | 50.99 ± 0.00% | — |
| `NCM (DINOv2 CLS)` *(静态类均值)* | 无需 | 38.4K | 静态查表 | 81.25 ± 0.00% | 63.47 ± 0.00% | 54.54 ± 0.00% | — |
| `Mycelia v1.1 (原版直接移植)` | 0（全盲） | 1.33M (10 柱) | 9/9 精准 | 55.98 ± 0.83% | 36.47 ± 1.13% | 24.96 ± 1.69% | — |
| `LwF` *(上帝边界提示)* | **有（作弊）** | 710K | 固定结构 | 14.34 ± 0.10% | 11.32 ± 0.47% | 10.04 ± 0.42% | — |
| `EWC` *(上帝边界提示)* | **有（作弊）** | 710K | 固定结构 | 10.06 ± 0.35% | 9.30 ± 0.11% | 8.72 ± 0.04% | — |
| `Naive Fine-Tune` | 无 | 710K | 固定结构 | 9.86 ± 0.06% | 9.17 ± 0.06% | 8.56 ± 0.04% | — |

> **10 柱推理速度**：批量 `B=64` 仅 **`0.737 ms/图`（CPU）**、**`0.857 ms/图`（GPU）**；单张 `B=1` CPU 为 **`22.4 ms`（45 Hz）**。

### 赛道 2：真实多物理场有限元与工业传感器流（`v0.5–v1.1`，5 种子统计套件）

| 真实物理/工业数据源 | 对比模型 | 最终参数量 | 自发分裂 | 未见多纪元综合 | 旧纪元遗忘率 | 重度坏探头准确率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL 5.4 真有限元（5 种子）** *(v1.1)*<br>180 组真 FEM 瞬态解、8 探针、360° 旋转、3 纪元 | **`Mycelia-Lite`** | **202,131** *(轻于 TF 12.4%)* | **5/5 精准 `[67, 134]`** | **`92.58 ± 2.60%`**<br>*(v0.6 峰值 99.9%)* | 几乎零遗忘 | **`70.88 ± 6.09%`** *(90% 故障)* |
| | `LwF` / `EWC` *(上帝边界)* | 230,694 | 固定结构 | 37.06% / 33.33% | 严重遗忘 | 24.5% / 22.9% |
| | `FixedTF` / `FixedJEPA` | 231K / 620K | 固定结构 | 33.33% / 33.33% | 0.0% / 0.0% / 100% | 26.5% / 20.2% |
| **真实水循环 `waico/SKAB`（5 种子）** *(v1.1)*<br>46,806 条 1Hz 实测 × 8 传感器，独立未见文件 | **`Mycelia-Lite`** | **148.4K 均值** *(轻于 TF 35.6%)* | **5/5 Era-2 分裂** | **`78.38 ± 10.03%`**<br>*(v0.6 单次 91.56%)* | **`1.00 ± 1.57%` 遗忘**<br>*(较单通道降 26 倍!)* | **`64.10 ± 9.04%`** *(85% 故障)* |
| | `LwF` / `EWC` / `FixedTF` / `FixedJEPA` | 231K–620K | 固定结构 | 49.3%–50.1% | 严重遗忘 | 32.5%–43.5% |
| **GPU 2D ADR-PDE 多物理场** *(v0.5)* | **`Mycelia-Lite`** | **202,131** | Step 67 / 135 | **`95.83%`** | **99.6% / 97.5% / 90.4%** | **`62.29%`** *(基线 20.21%)* |

---

## 三、核心科研可视化成果（Origin 2024 白底 300+ DPI 出版级实拍）

### 1. `v2.0` 主流 AI 视觉持续学习：10 时代 Split-CIFAR-100 与真像素遮挡
| 10 时代 Split-CIFAR-100（3 种子均值） | 1→10 柱精准阶梯自发分裂与 9 道惊奇红脉冲 |
| :---: | :---: |
| <img src="Origin_v20_Fig1_SplitCIFAR100_10Era_Curves.png" width="100%"/> | <img src="Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY.png" width="100%"/> |
| **真 RGB 像素遮挡压测（44% 处反超非持续学习 Joint MLP！）** | **COMSOL 5.4 真有限元 5 种子对比 EWC / LwF（`v1.1`）** |
| <img src="Origin_v20_Fig3_CIFAR100_Pixel_Occlusion.png" width="100%"/> | <img src="Origin_v11_Fig1_COMSOL_5Seed_vs_EWC_LwF.png" width="100%"/> |

### 2. COMSOL 5.4 真实有限元 6 工况云图与真实水循环台架
<p align="center">
  <img src="v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 工况云图" width="96%"/>
</p>

---

## 四、快速安装与 15 行代码接入任意任务

```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -e .                          # 安装核心 PyTorch 包
pip install -e ".[vision]"                # 可选：用于运行 Split-CIFAR-100 等视觉基准
python -m unittest discover -s tests -v   # 运行全部 7 项核心自动化单测（约 2.5 秒）

# 30 秒体验内置 COMSOL 5.4 真有限元自生长 Demo
python quick_demo.py

# 复现 v2.0 3 种子 10 时代 Split-CIFAR-100 + 真像素遮挡全套基准
python run_v20_cifar100_benchmark.py --backbone dinov2_vits14 --seeds 2026 2027 2028

# 复现 v1.1 5 种子 COMSOL + SKAB 统计套件
git clone https://github.com/waico/SKAB.git external_data/SKAB
python run_v11_sci_reinforcement.py --skab-dir external_data/SKAB/data
```

---

## 五、开源移植与合规署名

详见 [NOTICE.md](NOTICE.md) 与 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md)：
- [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) (MIT) → `mycelia/protocol.py`（CMP 可微协议与 E(2) 参考系）
- [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) (Apache-2.0) → `mycelia/organs.py`（Epps-Pulley BCS 防塌缩 + 跨传感器 JEPA 能量雷达）
- [`mlech26l/ncps`](https://github.com/mlech26l/ncps) (Apache-2.0) → `mycelia/organs.py`（闭式连续时间液态单元 `CfC` 与动态突触剪枝）
- [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2) (Apache-2.0) → `mycelia/vision_stem.py`（按需加载的冻结自监督视觉主干，不随仓库分发）
- [`waico/SKAB`](https://github.com/waico/SKAB) (GPL-3.0) → `v06_real_worlds.py`（仅在用户本地单独克隆后只读评测，仓库不含任何 SKAB 数据或源码）

---

## 六、保持清醒：当前边界与下一代演进路线

1. **纯净静态分类 vs 静态查表器**：在无遮挡、纯静态的 Split-CIFAR-100 上，`Mycelia v2.0 (83.43%)` 已基本追平静态白化原型表（`Whitened-NCM-CLS 83.66%`）。Mycelia 的真正结构优势不在于替代静态查表器，而在于**无边界自发模块化生长 + 局部严重遮挡/故障自愈（JEPA 门控）+ 液态连续时间动力学（CfC）**；
2. **超长周期（50–100+ 时代）柱数收敛**：10–20 时代内每柱 ~143K 极其轻便，但面向终身学习仍需引入**离线“睡眠期”相似柱蒸馏合并**机制，使参数增长呈次线性收敛；
3. **迈向无标签具身闭环控制（下一里程碑方向 B）**：当前分类流中的双通道惊奇用到了预更新分类 RPE；下一步计划将 RPE 升级为**动作条件下的下一帧物理状态世界模型预测误差**，在零标签连续物理控制（如重力/摩擦/执行器损伤突变环境）中实现真正的“感知-分裂-控制”闭环！
