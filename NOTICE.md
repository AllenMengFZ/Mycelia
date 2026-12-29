# Open-Source Notices, Licenses & Attributions (开源引用与合规声明)

**Mycelia（智丝）** 是一个独立设计的通识自生长神经形态原型框架。本项目在架构设计与核心组件实现中明确借鉴、适配并移植了以下优秀开源项目与学术论文的思想，特此规范署名并遵守其各自开源协议：

---

## 1. Thousand Brains Project — `tbp.monty`
- **Repository**: https://github.com/thousandbrainsproject/tbp.monty
- **Copyright**: Copyright (c) 2021-2024 Numenta Inc.; Copyright (c) 2025-2026 Thousand Brains Project
- **License**: MIT License
- **Borrowed / Adapted Components**:
  - Cortical Messaging Protocol (`CMP`, `src/tbp/monty/cmp.py`) 统一消息抽象（分离空间形态特征 `morphological`、非形态内容特征 `non_morphological` 与动态置信度 `confidence`）；
  - Sensor Module (`SM`) 与 Learning Module (`LM`) 解耦及分布式皮层柱投票思想。
- **Modifications**: 将原版基于字典与 `habitat-sim` 的非微分消息重写为领域无关的 PyTorch 可微张量协议 `CorticalPacket`（见 `cmp_protocol.py`）。

## 2. Meta FAIR — `eb_jepa` (Energy-Based JEPA)
- **Repository**: https://github.com/facebookresearch/eb_jepa
- **Copyright**: Copyright (c) Meta Platforms, Inc. and affiliates.
- **License**: Apache License, Version 2.0
- **Borrowed / Adapted Components**:
  - `BCS` (Batched Characteristic Slicing) 与 `epps_pulley` 特征函数高斯性防塌缩正则（`eb_jepa/losses.py` L347–401）；
  - `HingeStdLoss` / `CovarianceLoss` 方差-协方差正则与潜空间能量预测框架（`eb_jepa/jepa.py`, `eb_jepa/losses.py`）。
- **Modifications**: 移除了分布式通信强依赖以适配单机多场景运行，并扩展为单次前向对角掩码 Cross-Sensor 并行能量预测器与在线陌生度（Surprise）探测雷达（见 `organs.py`）。

## 3. MIT CSAIL — `ncps` (Neural Circuit Policies)
- **Repository**: https://github.com/mlech26l/ncps
- **Copyright**: Copyright (c) 2020-2022 Mathias Lechner and Ramin Hasani
- **License**: Apache License, Version 2.0
- **Borrowed / Adapted Components**:
  - `CfCCell` 闭式连续时间液态门控更新公式及 `LeCun` 激活函数（`ncps/torch/cfc_cell.py`）；
  - 稀疏突触邻接矩阵 `Wiring` 与 `sparsity_mask` 思想（`ncps/wirings/wirings.py`）。
- **Modifications**: 封装为支持批量多传感器轨迹并行推进及动态稀疏修剪的轻量皮层柱动力学单元 `CfCLiquidOrgan`（见 `organs.py`）。

## 4. External Open-Source Evaluation Benchmarks & Optional Foundation Backbones (外部开源评测基准与可选基础底座声明)
- **Alibaba Qwen Team — `Qwen2.5-1.5B-Instruct` (Open Chinese/Multilingual LLM Backbone)**
  - **Repository**: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
  - **License**: Apache License, Version 2.0
  - **Usage**: 在 `mycelia/llm_brain.py`、`run_v22_llm_qwen_benchmark.py` 与 `chat_mycelia_llm.py` 中作为可选冻结语言模型底座按需下载至 `.gitignore` 忽略目录 `external_data/models/`，本仓库不分发模型权重文件。
- **HuggingFaceTB — `SmolVLM-500M-Instruct` (Open Multimodal Vision-Language Foundation Backbone)**
  - **Repository**: https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct
  - **License**: Apache License, Version 2.0
  - **Usage**: 在 `mycelia/vlm_brain.py` 与 `run_v21_vlm_multimodal.py` 中作为可选冻结多模态视觉语言底座按需下载至 `.gitignore` 忽略目录 `external_data/models/`，本仓库不分发模型权重文件。
- **Meta FAIR — `DINOv2` (Self-Supervised Vision Foundation Backbone)**
  - **Repository**: https://github.com/facebookresearch/dinov2
  - **License**: Apache License, Version 2.0
  - **Usage**: 在 `mycelia/vision_stem.py` 与 `run_v20_cifar100_benchmark.py` 中作为可选冻结自监督视觉主干按需经 `torch.hub` 下载加载，本仓库不分发模型权重文件。
- **CIFAR-100 Dataset (Krizhevsky, 2009)**
  - **Usage**: 在 `run_v20_cifar100_benchmark.py` 中经 `torchvision.datasets.CIFAR100` 按需下载至 `.gitignore` 忽略目录 `external_data/`，本仓库不包含原始数据集文件。
- **Skoltech Anomaly Benchmark (`waico/SKAB`)**
  - **Repository**: https://github.com/waico/SKAB
  - **Authors**: Iurii D. Katser and Vyacheslav O. Kozitsin (Skolkovo Institute of Science and Technology, 2020)
  - **License**: GNU General Public License v3.0 (GPL-3.0)
  - **Usage & Separation Notice**: 本仓库**不包含、不分发**任何 SKAB 原始 CSV 数据文件或 SKAB 源代码，仅在独立基准评估脚本 `v06_real_worlds.py` 中以只读方式引用用户自行克隆的 SKAB 公开水循环测试台架 CSV 数据集（通过 `--skab-dir` 或环境变量 `SKAB_DATA_DIR` 指定），以确保 Mycelia 核心框架许可证洁净合规。

## 5. Foundational Academic References (理论参考文献)
- Hawkins, J., et al. *A Framework for Intelligence and Cortical Function Based on Grid Cells in the Neocortex* (Thousand Brains Theory, Frontiers in Neural Circuits, 2019).
- LeCun, Y. *A Path Towards Autonomous Machine Intelligence* (JEPA, OpenReview, 2022).
- Bardes, A., Ponce, J., & LeCun, Y. *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning* (ICLR 2022).
- Hasani, R., Lechner, M., et al. *Closed-form Continuous-time Neural Networks* (Nature Machine Intelligence, 2022).
- Rusu, A. A., et al. *Progressive Neural Networks* (2016); Yoon, J., et al. *Lifelong Learning with Dynamically Expandable Networks* (ICLR 2018); Evci, U., et al. *Rigging the Lottery: Making All Tickets Winners (RigL)* (ICML 2020).
