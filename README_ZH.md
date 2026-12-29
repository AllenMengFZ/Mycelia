<div align="center">

# Mycelia（智丝）`v2.2` — 轻量级零回放自生长皮层持续学习框架

**一套统一的生物形态发生内核，横跨真实多物理场、百类视觉遮挡、多模态 VLM 与中文大语言模型（LLM）**

*“结构决定功能，功能反过来重塑结构。”*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](pyproject.toml)
[![零旧数据回放](https://img.shields.io/badge/持续学习-100%25_零旧数据回放-10B981.svg)](#二跨-4-大世界实测战绩同一套生物生长法则)
[![无 Task ID](https://img.shields.io/badge/在线推理-100%25_无_Task_ID-8B5CF6.svg)](#二跨-4-大世界实测战绩同一套生物生长法则)
[![零边界自发分裂](https://img.shields.io/badge/形态发生-零时代边界自发分裂-F59E0B.svg)](#二跨-4-大世界实测战绩同一套生物生长法则)

[**English README**](README.md) | **简体中文** | [**完整演进日志**](CHANGELOG.md) | [**源码器官解剖**](ANATOMY_AND_TRANSPLANT.md) | [**开源合规声明**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_hero_contrast_zh.png" alt="Mycelia-LLM 智丝自生长大脑 vs 普通连续 LoRA 真实对比" width="100%"/>
</p>

## 一、30 秒看懂 Mycelia（智丝）解决什么真痛点

当你对一个固定神经网络或普通 LoRA 连续微调多个新领域、又不回放旧数据时，两场灾难会同时爆发：**旧领域迅速遗忘归零**，更致命的是**原版日常通用智商也会被彻底洗脑**（如上图真实日志所示：普通连续 LoRA 学完 3 个中文领域后，连“西红柿炒鸡蛋”和“鸡兔同笼”都被胡说成了修仙奇物鉴宝！）。

**Mycelia（智丝）** 保持**单份冻结基础底座**，靠四项机制在单卡 8GB 笔记本上自主长出极轻皮层微柱（物理 `~67K` / 百类视觉 `~143K` / 大模型热插拔 LoRA `~2.1M`，仅占底座 `0.14%–0.41%`）：
1. **零人工边界自发分裂**：融合**在线白化感官流形陌生度 + 更新前预测误差 RPE**构成双通道自由能惊喜，经真正生物 **LIF 漏积分器**与**困惑写保护**暂停旧权重覆写，持续溢出时自动封存旧柱并长出新柱；
2. **100% 零旧数据回放 & 无 Task ID 路由**：不存任何旧图或旧文本，仅凭每柱紧致散度统计量实时合成全局白化算子 $W = \Sigma_{\text{reg}}^{-1/2}$，根治多柱路由坍缩；
3. **单次并行 JEPA 坏传感器 / 遮挡块自愈**：无监督跨传感器预测雷达在 33% 真 RGB 像素遮挡下将坏块权重压低 **`9.10×`**，44% 遮挡下反杀全量混训的 Joint 上界；
4. **原生底座零损伤兜底（`disable_adapter()` 误差 `0.000000`）**：面对日常通用问题自动关闭所有专有 LoRA 旁路，**100% 保住原生 Qwen / SmolVLM 的通用智商**！

---

## 快速上手（单卡消费级笔记本 / CPU 即装即跑）

```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -e .                          # 安装核心 PyTorch 包
python -m unittest discover -s tests -v   # 2 秒跑完全部 7 项核心自动化单测

# 1）30 秒零外部下载体验：内置 COMSOL 5.4 真有限元自发分裂 Demo（GPU/CPU 均可）
python quick_demo.py

# 2）方案 A（v2.2）：Qwen2.5-1.5B 中文 3 领域自生长大脑 + 现场中文聊天（Windows 可直接双击 .bat）
pip install -e ".[vlm]"
python run_v22_llm_qwen_benchmark.py --steps-per-era 30 --batch-size 4
python chat_mycelia_llm.py

# 3）方案 B（v2.1）：SmolVLM-500M 多模态看图自生长大脑 + 现场传图聊天（<2GB 显存）
python run_v21_vlm_multimodal.py --steps-per-era 40 --batch-size 4
python chat_mycelia_vlm.py

# 4）方案 C（v2.0）：3 随机种子 10 时代 Split-CIFAR-100 + 真 RGB 像素遮挡压测
pip install -e ".[vision]"
python run_v20_cifar100_benchmark.py --backbone dinov2_vits14 --seeds 2026 2027 2028
```

---

## 二、跨 4 大世界实测战绩（同一套生物生长法则）

> 全部 Mycelia 结果均在 **100% 零旧数据回放、100% 无 Task ID、零时代边界信号** 下测得；原始日志与可编辑 Origin 2024 `.opju` 工程均归档在 [`results/`](results/)。

### 赛道 A（`v2.2`）：中文大语言模型自生长持续学习（`Qwen2.5-1.5B-Instruct`，8GB 显存）

| 对比模型 | 时代边界 | LoRA 参数 | 自发分裂 | 时代 1（安全应急） | 时代 2（DSL 编译） | 时代 3（星穹工坊） | 未见日常中文常识与数学（`GenClean`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-LLM`（3 柱自生长）** | **0（全盲）** | **6.54M** *(0.42%)* | **Step 31 (`8.01σ`)<br>Step 61 (`9.50σ`)** | **`75.0%`** *(路由/协议 100%)* | **`87.5%`** *(路由 100%)* | **`75.0%`** *(路由 100%)* | **`100.0%`**（100% 回退原生冻结 Qwen！） |
| `普通连续 LoRA`（单 LoRA） | 无 | 2.18M | 固定 | **0.0%** *(彻底串台!)* | **6.2%** *(忘光!)* | 68.8% | **25.0%**（75% 日常题被洗脑成奇物鉴宝！） |
| `原版冻结 Qwen2.5-1.5B` | 无需 | 0 | 冻结 | 0.0% | 31.2% | 0.0% | 100.0%（零专有领域能力） |

### 赛道 B（`v2.1`）：原生多模态视觉语言大脑（`SmolVLM-500M-Instruct`，<2GB 显存）

| 对比模型 | 时代边界 | LoRA 参数 | 自发分裂 | 时代 1 (海洋真图) | 时代 2 (车队真图) | 时代 3 (COMSOL 云图) | 三时代精确均值 | 未见日常通用视觉问答 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-VLM`（3 柱自生长）** | **0（全盲）** | **6.24M** *(1.23%)* | **Step 41 (`8.71σ`)<br>Step 81 (`9.21σ`)** | **`62.0%`** *(路由 100%)* | **`90.0%`** *(路由 100%)* | **`70.8%`** *(路由 100%)* | **`74.3%`** *(格式 100%)* | **`100%` 回退原生冻结底座** |
| `普通连续 LoRA`（单 LoRA） | 无 | 2.08M | 固定 | **2.0%** *(忘光!)* | **14.0%** *(严重遗忘!)* | 95.8% | 37.3% | 把城堡照串台胡说成 FEM 裂隙术语！ |
| `原版冻结 SmolVLM-500M` | 无需 | 0 | 冻结 | 0.0% | 0.0% | 0.0% | 0.0% | 100% 流畅（零专有领域能力） |

### 赛道 C（`v2.0`）：主流 AI 视觉持续学习 — 10 时代 Split-CIFAR-100（100 类，3 种子，`DINOv2-ViT-S/14`）

| 对比模型 | 时代边界 | 可训练参数 | 3 种子自发分裂 | 纯净 100 类 | 33.3% 真像素遮挡 | 44.4% 真像素遮挡 | JEPA 干净/遮挡权重比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Joint Upper-Bound MLP（非持续）* | *全量混训* | *710K* | *固定* | *87.76%* | *66.58%* | *54.66%* | — |
| **`Mycelia v2.0 (Foveal10)`** | **0（全盲）** | **1.43M (10柱)** | **27/27 精准** | **`83.43 ± 0.11%`** | **`66.20 ± 0.09%`** | **`57.18 ± 0.23%`** *(反超 Joint +2.52%!)* | **`9.10× / 4.31×`** |
| **`Mycelia v2.0 (9-Patch 纯空间)`** | **0（全盲）** | **1.43M (10柱)** | **27/27 精准** | **`81.14 ± 0.26%`** | **`62.61 ± 0.38%`** *(超 WNCM-Patch)* | **`51.92 ± 0.14%`** *(超 WNCM-Patch)* | **`7.34× / 4.00×`** |
| `Whitened-NCM (DINOv2 CLS)` | 静态查表 | 186K | 静态 | 83.66 ± 0.00% | 66.63 ± 0.00% | 58.00 ± 0.00% | — |
| `NCM (DINOv2 CLS)` | 静态查表 | 38.4K | 静态 | 81.25 ± 0.00% | 63.47 ± 0.00% | 54.54 ± 0.00% | — |
| `Mycelia v1.1 (原版直接移植)` | 0（全盲） | 1.33M | 27/27 精准 | 55.98 ± 0.83% | 36.47 ± 1.13% | 24.96 ± 1.69% | — |
| `LwF` / `EWC` *(上帝边界)* | **有（作弊）** | 710K | 固定 | 14.34% / 10.06% | 11.32% / 9.30% | 10.04% / 8.72% | — |

### 赛道 D（`v0.6–v1.1`）：COMSOL 5.4 真有限元 & 真实工业水循环台架 `waico/SKAB`（5 种子统计）

| 真实数据源 | 对比模型 | 最终参数 | 自发分裂 | 未见多纪元综合 | 旧纪元遗忘率 | 重度坏探头准确率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL 5.4 真 FEM（5 种子）** | **`Mycelia-Lite`** | **202,131** *(轻于 TF 12.4%)* | **5/5 精准 `[67, 134]`** | **`92.58 ± 2.60%`** *(峰值 99.9%)* | 几乎零遗忘 | **`70.88 ± 6.09%`** *(90% 故障)* |
| | `LwF` / `EWC` *(上帝边界)* / `FixedTF` | 230,694 | 固定 | 37.06% / 33.33% / 33.33% | 彻底遗忘 | 22.9%–26.5% |
| **真实水循环 `waico/SKAB`（5 种子）** | **`Mycelia-Lite`** | **148.4K 均值** *(轻于 TF 35.6%)* | **5/5 Era-2 分裂** | **`78.38 ± 10.03%`** *(单次 91.56%)* | **`1.00 ± 1.57%`** | **`64.10 ± 9.04%`** *(85% 故障)* |
| | `LwF` / `EWC` / `FixedTF` / `FixedJEPA` | 231K–620K | 固定 | 49.3%–50.1% | 严重遗忘 | 32.5%–43.5% |

---

## 三、核心科研可视化成果（Origin 2024 白底 300+ DPI 实拍）

| `Mycelia-LLM` 在 `Qwen2.5-1.5B` 精准 1→3 分裂（`v2.2`） | `Mycelia-VLM` 在 `SmolVLM-500M` 精准 1→3 分裂（`v2.1`） |
| :---: | :---: |
| <img src="assets/Origin_v22_Fig1_LLM_Qwen15B_Morphogenesis_DualY.png" width="100%"/> | <img src="assets/Origin_v21_Fig1_VLM_Morphogenesis_DualY.png" width="100%"/> |
| **10 时代 Split-CIFAR-100：1→10 全盲阶梯分裂（`v2.0`）** | **真 RGB 像素遮挡：44% 处反超非持续 Joint MLP（`v2.0`）** |
| <img src="assets/Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY.png" width="100%"/> | <img src="assets/Origin_v20_Fig3_CIFAR100_Pixel_Occlusion.png" width="100%"/> |
| **10 时代 Split-CIFAR-100 曲线对比（`v2.0`）** | **5 种子 COMSOL 5.4 真有限元 vs EWC / LwF（`v1.1`）** |
| <img src="assets/Origin_v20_Fig1_SplitCIFAR100_10Era_Curves.png" width="100%"/> | <img src="assets/Origin_v11_Fig1_COMSOL_5Seed_vs_EWC_LwF.png" width="100%"/> |

<details>
<summary><b>展开查看：系统架构全景图 & COMSOL 5.4 真实有限元 6 工况物理场云图</b></summary>

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia 架构全景" width="96%"/>
</p>
<p align="center">
  <img src="assets/v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 工况云图" width="96%"/>
</p>

</details>

---

## 四、保持清醒：诚实局限性与下一代计划

本项目坚持透明克制、拒绝夸大：
1. **LLM / VLM 目前评测集仍为自建 3 领域小集**：三个垂直领域间文本/图像分布差异较大，下一步（`v2.3`）计划在国际公认的 LLM 持续学习基准（**Standard CL / TRACE**）上与 **O-LoRA** 正面较量，并检验高度相似近亲领域的无边界分裂极限；
2. **跨领域复合问题的多柱协同**：当前 `MyceliaLLMBrain` 采用单胜出柱硬挂载，下一步将升级为 **Top-k LoRA 加权软融合**，让跨领域复合提问可同时调用多根皮层柱协同作答；
3. **超长周期柱数收敛**：10–20 时代内极轻，面向 50–100+ 时代仍需引入离线**“睡眠期”相似柱蒸馏合并**；
4. **无标签具身闭环控制**：把预更新 RPE 替换为**动作条件物理动力学预测误差**，拓展到机器人实时自适应闭环控制。

---

## 五、开源移植与合规署名

详见 [NOTICE.md](NOTICE.md) 与 [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md)：
- [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) (MIT) → `mycelia/protocol.py`
- [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) (Apache-2.0) → `mycelia/organs.py`
- [`mlech26l/ncps`](https://github.com/mlech26l/ncps) (Apache-2.0) → `mycelia/organs.py`
- 可选按需外部底座与评测集（**均不随本仓库分发**）：`Qwen2.5-1.5B-Instruct` (Apache-2.0)、`SmolVLM-500M-Instruct` (Apache-2.0)、`DINOv2` (Apache-2.0)、`waico/SKAB` (GPL-3.0 仅只读评测)。
