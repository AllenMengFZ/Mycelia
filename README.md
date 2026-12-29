<div align="center">

# Mycelia (智丝) `v2.2`

**A Lightweight, Replay-Free, Boundary-Free Self-Growing Cortical Framework for Physics, Vision, VLMs & LLMs**

*"Structure determines function, and function reshapes structure."*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](pyproject.toml)
[![Replay-Free](https://img.shields.io/badge/Continual_Learning-100%25_Replay--Free-10B981.svg)](#key-experimental-results)
[![Task-ID-Free](https://img.shields.io/badge/Inference-100%25_Task--ID--Free-8B5CF6.svg)](#key-experimental-results)
[![Zero Era Signals](https://img.shields.io/badge/Mitosis-Zero_Era_Boundaries-F59E0B.svg)](#key-experimental-results)

**English** | [**简体中文 (Chinese README)**](README_ZH.md) | [**Changelog**](CHANGELOG.md) | [**Architecture Anatomy**](ANATOMY_AND_TRANSPLANT.md) | [**Open-Source Notices**](NOTICE.md)

</div>

---

<p align="center">
  <img src="assets/mycelia_hero_contrast_en.png" alt="Mycelia v2.2 Verbatim Contrast vs Naive Sequential LoRA" width="100%"/>
</p>

## Why Mycelia? (30-Second Summary)

When you continually fine-tune a fixed neural network or standard LoRA adapter on new unseen worlds without replaying old data, two disasters strike immediately: **old skills collapse to ~0%** and **everyday general intelligence gets corrupted** (as shown above, Naive LoRA literally turns an unseen castle photo into `"Hint-to-Crack-Leak - Adsorbent-Bag - Wall-Pipe"` and rewrites 75% of everyday Chinese math/cooking questions into fantasy jargon!).

**Mycelia** (inspired by living fungal mycelial networks) keeps a **single shared frozen foundation stem** and sprouts ultra-light cortical micro-columns (`~67K` edge physics / `~143K` 100-class vision / `~2.1M` hot-swappable LoRA for VLMs & LLMs) **completely on its own**:
1. **Zero Manual Era Boundaries**: Monitors **Dual-Channel Free-Energy Surprise** (online-whitened sensory manifold novelty + pre-update prediction error RPE) with a true **Leaky Integrate-and-Fire (LIF)** accumulator (`R_t = 0.75 R_{t-1} + excess`) and **Surprise Write-Gate** to halt overwriting and trigger spontaneous mitosis.
2. **100% Replay-Free & Task-ID-Free**: Stores zero old images or texts—only compact per-column scatter statistics that merge into a global shrinkage whitener $W = \Sigma_{\text{reg}}^{-1/2}$ for balanced cross-column routing.
3. **Unsupervised JEPA Bad-Sensor / Bad-Patch Self-Healing**: Single-pass diagonal-masked cross-sensor JEPA radar suppresses broken physical probes or raw-pixel occluded image quadrants (`9.10×` weight suppression at 33% occlusion!).
4. **Native Base-Cortex Fallback (`0.000000` Base Drift)**: For VLMs & LLMs, everyday general questions outside all specialized columns automatically disable all LoRA adapters (`disable_adapter()`), preserving **100%** of the frozen backbone's native intelligence.

---

## 30-Second Quickstart (Single Consumer GPU or Laptop CPU)

```bash
git clone https://github.com/AllenMengFZ/Mycelia.git
cd Mycelia
pip install -e .                          # Core PyTorch library (physics / vision stems)
python -m unittest discover -s tests -v   # 7 core unit tests (~2s: E(2), JEPA mask, CfC, mitosis)

# 1) 30-second zero-download COMSOL 5.4 FEM live self-growing demo (GPU or CPU):
python quick_demo.py

# 2) Track A (v2.2): Self-growing Chinese LLM brain on Qwen2.5-1.5B-Instruct (8GB VRAM):
pip install -e ".[vlm]"
python run_v22_llm_qwen_benchmark.py --steps-per-era 30 --batch-size 4
python chat_mycelia_llm.py                # Interactive Chinese chat with live cortical routing!

# 3) Track B (v2.1): Self-growing Multimodal VLM brain on SmolVLM-500M (<2GB VRAM):
python run_v21_vlm_multimodal.py --steps-per-era 40 --batch-size 4
python chat_mycelia_vlm.py                # Interactive image + text chat with Base-Cortex fallback!

# 4) Track C (v2.0): 3-Seed 10-Era Split-CIFAR-100 + Real RGB Pixel Occlusion:
pip install -e ".[vision]"
python run_v20_cifar100_benchmark.py --backbone dinov2_vits14 --seeds 2026 2027 2028
```

---

## Key Experimental Results (4 Distinct Worlds, Same Biological Laws)

All Mycelia runs below operate under strict **100% Replay-Free**, **100% Task-ID-Free**, and **Zero Manual Era Boundary** protocols. Full raw JSON/CSV logs and editable Origin 2024 `.opju` workbooks live in [`results/`](results/).

### 1. Track A (`v2.2`): Chinese Self-Growing LLM (`Qwen2.5-1.5B-Instruct`, 8GB VRAM, 3 Domains + Everyday QA)

| Model | Era Signals | LoRA Params | Auto Mitosis | Era 1 (Safety SOP) | Era 2 (Mycelia-DSL) | Era 3 (Artifact Lore) | Everyday Chinese QA & Math (`GenClean`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-LLM` (3 Auto Cols)** | **0 (Blind)** | **6.54M** *(0.42%)* | **Step 31 (`8.01σ`)<br>Step 61 (`9.50σ`)** | **`75.0%`** *(Proto/Route 100%)* | **`87.5%`** *(Route 100%)* | **`75.0%`** *(Route 100%)* | **`100.0%`** (`100%` Base-Cortex Fallback!) |
| `Naive Sequential LoRA` | None | 2.18M | Fixed | **0.0%** *(Scrambled!)* | **6.2%** *(Forgot!)* | 68.8% | **25.0%** *(75% brainwashed into lore!)* |
| `Frozen Base Qwen2.5-1.5B` | N/A | 0 | Frozen | 0.0% | 31.2% | 0.0% | 100.0% (zero private-domain skills) |

### 2. Track B (`v2.1`): Native Multimodal VLM (`SmolVLM-500M-Instruct`, <2GB VRAM, Real Photos + COMSOL FEM)

| Model | Era Signals | LoRA Params | Auto Mitosis | Era 1 (Marine Photos) | Era 2 (Fleet Photos) | Era 3 (COMSOL FEM) | 3-Era Exact Avg | Everyday General VQA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Mycelia-VLM` (3 Auto Cols)** | **0 (Blind)** | **6.24M** *(1.23%)* | **Step 41 (`8.71σ`)<br>Step 81 (`9.21σ`)** | **`62.0%`** *(Route 100%)* | **`90.0%`** *(Route 100%)* | **`70.8%`** *(Route 100%)* | **`74.3%`** *(Proto 100%)* | **`100%` Base-Cortex Fallback** |
| `Naive Sequential LoRA` | None | 2.08M | Fixed | **2.0%** *(Forgot!)* | **14.0%** *(Forgot!)* | 95.8% | 37.3% | Pollutes castle photos with FEM jargon! |
| `Frozen Base SmolVLM-500M` | N/A | 0 | Frozen | 0.0% | 0.0% | 0.0% | 0.0% | 100% fluent (zero domain skills) |

### 3. Track C (`v2.0`): Mainstream AI Benchmark — 10-Era Split-CIFAR-100 (100 Classes, 3 Seeds, `DINOv2-ViT-S/14`)

| Model | Era Signals | Trainable Params | Auto Mitosis (3/3) | Clean 100-Class | 33.3% Real Pixel Occ | 44.4% Real Pixel Occ | JEPA Clean/Occ Weight Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Joint Upper-Bound MLP (Non-CL)* | *All jointly* | *710K* | *Fixed* | *87.76%* | *66.58%* | *54.66%* | — |
| **`Mycelia v2.0 (Foveal10)`** | **0 (Blind)** | **1.43M (10 cols)** | **27/27 exact** | **`83.43 ± 0.11%`** | **`66.20 ± 0.09%`** | **`57.18 ± 0.23%`** *(+2.52% > Joint!)* | **`9.10× / 4.31×`** |
| **`Mycelia v2.0 (9-Patch Spatial)`** | **0 (Blind)** | **1.43M (10 cols)** | **27/27 exact** | **`81.14 ± 0.26%`** | **`62.61 ± 0.38%`** *(> WNCM-Patch)* | **`51.92 ± 0.14%`** *(> WNCM-Patch)* | **`7.34× / 4.00×`** |
| `Whitened-NCM (DINOv2 CLS)` *(Static)* | N/A | 186K | Static | 83.66 ± 0.00% | 66.63 ± 0.00% | 58.00 ± 0.00% | — |
| `NCM (DINOv2 CLS)` *(Static)* | N/A | 38.4K | Static | 81.25 ± 0.00% | 63.47 ± 0.00% | 54.54 ± 0.00% | — |
| `Mycelia v1.1 (Direct Port)` | 0 (Blind) | 1.33M | 27/27 exact | 55.98 ± 0.83% | 36.47 ± 1.13% | 24.96 ± 1.69% | — |
| `LwF` / `EWC` *(Oracle Boundary)* | **Oracle** | 710K | Fixed | 14.34% / 10.06% | 11.32% / 9.30% | 10.04% / 8.72% | — |

### 4. Track D (`v0.6–v1.1`): Real Multi-Physics FEM (`COMSOL 5.4`) & Industrial Water-Loop (`waico/SKAB`, 5 Seeds)

| Domain / World | Model | Final Params | Auto Mitosis | Held-Out Multi-Era Avg | Era-1 Forgetting | Heavy Faulty Sensors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COMSOL 5.4 Real FEM (5-Seed)** | **`Mycelia-Lite`** | **202,131** *(12.4% < TF)* | **5/5 exact `[67, 134]`** | **`92.58 ± 2.60%`** *(peak 99.9%)* | Near-zero | **`70.88 ± 6.09%`** *(90% fault)* |
| | `LwF` / `EWC` *(Oracle)* / `FixedTF` | 230,694 | Fixed | 37.06% / 33.33% / 33.33% | Total | 22.9%–26.5% |
| **Real Water-Loop `waico/SKAB` (5-Seed)** | **`Mycelia-Lite`** | **148.4K avg** *(35.6% < TF)* | **5/5 Era-2 split** | **`78.38 ± 10.03%`** *(single 91.56%)* | **`1.00 ± 1.57%`** | **`64.10 ± 9.04%`** *(85% fault)* |
| | `LwF` / `EWC` / `FixedTF` / `FixedJEPA` | 231K–620K | Fixed | 49.3%–50.1% | Severe | 32.5%–43.5% |

---

## Visual Showcase (`Origin 2024` 300+ DPI Figures)

| `Mycelia-LLM` 1→3 Mitosis on `Qwen2.5-1.5B` (`v2.2`) | `Mycelia-VLM` 1→3 Mitosis on `SmolVLM-500M` (`v2.1`) |
| :---: | :---: |
| <img src="assets/Origin_v22_Fig1_LLM_Qwen15B_Morphogenesis_DualY.png" width="100%"/> | <img src="assets/Origin_v21_Fig1_VLM_Morphogenesis_DualY.png" width="100%"/> |
| **10-Era Split-CIFAR-100: 1→10 Blind Mitosis (`v2.0`)** | **Real RGB Pixel Occlusion: Beats Joint MLP at 44% (`v2.0`)** |
| <img src="assets/Origin_v20_Fig2_CIFAR100_Morphogenesis_DualY.png" width="100%"/> | <img src="assets/Origin_v20_Fig3_CIFAR100_Pixel_Occlusion.png" width="100%"/> |
| **10-Era Split-CIFAR-100 Curves vs EWC / LwF (`v2.0`)** | **5-Seed COMSOL 5.4 FEM vs Oracle EWC / LwF (`v1.1`)** |
| <img src="assets/Origin_v20_Fig1_SplitCIFAR100_10Era_Curves.png" width="100%"/> | <img src="assets/Origin_v11_Fig1_COMSOL_5Seed_vs_EWC_LwF.png" width="100%"/> |

<details>
<summary><b>Click to view System Architecture & COMSOL 5.4 Real FEM 6-Regime Field Snapshots</b></summary>

<p align="center">
  <img src="assets/mycelia_architecture.png" alt="Mycelia Architecture Overview" width="96%"/>
</p>
<p align="center">
  <img src="assets/v06_comsol_fem_snapshots.png" alt="COMSOL 5.4 FEM 6 Physical Regimes" width="96%"/>
</p>

</details>

---

## Clean Python Library API (15-Line Plug-In)

```python
from mycelia import MyceliaLLMBrain, MyceliaVLMBrain, MyceliaCorticalBrain

# Example: Graft Mycelia onto any local HuggingFace Causal LLM (e.g., Qwen2.5-1.5B-Instruct)
brain = MyceliaLLMBrain("external_data/models/Qwen2.5-1.5B-Instruct")
for step, (prompts, answers) in enumerate(your_continual_stream, start=1):
    info = brain.live_one_step(step, prompts, answers)
    # info["grew_now"] == 1 when Dual-Channel Surprise + LIF autonomously sprouts a new LoRA column!

reply = brain.chat("Ask anything from any past era OR an everyday general question!")
print(reply["routed_name"], "->", reply["response"])
```

---

## Open-Source Organ Transplants & Attribution

Full license boundaries and source-level audits are documented in [NOTICE.md](NOTICE.md) and [ANATOMY_AND_TRANSPLANT.md](ANATOMY_AND_TRANSPLANT.md):
- [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) (MIT) → `mycelia/protocol.py` (`CorticalPacket` & E(2) frames)
- [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) (Apache-2.0) → `mycelia/organs.py` (Epps-Pulley BCS & 1-pass JEPA energy radar)
- [`mlech26l/ncps`](https://github.com/mlech26l/ncps) (Apache-2.0) → `mycelia/organs.py` (`CfCLiquidOrgan` & dynamic `synapse_mask` pruning)
- Optional on-demand foundation stems & external benchmarks (NOT bundled in repo): `Qwen2.5-1.5B-Instruct` (Apache-2.0), `SmolVLM-500M-Instruct` (Apache-2.0), `DINOv2` (Apache-2.0), `waico/SKAB` (GPL-3.0, read-only external eval).

---

## Honest Limitations & Roadmap

We prefer scientific candor over hype. Verified current boundaries of `Mycelia v2.2`:
1. **LLM / VLM Benchmarks Are Still Small Custom Domain Suites**: Our 3-domain Chinese (`Qwen2.5-1.5B`) and 3-era multimodal (`SmolVLM-500M`) benchmarks clearly expose Naive LoRA forgetting and general-QA corruption, but have well-separated domains. Benchmarking against **O-LoRA** on standard public LLM continual-learning benchmarks (**Standard CL / TRACE**) with closely related domains is our top upcoming priority (`v2.3`).
2. **Single-Column Hard Routing on Cross-Domain Queries**: `MyceliaLLMBrain` and `MyceliaVLMBrain` currently activate the single best-matching LoRA column (or Base Cortex). Supporting **Top-k weighted multi-LoRA soft merging** is needed for composite cross-domain queries.
3. **Sub-Linear Scaling Beyond 20+ Eras**: Growing one lightweight column per era stays tiny through 10–20 eras, while 50–100+ era lifelong horizons will require **sleep-phase column consolidation / merging**.
4. **Label-Free Embodied Control**: Extending Dual-Channel Surprise from token/class RPE to **action-conditioned physical dynamics prediction error** for closed-loop robotics remains our next major research frontier.

---

## Repository Structure

```text
Mycelia/
├── mycelia/                           # Installable PyTorch library (`pip install -e .`)
│   ├── protocol.py                    # CorticalPacket + E(2) rotation-invariant frames
│   ├── organs.py                      # CfCLiquidOrgan + EppsPulleyBCSLoss + JEPAEnergyOrgan
│   ├── lite_brain.py                  # MyceliaLiteBrain (edge physics / COMSOL / SKAB)
│   ├── cortical_brain.py              # MyceliaCorticalBrain (Split-CIFAR-100 whitened vision brain)
│   ├── vlm_brain.py                   # MyceliaVLMBrain (Track B: multimodal SmolVLM LoRA brain)
│   ├── llm_brain.py                   # MyceliaLLMBrain (Track A: Chinese Qwen2.5 LoRA brain)
│   └── vision_stem.py                 # Frozen DINOv2 / ConvNeXt spatial patch stem + RGB occlusion
├── tests/test_mycelia_core.py         # 7 automated core unit tests
├── quick_demo.py                      # 30-second zero-download COMSOL 5.4 live self-growing demo
├── chat_mycelia_llm.py / vlm.py       # Interactive CLI chat demos (Track A & Track B)
├── run_v22 / v21 / v20 / v11_*.py     # Reproducible full benchmark scripts
├── assets/                            # Flagship contrast infographics & Origin 2024 figures
├── comsol_sim/                        # COMSOL 5.4 Java source, 6 native .mph models & 180-run CSV
├── results/                           # Raw JSON/CSV benchmark logs & editable Origin .opju workbooks
└── archive/                           # Earlier v0.2–v0.6 exploratory scripts & historical outputs
```

## Citation

```bibtex
@software{mycelia2026,
  author       = {AllenMengFZ},
  title        = {Mycelia: A Lightweight Self-Growing Cortical Framework for Replay-Free Continual Learning},
  year         = {2026},
  version      = {2.2.0},
  url          = {https://github.com/AllenMengFZ/Mycelia}
}
```
